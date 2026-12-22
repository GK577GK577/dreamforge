// Dependency-free inference for the DreamForge world model, plus a port of the real game.
(function (root) {
  const silu = x => { for (let i = 0; i < x.length; i++) x[i] = x[i] / (1 + Math.exp(-x[i])); return x; };
  const cat = (a, b) => { const o = new Float32Array(a.length + b.length); o.set(a); o.set(b, a.length); return o; };
  const f16 = u => { const s = u & 0x8000 ? -1 : 1, e = (u >> 10) & 31, m = u & 1023; return e ? s * 2 ** (e - 15) * (1 + m / 1024) : s * 2 ** -14 * (m / 1024); };

  class Model {
    constructor(manifest, buffer) {
      this.c = manifest.config; this.w = {};
      const u = new Uint16Array(buffer);
      for (const [name, shape, off, len] of manifest.tensors) {
        const d = new Float32Array(len); for (let i = 0; i < len; i++) d[i] = f16(u[off + i]);
        this.w[name] = { d, shape };
      }
      this.stoch = this.c.groups * this.c.classes;
    }
    linear(n, x) {
      const W = this.w[n + '.weight'], b = this.w[n + '.bias'], [O, I] = W.shape, y = new Float32Array(O);
      for (let o = 0; o < O; o++) { let s = b ? b.d[o] : 0; const k = o * I; for (let i = 0; i < I; i++) s += W.d[k + i] * x[i]; y[o] = s; }
      return y;
    }
    norm(n, x) {
      const g = this.w[n + '.weight'].d, b = this.w[n + '.bias'].d, N = x.length; let m = 0, v = 0;
      for (const a of x) m += a; m /= N; for (const a of x) v += (a - m) ** 2;
      const s = 1 / Math.sqrt(v / N + 1e-5), y = new Float32Array(N); for (let i = 0; i < N; i++) y[i] = (x[i] - m) * s * g[i] + b[i];
      return y;
    }
    mlp(n, x, layers = 1) { for (let l = 0; l < layers; l++) x = silu(this.norm(`${n}.${3 * l + 1}`, this.linear(`${n}.${3 * l}`, x))); return this.linear(`${n}.${3 * layers}`, x); }
    // kernel 4, stride 2, padding 1. Transposed convolution scatters what convolution gathers.
    conv(n, x, S, up) {
      const W = this.w[n + '.weight'], B = this.w[n + '.bias'].d, [A0, A1] = W.shape, I = up ? A0 : A1, O = up ? A1 : A0, T = up ? S * 2 : S / 2, y = new Float32Array(O * T * T);
      for (let o = 0; o < O; o++) y.fill(B[o], o * T * T, (o + 1) * T * T);
      const L = up ? S : T, M = up ? T : S; // L is the coarse grid, M the fine grid
      for (let o = 0; o < O; o++) for (let i = 0; i < I; i++) {
        const k = (up ? i * A1 + o : o * A1 + i) * 16;
        for (let r = 0; r < L; r++) for (let c = 0; c < L; c++) for (let p = 0; p < 4; p++) {
          const fr = 2 * r + p - 1; if (fr < 0 || fr >= M) continue;
          for (let q = 0; q < 4; q++) { const fc = 2 * c + q - 1; if (fc < 0 || fc >= M) continue;
            const w = W.d[k + p * 4 + q];
            if (up) y[(o * T + fr) * T + fc] += w * x[(i * S + r) * S + c]; else y[(o * T + r) * T + c] += w * x[(i * S + fr) * S + fc]; }
        }
      }
      return y;
    }
    initial() { return { h: new Float32Array(this.c.deter), z: new Float32Array(this.stoch) }; }
    feat(s) { return cat(s.h, s.z); }
    probs(l) {
      const G = this.c.groups, K = this.c.classes, u = this.c.unimix, p = new Float32Array(G * K);
      for (let g = 0; g < G; g++) { let m = -Infinity, t = 0; for (let k = 0; k < K; k++) m = Math.max(m, l[g * K + k]);
        for (let k = 0; k < K; k++) t += p[g * K + k] = Math.exp(l[g * K + k] - m);
        for (let k = 0; k < K; k++) p[g * K + k] = (1 - u) * p[g * K + k] / t + u / K; }
      return p;
    }
    sample(p) {
      const G = this.c.groups, K = this.c.classes, z = new Float32Array(G * K);
      for (let g = 0; g < G; g++) { let r = Math.random(), k = 0; while (k < K - 1 && (r -= p[g * K + k]) > 0) k++; z[g * K + k] = 1; }
      return z;
    }
    recur(s, a) {
      const one = new Float32Array(3); one[a] = 1; const D = this.c.deter;
      const x = silu(this.norm('inp.1', this.linear('inp.0', cat(s.z, one)))), g = this.norm('gru_norm', this.linear('gru', cat(x, s.h))), h = new Float32Array(D), sg = v => 1 / (1 + Math.exp(-v));
      for (let i = 0; i < D; i++) { const u = sg(g[2 * D + i] - 1); h[i] = u * Math.tanh(sg(g[i]) * g[D + i]) + (1 - u) * s.h[i]; }
      return h;
    }
    prior(h) { return this.probs(this.mlp('prior', h)); }
    posterior(h, rgb) {
      let x = new Float32Array(3072); for (let i = 0; i < 1024; i++) for (let c = 0; c < 3; c++) x[c * 1024 + i] = rgb[i * 3 + c] / 255 - 0.5;
      x = silu(this.conv('enc.0', x, 32)); x = silu(this.conv('enc.2', x, 16)); x = silu(this.conv('enc.4', x, 8));
      return this.probs(this.mlp('post', cat(h, x)));
    }
    observe(s, a, rgb) { const h = this.recur(s, a); return { h, z: this.sample(this.posterior(h, rgb)) }; }
    imagine(s, a) { const h = this.recur(s, a); return { h, z: this.sample(this.prior(h)) }; }
    decode(f) {
      let x = silu(this.linear('dec_in', f)); x = silu(this.conv('dec.1', x, 4, 1)); x = silu(this.conv('dec.3', x, 8, 1)); x = this.conv('dec.5', x, 16, 1);
      const o = new Uint8ClampedArray(3072); for (let i = 0; i < 1024; i++) for (let c = 0; c < 3; c++) o[i * 3 + c] = (x[c * 1024 + i] + 0.5) * 255;
      return o;
    }
    softmax(l) { const m = Math.max(...l), e = Array.from(l, v => Math.exp(v - m)), t = e.reduce((a, b) => a + b); return e.map(v => v / t); }
    policy(f) { return this.softmax(this.mlp('actor', f, 2)).map(p => 0.99 * p + 0.01 / 3); }
    twohot(l) { const p = this.softmax(l), n = p.length; let s = 0; for (let i = 0; i < n; i++) s += p[i] * (-5 + 10 * i / (n - 1)); return Math.sign(s) * Math.expm1(Math.abs(s)); }
    reward(f) { return this.twohot(this.mlp('reward', f)); }
    value(f) { return this.twohot(this.mlp('critic', f, 2)); }
    cont(f) { return 1 / (1 + Math.exp(-this.mlp('cont', f)[0])); }
  }

  class Starfall {
    constructor() { this.reset(); }
    reset() { this.ship = 2 + Math.floor(Math.random() * 28); this.lives = 3; this.t = 0; this.o = []; this.over = false; return this.render(); }
    step(a) {
      this.ship = Math.min(29, Math.max(2, this.ship + [0, -2, 2][a])); this.t++; let r = 0;
      this.o = this.o.filter(o => {
        o.y += o.vy; o.x += o.dx; if (o.x < 1 || o.x > 30) { o.dx = -o.dx; o.x = Math.min(30, Math.max(1, o.x)); }
        if (o.y + 1 >= 28 && Math.abs(o.x - this.ship) <= 3) { r += o.star ? 1 : -1; if (!o.star) this.lives--; return false; }
        return o.y <= 30;
      });
      this.lives = Math.max(0, this.lives);
      const n = k => Math.floor(Math.random() * k);
      if (Math.random() < 0.15 && this.o.length < 3) this.o.push({ x: 1 + n(30), y: 4, dx: n(3) - 1, vy: 1 + n(2), star: Math.random() < 0.5 });
      this.over = this.lives === 0 || this.t >= 300; return r;
    }
    render() {
      const f = new Uint8ClampedArray(3072), px = (x, y, c) => f.set(c, (y * 32 + x) * 3);
      for (let i = 0; i < 1024; i++) f.set([8, 10, 32], i * 3);
      for (let l = 0; l < this.lives; l++) for (let y = 0; y < 2; y++) for (let x = 1; x < 4; x++) px(x + 4 * l, y, [80, 230, 120]);
      for (const o of this.o) for (let y = -1; y < 2; y++) for (let x = -1; x < 2; x++) px(o.x + x, o.y + y, o.star ? [255, 215, 60] : [255, 70, 60]);
      for (let x = -2; x < 3; x++) { px(this.ship + x, 29, [90, 200, 255]); px(this.ship + x, 30, [90, 200, 255]); } px(this.ship, 28, [90, 200, 255]);
      return f;
    }
  }
  root.DreamForge = { Model, Starfall };
})(typeof module === 'object' ? module.exports : window);
