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
      const c = this.c; this.G = c.grid; this.N = c.grid ** 2; this.zd = c.groups * c.classes; this.deter = c.channels * this.N; this.stoch = this.zd * this.N;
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
    mlp(n, x, layers) { for (let l = 0; l < layers; l++) x = silu(this.norm(`${n}.${3 * l + 1}`, this.linear(`${n}.${3 * l}`, x))); return this.linear(`${n}.${3 * layers}`, x); }
    // Normalise over channels, separately in each grid cell.
    cellNorm(n, x) {
      const N = this.N, C = x.length / N, g = this.w[n + '.weight'].d, b = this.w[n + '.bias'].d, y = new Float32Array(x.length);
      for (let i = 0; i < N; i++) { let m = 0, v = 0; for (let c = 0; c < C; c++) m += x[c * N + i]; m /= C; for (let c = 0; c < C; c++) v += (x[c * N + i] - m) ** 2;
        const s = 1 / Math.sqrt(v / C + 1e-5); for (let c = 0; c < C; c++) y[c * N + i] = (x[c * N + i] - m) * s * g[c] + b[c]; }
      return y;
    }
    // Same-size convolution on the memory grid (kernel 1 or 3).
    gconv(n, x) {
      const W = this.w[n + '.weight'], B = this.w[n + '.bias'], [O, I, K] = W.shape, G = this.G, N = this.N, P = K >> 1, y = new Float32Array(O * N);
      for (let o = 0; o < O; o++) { if (B) y.fill(B.d[o], o * N, (o + 1) * N);
        for (let i = 0; i < I; i++) for (let p = 0; p < K; p++) for (let q = 0; q < K; q++) {
          const w = W.d[((o * I + i) * K + p) * K + q], dy = p - P, dx = q - P;
          for (let r = Math.max(0, -dy); r < Math.min(G, G - dy); r++) for (let c = Math.max(0, -dx); c < Math.min(G, G - dx); c++) y[o * N + r * G + c] += w * x[i * N + (r + dy) * G + c + dx];
        } }
      return y;
    }
    block(n, x) { return silu(this.cellNorm(n + '.1', this.gconv(n + '.0', x))); }
    head(n, x, layers = 1) { return this.mlp(n + '.mlp', this.block(n + '.squeeze', x), layers); }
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
    initial() { return { h: new Float32Array(this.deter), z: new Float32Array(this.stoch) }; }
    // State -> channels-first grid: recurrent channels, then the categorical one-hots.
    feat(s) {
      const N = this.N, x = new Float32Array(this.deter + this.stoch); x.set(s.h);
      for (let i = 0; i < N; i++) for (let k = 0; k < this.zd; k++) x[this.deter + k * N + i] = s.z[i * this.zd + k];
      return x;
    }
    probs(l) {
      const N = this.N, K = this.c.classes, u = this.c.unimix, p = new Float32Array(this.stoch);
      for (let i = 0; i < N; i++) for (let g = 0; g < this.c.groups; g++) { let m = -Infinity, t = 0; const at = i * this.zd + g * K;
        for (let k = 0; k < K; k++) m = Math.max(m, l[(g * K + k) * N + i]);
        for (let k = 0; k < K; k++) t += p[at + k] = Math.exp(l[(g * K + k) * N + i] - m);
        for (let k = 0; k < K; k++) p[at + k] = (1 - u) * p[at + k] / t + u / K; }
      return p;
    }
    sample(p) {
      const K = this.c.classes, z = new Float32Array(p.length);
      for (let g = 0; g < p.length; g += K) { let r = Math.random(), k = 0; while (k < K - 1 && (r -= p[g + k]) > 0) k++; z[g + k] = 1; }
      return z;
    }
    recur(s, a) {
      const N = this.N, D = this.deter, one = new Float32Array(3 * N).fill(1, a * N, (a + 1) * N), sg = v => 1 / (1 + Math.exp(-v));
      const x = this.block('inp', cat(this.feat(s), one)), C = x.length / N, top = new Float32Array(C).fill(-Infinity);
      for (let c = 0; c < C; c++) for (let i = 0; i < N; i++) top[c] = Math.max(top[c], x[c * N + i]);
      const ctx = this.linear('context', top); for (let c = 0; c < C; c++) for (let i = 0; i < N; i++) x[c * N + i] += ctx[c];
      const g = this.cellNorm('gru_norm', this.gconv('gru', cat(x, s.h))), h = new Float32Array(D);
      for (let i = 0; i < D; i++) { const u = sg(g[2 * D + i] - 1); h[i] = u * Math.tanh(sg(g[i]) * g[D + i]) + (1 - u) * s.h[i]; }
      return h;
    }
    prior(h) { return this.probs(this.gconv('prior.1', this.block('prior.0', h))); }
    posterior(h, rgb) {
      let x = new Float32Array(3072); for (let i = 0; i < 1024; i++) for (let c = 0; c < 3; c++) x[c * 1024 + i] = rgb[i * 3 + c] / 255 - 0.5;
      x = silu(this.conv('enc.0', x, 32)); x = silu(this.conv('enc.2', x, 16));
      return this.probs(this.gconv('post.1', this.block('post.0', cat(h, x))));
    }
    observe(s, a, rgb) { const h = this.recur(s, a); return { h, z: this.sample(this.posterior(h, rgb)) }; }
    // Dream in stages: each pass fixes a random subset of the variables, seeing those already fixed.
    // Mirrors dreamforge/joint_prior.py; without it, long dreams stop inventing new objects.
    jointLogits(base, h, z, known) {
      const N = this.N, G = this.c.groups, K = this.c.classes, x = new Float32Array((this.zd + G) * N);
      for (let i = 0; i < N; i++) for (let g = 0; g < G; g++) if (known[i * G + g]) { x[(this.zd + g) * N + i] = 1; for (let k = 0; k < K; k++) x[(g * K + k) * N + i] = z[(i * G + g) * K + k]; }
      let y = this.block('joint.a', cat(h, x)); const C = y.length / N, top = new Float32Array(C).fill(-Infinity);
      for (let c = 0; c < C; c++) for (let i = 0; i < N; i++) top[c] = Math.max(top[c], y[c * N + i]);
      const ctx = this.linear('joint.context', top); for (let c = 0; c < C; c++) for (let i = 0; i < N; i++) y[c * N + i] += ctx[c];
      y = this.gconv('joint.out', this.block('joint.b', y)); for (let i = 0; i < y.length; i++) y[i] += base[i];
      return this.probs(y);
    }
    imagine(s, a, passes = 8) {
      const h = this.recur(s, a); if (!this.w['joint.out.weight']) return { h, z: this.sample(this.prior(h)) };
      const M = this.N * this.c.groups, K = this.c.classes, z = new Float32Array(this.stoch), known = new Uint8Array(M), order = Array.from({ length: M }, (_, i) => i);
      for (let i = M - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [order[i], order[j]] = [order[j], order[i]]; }
      const base = this.gconv('prior.1', this.block('prior.0', h));
      for (let p = 0; p < passes; p++) {
        const draw = this.sample(this.jointLogits(base, h, z, known));
        for (const m of order.slice(Math.floor(M * p / passes), Math.floor(M * (p + 1) / passes))) { known[m] = 1; z.set(draw.subarray(m * K, m * K + K), m * K); }
      }
      return { h, z };
    }
    decode(f) {
      let x = silu(this.gconv('dec.0', f)); x = silu(this.conv('dec.2', x, 8, 1)); x = this.conv('dec.4', x, 16, 1);
      const o = new Uint8ClampedArray(3072); for (let i = 0; i < 1024; i++) for (let c = 0; c < 3; c++) o[i * 3 + c] = (x[c * 1024 + i] + 0.5) * 255;
      return o;
    }
    softmax(l) { const m = Math.max(...l), e = Array.from(l, v => Math.exp(v - m)), t = e.reduce((a, b) => a + b); return e.map(v => v / t); }
    policy(f) { return this.softmax(this.head('actor', f, 2)).map(p => 0.99 * p + 0.01 / 3); }
    twohot(l) { const p = this.softmax(l), n = p.length; let s = 0; for (let i = 0; i < n; i++) s += p[i] * (-5 + 10 * i / (n - 1)); return Math.sign(s) * Math.expm1(Math.abs(s)); }
    reward(f) { return this.twohot(this.head('reward', f)); }
    value(f) { return this.twohot(this.head('critic', f, 2)); }
    cont(f) { return 1 / (1 + Math.exp(-this.head('cont', f)[0])); }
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
