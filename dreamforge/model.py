"""World model and actor-critic: DreamerV3's recipe with a *spatial* recurrent state.

DreamerV3 keeps its memory in one flat vector, so "things fall" must be relearnt for every screen
position. Here memory is an 8x8 grid updated by a convolutional GRU, so motion rules are shared
across space. States still travel as flat vectors, so the rest of the code is layout-agnostic."""
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F
from .env import ACTIONS


@dataclass
class Config:
    grid: int = 8
    channels: int = 32  # recurrent channels per cell
    groups: int = 3  # categorical variables per cell
    classes: int = 8
    hidden: int = 256
    depth: int = 24
    bins: int = 41
    unimix: float = 0.01
    free_bits: float = 1.0
    horizon: int = 12
    starts: int = 96  # imagined rollouts per update, subsampled from the replay batch
    gamma: float = 0.98
    lam: float = 0.95
    entropy: float = 3e-3
    model_lr: float = 1e-3
    ac_lr: float = 2e-4
    ac_every: int = 2  # world-model updates per actor-critic update
    salience: float = 10.0  # extra reconstruction weight for pixels that differ from the average frame
    overshoot: int = 4  # length of the dreamed rollouts the world model itself is graded on (0 disables)
    over_starts: int = 64
    over_scale: float = 10.0  # weight of reward and termination accuracy inside those rollouts
    memory: bool = True  # ablation: False leaves only the current and previous frame (see WorldModel.carry)

    @property
    def cells(self):
        return self.grid ** 2

    @property
    def deter(self):
        return self.channels * self.cells

    @property
    def zdim(self):
        return self.groups * self.classes

    @property
    def stoch(self):
        return self.zdim * self.cells

    @property
    def feat(self):
        return self.deter + self.stoch


def symlog(x):
    return torch.sign(x) * torch.log1p(x.abs())


def symexp(x):
    return torch.sign(x) * torch.expm1(x.abs())


class TwoHot:
    """Regression as classification over symlog-spaced bins."""

    def __init__(self, bins, lim=5.0):
        self.b = torch.linspace(-lim, lim, bins)
        self.lim, self.step = lim, 2 * lim / (bins - 1)

    def encode(self, x):
        p = (symlog(x).clamp(-self.lim, self.lim) + self.lim) / self.step
        lo = p.floor().long().clamp(0, len(self.b) - 2)
        w = (p - lo).unsqueeze(-1)
        t = torch.zeros(*x.shape, len(self.b))
        return t.scatter(-1, lo.unsqueeze(-1), 1 - w).scatter(-1, lo.unsqueeze(-1) + 1, w)

    def loss(self, logits, x):
        return -(self.encode(x) * F.log_softmax(logits, -1)).sum(-1)

    def mean(self, logits):
        return symexp((logits.softmax(-1) * self.b).sum(-1))


def mlp(i, o, h, layers=1, zero=False):
    mods = []
    for _ in range(layers):
        mods += [nn.Linear(i, h, bias=False), nn.LayerNorm(h), nn.SiLU()]
        i = h
    out = nn.Linear(i, o)
    if zero:
        nn.init.zeros_(out.weight), nn.init.zeros_(out.bias)
    return nn.Sequential(*mods, out)


class CellNorm(nn.LayerNorm):
    """LayerNorm over channels, separately in each grid cell."""

    def forward(self, x):
        return super().forward(x.movedim(1, -1)).movedim(-1, 1)


def conv(i, o, k=3):
    return nn.Sequential(nn.Conv2d(i, o, k, padding=k // 2, bias=False), CellNorm(o), nn.SiLU())


class Head(nn.Module):
    """Squeeze each cell to a few channels, then an MLP over the whole grid."""

    def __init__(self, c, out, layers=1, zero=False, squeeze=16):
        super().__init__()
        self.c = c
        self.squeeze = conv(c.channels + c.zdim, squeeze, 1)
        self.mlp = mlp(squeeze * c.cells, out, c.hidden, layers, zero)

    def forward(self, feat):
        x = self.squeeze(to_grid(self.c, feat.flatten(0, -2)))
        return self.mlp(x.flatten(1)).unflatten(0, feat.shape[:-1])


def to_grid(c, feat):
    """Flat [h, z] vectors -> (N, channels + zdim, grid, grid)."""
    h, z = feat.split([c.deter, c.stoch], -1)
    return torch.cat([h.unflatten(-1, (c.channels, c.grid, c.grid)),
                      z.unflatten(-1, (c.grid, c.grid, c.zdim)).movedim(-1, 1)], 1)


class WorldModel(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c, d, ch = c, c.depth, c.channels
        self.enc = nn.Sequential(nn.Conv2d(3, d, 4, 2, 1), nn.SiLU(), nn.Conv2d(d, ch, 4, 2, 1), nn.SiLU())
        self.inp = conv(ch + c.zdim + ACTIONS, ch)
        self.context = nn.Linear(ch, ch)  # lets distant cells interact, e.g. a hit removing a life icon
        self.gru = nn.Conv2d(2 * ch, 3 * ch, 3, padding=1, bias=False)
        self.gru_norm = CellNorm(3 * ch)
        self.prior = nn.Sequential(conv(ch, ch, 1), nn.Conv2d(ch, c.zdim, 1))
        self.post = nn.Sequential(conv(2 * ch, ch, 1), nn.Conv2d(ch, c.zdim, 1))
        self.dec = nn.Sequential(
            nn.Conv2d(ch + c.zdim, ch, 1), nn.SiLU(), nn.ConvTranspose2d(ch, d, 4, 2, 1), nn.SiLU(),
            nn.ConvTranspose2d(d, 3, 4, 2, 1))
        self.reward = Head(c, c.bins, zero=True)
        self.cont = Head(c, 1)
        self.twohot = TwoHot(c.bins)

    def initial(self, n):
        return torch.zeros(n, self.c.deter), torch.zeros(n, self.c.stoch)

    def logits(self, x):
        """(N, zdim, grid, grid) -> log-probabilities (N, cells * groups, classes)."""
        p = x.flatten(2).mT.reshape(len(x), -1, self.c.classes).softmax(-1)
        return ((1 - self.c.unimix) * p + self.c.unimix / self.c.classes).log()

    @staticmethod
    def sample(logits):
        p = logits.exp()
        g = -torch.log(-torch.log(torch.rand_like(p).clamp(1e-9, 1 - 1e-7)))
        hard = F.one_hot((logits + g).argmax(-1), p.shape[-1]).float()
        return (hard + p - p.detach()).flatten(-2)

    def carry(self, h):
        """The ablation drops h wherever it would pass information on. The previous latent z still
        reaches the next step, so prediction stays possible, but z then describes one frame only."""
        return h if self.c.memory else torch.zeros_like(h)

    def recur(self, h, z, action):
        h, g = self.carry(h), self.c.grid
        a = F.one_hot(action, ACTIONS).float()[..., None, None].expand(-1, -1, g, g)
        x = self.inp(torch.cat([to_grid(self.c, torch.cat([h, z], -1)), a], 1))
        x = x + self.context(x.amax((-1, -2)))[..., None, None]
        h = h.unflatten(-1, (-1, g, g))
        r, n, u = self.gru_norm(self.gru(torch.cat([x, h], 1))).chunk(3, 1)
        u = torch.sigmoid(u - 1)
        return (u * torch.tanh(torch.sigmoid(r) * n) + (1 - u) * h).flatten(1)

    def prior_logits(self, h):
        return self.logits(self.prior(h.unflatten(-1, (-1, self.c.grid, self.c.grid))))

    def post_logits(self, h, emb):
        h = self.carry(h)
        return self.logits(self.post(torch.cat([h.unflatten(-1, (-1, self.c.grid, self.c.grid)), emb], 1)))

    def embed(self, obs):
        x = obs.float().div(255).sub(0.5).movedim(-1, -3)
        return self.enc(x.flatten(0, -4)).unflatten(0, x.shape[:-3])

    def observe_step(self, h, z, action, emb, first):
        keep = (~first).float().unsqueeze(-1)
        h, z, action = h * keep, z * keep, action * (~first)
        h = self.recur(h, z, action)
        post = self.post_logits(h, emb)
        return h, self.sample(post), post

    def imagine_step(self, h, z, action):
        h = self.recur(h, z, action)
        return h, self.sample(self.prior_logits(h))

    def decode(self, feat):
        return self.dec(to_grid(self.c, feat.flatten(0, -2))).add(0.5).movedim(-3, -1).unflatten(0, feat.shape[:-1])

    def loss(self, b):
        emb = self.embed(b["obs"])
        h, z = self.initial(emb.shape[1])
        hs, zs, posts = [], [], []
        for t in range(emb.shape[0]):
            h, z, p = self.observe_step(h, z, b["action"][t], emb[t], b["first"][t])
            hs.append(h), zs.append(z), posts.append(p)
        hs, zs, post = torch.stack(hs), torch.stack(zs), torch.stack(posts)
        prior = self.prior_logits(hs.flatten(0, 1)).unflatten(0, hs.shape[:2])
        feat = torch.cat([hs, zs], -1)

        kl = lambda p, q: (p.exp() * (p - q)).sum((-1, -2))
        dyn, rep = kl(post.detach(), prior), kl(post, prior.detach())
        obs = b["obs"].float() / 255
        # Small moving objects cover ~1% of the image, so plain MSE is content to erase them.
        # Up-weight whatever departs from the average frame; this needs no knowledge of the game.
        weight = 1 + self.c.salience * (obs - obs.mean((0, 1))).abs().amax(-1, keepdim=True)
        recon = (weight * (self.decode(feat) - obs).square()).sum((-1, -2, -3))
        rew = self.twohot.loss(self.reward(feat), b["reward"])
        cont = F.binary_cross_entropy_with_logits(self.cont(feat).squeeze(-1), (~b["terminal"]).float(), reduction="none")
        fb = self.c.free_bits
        total = (recon + rew + cont + 0.5 * dyn.clamp(min=fb) + 0.1 * rep.clamp(min=fb)).mean()
        if self.c.overshoot:
            extra, over_rew = self.overshoot_loss(b, hs, zs, post)
            total = total + extra
        logs = dict(recon=recon.mean().item(), kl=dyn.mean().item(), reward=rew.mean().item(), cont=cont.mean().item())
        if self.c.overshoot:
            logs["dream_reward"] = over_rew
        return total, hs.detach(), zs.detach(), logs

    def overshoot_loss(self, b, hs, zs, post):
        """Dream several steps along actions that were really taken, then grade the result.

        Without this the reward head may rely on cues present only in posterior states. Here, it
        spotted meteor hits by a life icon vanishing, which dreams rarely showed, so dreamed
        meteors were harmless and the agent never learned to avoid them."""
        c, (T, B) = self.c, b["action"].shape
        t, e = torch.randint(0, T - c.overshoot, (c.over_starts,)), torch.randint(0, B, (c.over_starts,))
        h, z, alive = hs[t, e], zs[t, e], torch.ones(c.over_starts)
        total, rew_sum = 0.0, 0.0
        for k in range(1, c.overshoot + 1):
            alive = alive * (~b["first"][t + k, e])  # never dream across an episode boundary
            h = self.recur(h, z, b["action"][t + k, e])
            prior = self.prior_logits(h)
            z = self.sample(prior)
            target, feat = post[t + k, e].detach(), torch.cat([h, z], -1)
            kl = (target.exp() * (target - prior)).sum((-1, -2)).clamp(min=c.free_bits)
            rew = self.twohot.loss(self.reward(feat), b["reward"][t + k, e])
            cont = F.binary_cross_entropy_with_logits(self.cont(feat).squeeze(-1), (~b["terminal"][t + k, e]).float(), reduction="none")
            total = total + (alive * (0.5 * kl + c.over_scale * (rew + cont))).mean() / c.overshoot
            rew_sum += (alive * rew).mean().item() / c.overshoot
        return total, rew_sum


def lambda_returns(reward, cont, value, gamma, lam):
    """reward/cont/value have H+1 entries for s_0..s_H; entry t+1 is the outcome of action t."""
    ret, out = value[-1], []
    for t in reversed(range(len(value) - 1)):
        ret = reward[t + 1] + gamma * cont[t + 1] * ((1 - lam) * value[t + 1] + lam * ret)
        out.append(ret)
    return torch.stack(out[::-1])


class ActorCritic(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        self.actor = Head(c, ACTIONS, 2, zero=True)
        self.critic = Head(c, c.bins, 2, zero=True)
        self.slow = Head(c, c.bins, 2, zero=True)
        self.slow.load_state_dict(self.critic.state_dict())
        self.slow.requires_grad_(False)
        self.register_buffer("scale", torch.tensor(1.0))

    def policy(self, feat):
        p = 0.99 * self.actor(feat).softmax(-1) + 0.01 / ACTIONS
        return torch.distributions.Categorical(probs=p)

    def loss(self, wm, h, z):
        c = self.c
        with torch.no_grad():
            feats, acts = [torch.cat([h, z], -1)], []
            for _ in range(c.horizon):
                a = self.policy(feats[-1]).sample()
                h, z = wm.imagine_step(h, z, a)
                acts.append(a), feats.append(torch.cat([h, z], -1))
            feat, acts = torch.stack(feats), torch.stack(acts)
            reward = wm.twohot.mean(wm.reward(feat))
            cont = torch.sigmoid(wm.cont(feat).squeeze(-1))
            value = wm.twohot.mean(self.critic(feat))
            ret = lambda_returns(reward, cont, value, c.gamma, c.lam)
            # States past an imagined game over should not contribute.
            w = torch.cat([torch.ones_like(cont[:1]), c.gamma * cont[1:-1]]).cumprod(0)
            lo, hi = torch.quantile(ret.flatten()[:100000], torch.tensor([0.05, 0.95]))
            self.scale.lerp_(hi - lo, 0.01)
            adv = (ret - value[:-1]) / self.scale.clamp(min=1.0)
            slow = wm.twohot.mean(self.slow(feat[:-1]))
        d = self.policy(feat[:-1])
        actor = -(w * (d.log_prob(acts) * adv + c.entropy * d.entropy())).mean()
        logits = self.critic(feat[:-1])
        critic = (w * (wm.twohot.loss(logits, ret) + wm.twohot.loss(logits, slow))).mean()
        return actor + critic, dict(imag_return=ret.mean().item(), entropy=d.entropy().mean().item())

    @torch.no_grad()
    def update_slow(self, tau=0.02):
        for s, p in zip(self.slow.parameters(), self.critic.parameters()):
            s.lerp_(p, tau)
