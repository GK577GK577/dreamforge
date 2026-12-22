"""World model (RSSM) and actor-critic, following DreamerV3 at laptop scale."""
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F
from .env import ACTIONS


@dataclass
class Config:
    deter: int = 256
    groups: int = 16
    classes: int = 16
    hidden: int = 256
    depth: int = 16
    bins: int = 41
    unimix: float = 0.01
    free_bits: float = 1.0
    horizon: int = 15
    starts: int = 192  # imagined rollouts per update, subsampled from the replay batch
    gamma: float = 0.98
    lam: float = 0.95
    entropy: float = 3e-3
    model_lr: float = 1e-3
    ac_lr: float = 2e-4
    ac_every: int = 2  # world-model updates per actor-critic update
    salience: float = 10.0  # extra reconstruction weight for pixels that differ from the average frame
    memory: bool = True  # ablation: False removes the recurrent state

    @property
    def stoch(self):
        return self.groups * self.classes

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


class WorldModel(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c, d = c, c.depth
        self.enc = nn.Sequential(
            nn.Conv2d(3, d, 4, 2, 1), nn.SiLU(), nn.Conv2d(d, 2 * d, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(2 * d, 4 * d, 4, 2, 1), nn.SiLU(), nn.Flatten())
        self.inp = nn.Sequential(nn.Linear(c.stoch + ACTIONS, c.hidden, bias=False), nn.LayerNorm(c.hidden), nn.SiLU())
        self.gru = nn.Linear(c.hidden + c.deter, 3 * c.deter, bias=False)
        self.gru_norm = nn.LayerNorm(3 * c.deter)
        self.prior = mlp(c.deter, c.stoch, c.hidden)
        self.post = mlp(c.deter + 64 * d, c.stoch, c.hidden)
        self.dec_in = nn.Linear(c.feat, 64 * d)
        self.dec = nn.Sequential(
            nn.SiLU(), nn.ConvTranspose2d(4 * d, 2 * d, 4, 2, 1), nn.SiLU(),
            nn.ConvTranspose2d(2 * d, d, 4, 2, 1), nn.SiLU(), nn.ConvTranspose2d(d, 3, 4, 2, 1))
        self.reward = mlp(c.feat, c.bins, c.hidden, zero=True)
        self.cont = mlp(c.feat, 1, c.hidden)
        self.twohot = TwoHot(c.bins)

    def initial(self, n):
        return torch.zeros(n, self.c.deter), torch.zeros(n, self.c.stoch)

    def logits(self, x):
        p = x.unflatten(-1, (self.c.groups, self.c.classes)).softmax(-1)
        return ((1 - self.c.unimix) * p + self.c.unimix / self.c.classes).log()

    @staticmethod
    def sample(logits):
        p = logits.exp()
        g = -torch.log(-torch.log(torch.rand_like(p).clamp(1e-9, 1 - 1e-7)))
        hard = F.one_hot((logits + g).argmax(-1), p.shape[-1]).float()
        return (hard + p - p.detach()).flatten(-2)

    def recur(self, h, z, action):
        x = self.inp(torch.cat([z, F.one_hot(action, ACTIONS).float()], -1))
        r, n, u = self.gru_norm(self.gru(torch.cat([x, h], -1))).chunk(3, -1)
        u = torch.sigmoid(u - 1)
        return u * torch.tanh(torch.sigmoid(r) * n) + (1 - u) * h

    def embed(self, obs):
        x = obs.float().div(255).sub(0.5).movedim(-1, -3)
        return self.enc(x.flatten(0, -4)).unflatten(0, x.shape[:-3])

    def observe_step(self, h, z, action, emb, first):
        keep = (~first).float().unsqueeze(-1)
        h, z, action = h * keep, z * keep, action * (~first)
        if not self.c.memory:
            h, z = torch.zeros_like(h), torch.zeros_like(z)
        h = self.recur(h, z, action)
        post = self.logits(self.post(torch.cat([h, emb], -1)))
        return h, self.sample(post), post

    def imagine_step(self, h, z, action):
        h = self.recur(h, z, action)
        return h, self.sample(self.logits(self.prior(h)))

    def decode(self, feat):
        x = self.dec_in(feat.flatten(0, -2)).unflatten(-1, (4 * self.c.depth, 4, 4))
        return self.dec(x).add(0.5).movedim(-3, -1).unflatten(0, feat.shape[:-1])

    def loss(self, b):
        emb = self.embed(b["obs"])
        h, z = self.initial(emb.shape[1])
        hs, zs, posts = [], [], []
        for t in range(emb.shape[0]):
            h, z, p = self.observe_step(h, z, b["action"][t], emb[t], b["first"][t])
            hs.append(h), zs.append(z), posts.append(p)
        hs, zs, post = torch.stack(hs), torch.stack(zs), torch.stack(posts)
        prior = self.logits(self.prior(hs))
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
        logs = dict(recon=recon.mean().item(), kl=dyn.mean().item(), reward=rew.mean().item(), cont=cont.mean().item())
        return total, hs.detach(), zs.detach(), logs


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
        self.actor = mlp(c.feat, ACTIONS, c.hidden, 2, zero=True)
        self.critic = mlp(c.feat, c.bins, c.hidden, 2, zero=True)
        self.slow = mlp(c.feat, c.bins, c.hidden, 2, zero=True)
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
