"""Model-free baseline: PPO with four stacked frames (so velocity is observable)."""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from .env import ACTIONS, Starfall
from .train import evaluate


class Net(nn.Module):
    def __init__(self, d=24, stack=4):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(3 * stack, d, 4, 2, 1), nn.SiLU(), nn.Conv2d(d, 2 * d, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(2 * d, 4 * d, 4, 2, 1), nn.SiLU(), nn.Flatten(), nn.Linear(64 * d, 256), nn.SiLU())
        self.pi, self.v = nn.Linear(256, ACTIONS), nn.Linear(256, 1)
        nn.init.orthogonal_(self.pi.weight, 0.01), nn.init.zeros_(self.pi.bias)

    def forward(self, x):
        h = self.body(x.float() / 255 - 0.5)
        return torch.distributions.Categorical(logits=self.pi(h)), self.v(h).squeeze(-1)


class Stack:
    def __init__(self, n, k=4):
        self.x = np.zeros((n, 3 * k, 32, 32), np.uint8)

    def __call__(self, tr):
        o = tr["obs"].transpose(0, 3, 1, 2)
        self.x = np.concatenate([self.x[:, 3:], o], 1)
        f = tr["first"]
        self.x[f] = np.tile(o[f], (1, self.x.shape[1] // 3, 1, 1))
        return torch.from_numpy(self.x)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--frames", type=int, default=60_000)
    p.add_argument("--envs", type=int, default=8)
    p.add_argument("--rollout", type=int, default=128)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--eval-every", type=int, default=6_000)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    out = Path("runs") / a.name
    out.mkdir(parents=True, exist_ok=True)
    net, env, st = Net(), Starfall(a.envs, a.seed), Stack(a.envs)
    opt = torch.optim.Adam(net.parameters(), a.lr, eps=1e-5)
    gamma, lam, start, nxt = 0.98, 0.95, time.time(), a.eval_every
    tr = env.reset()
    x, last = st(tr), tr["last"]
    log = open(out / "log.jsonl", "w")
    iters = -(-a.frames // (a.envs * a.rollout))
    for it in range(1, iters + 1):
        X, A, L, V, R, T, M = [], [], [], [], [], [], []
        with torch.no_grad():
            for _ in range(a.rollout):
                d, v = net(x)
                act = d.sample()
                X.append(x), A.append(act), L.append(d.log_prob(act)), V.append(v)
                M.append(torch.from_numpy(~last))  # the step after `last` is a reset: ignore it
                tr = env.step(act.numpy())
                x, last = st(tr), tr["last"]
                R.append(torch.from_numpy(tr["reward"])), T.append(torch.from_numpy(tr["terminal"]))
            V.append(net(x)[1])
            adv, g = [], torch.zeros(a.envs)
            for t in reversed(range(a.rollout)):
                delta = R[t] + gamma * V[t + 1] * (~T[t]) - V[t]
                follow = M[t + 1] if t + 1 < a.rollout else torch.ones(a.envs, dtype=torch.bool)
                g = delta + gamma * lam * follow * g
                adv.append(g)
        X, A, L, M = (torch.stack(q).flatten(0, 1) for q in (X, A, L, M))
        adv = torch.stack(adv[::-1]).flatten()
        ret = adv + torch.stack(V[:-1]).flatten()
        keep = M.nonzero().squeeze(-1)
        for _ in range(a.epochs):
            for i in keep[torch.randperm(len(keep))].split(256):
                d, v = net(X[i])
                ad = (adv[i] - adv[i].mean()) / (adv[i].std() + 1e-8)
                ratio = (d.log_prob(A[i]) - L[i]).exp()
                loss = -torch.min(ratio * ad, ratio.clamp(0.8, 1.2) * ad).mean() \
                    + 0.5 * (v - ret[i]).square().mean() - 0.01 * d.entropy().mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
        frames = it * a.envs * a.rollout
        if frames >= nxt or it == iters:
            nxt += a.eval_every
            s2 = Stack(32)
            with torch.no_grad():
                score, length = evaluate(lambda t, _: net(s2(t))[0].sample().numpy(), 32, seed=5_000)
            row = dict(frames=frames, score=float(score.mean()), length=float(length.mean()), minutes=(time.time() - start) / 60)
            print(json.dumps({k: round(v, 3) for k, v in row.items()}), flush=True)
            log.write(json.dumps(row) + "\n"), log.flush()
            torch.save(net.state_dict(), out / "model.pt")


if __name__ == "__main__":
    main()
