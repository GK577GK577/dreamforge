"""Let dreams keep inventing new objects.

The world model's prior samples every latent variable independently. That is fine for motion, which
is nearly deterministic, but a *new* object needs several variables to switch on together, so
independent sampling almost never spawns one and long dreams go empty. This module learns
p(variable | memory, variables already chosen) with random masking and samples in a few passes, as in
MaskGIT. The world model is frozen: only how dreams are sampled changes."""
import argparse, time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from .model import conv
from .replay import Replay
from .train import load


class JointPrior(nn.Module):
    def __init__(self, c, width=48, passes=8):
        super().__init__()
        self.c, self.passes = c, passes
        self.a = conv(c.channels + c.zdim + c.groups, width)
        self.context = nn.Linear(width, width)
        self.b = conv(width, width)
        self.out = nn.Conv2d(width, c.zdim, 1)
        nn.init.zeros_(self.out.weight), nn.init.zeros_(self.out.bias)

    def forward(self, wm, h, z, known):
        """z: (N, cells * groups, classes) one-hot; known: (N, cells * groups) bool. Returns log-probs."""
        c, g = self.c, self.c.grid
        grid = lambda x: x.reshape(len(x), g, g, -1).movedim(-1, 1)
        hg = h.unflatten(-1, (-1, g, g))
        x = self.a(torch.cat([hg, grid(z * known.unsqueeze(-1)), grid(known.float())], 1))
        x = self.b(x + self.context(x.amax((-1, -2)))[..., None, None])
        return wm.logits(wm.prior(hg) + self.out(x))  # starts out identical to the original prior

    @torch.no_grad()
    def sample(self, wm, h):
        n, m = len(h), self.c.cells * self.c.groups
        z, known = torch.zeros(n, m, self.c.classes), torch.zeros(n, m, dtype=torch.bool)
        rank = torch.rand(n, m).argsort(-1).argsort(-1)  # a random reveal order per sample
        for p in range(self.passes):
            now = (rank < m * (p + 1) // self.passes) & ~known
            draw = wm.sample(self(wm, h, z, known)).reshape(n, m, -1)
            z = torch.where(now.unsqueeze(-1), draw, z)
            known |= now
        return z.flatten(1)

    def imagine_step(self, wm, h, z, action):
        h = wm.recur(h, z, action)
        return h, self.sample(wm, h)


def load_joint(run, c):
    j = JointPrior(c)
    j.load_state_dict(torch.load(Path(run) / "joint.pt", weights_only=True))
    return j.eval()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--minutes", type=float, default=4)
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    wm, _, c = load(Path(a.run) / "model.pt")
    wm.requires_grad_(False)
    arrays = torch.load(Path(a.run) / "resume.pt", weights_only=False)["arrays"]  # our own checkpoint
    buf = Replay(len(arrays["obs"]), arrays["obs"].shape[1])
    buf.len = buf.cap
    for k, v in arrays.items():
        getattr(buf, k)[:] = v
    j = JointPrior(c)
    opt = torch.optim.Adam(j.parameters(), 1e-3)
    start, i, avg = time.time(), 0, None
    while time.time() - start < a.minutes * 60:
        with torch.no_grad():
            b = buf.sample(16, 24)
            emb, (h, z), H, Z = wm.embed(b["obs"]), wm.initial(16), [], []
            for t in range(24):
                h, z, _ = wm.observe_step(h, z, b["action"][t], emb[t], b["first"][t])
                if t >= 4:  # let the memory warm up first
                    keep = ~b["first"][t]
                    H.append(h[keep]), Z.append(z[keep])
            H, Z = torch.cat(H), torch.cat(Z).unflatten(-1, (-1, c.classes))
        for _ in range(2):  # two different maskings per batch
            known = torch.rand(Z.shape[:2]) < torch.rand(len(Z), 1)
            nll = -(Z * j(wm, H, Z, known)).sum(-1)
            loss = (nll * ~known).sum() / (~known).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            i += 1
        avg = loss.item() if avg is None else 0.98 * avg + 0.02 * loss.item()
        if i % 200 == 0:
            print(i, round(avg, 5), flush=True)
    torch.save(j.state_dict(), Path(a.run) / "joint.pt")


if __name__ == "__main__":
    main()
