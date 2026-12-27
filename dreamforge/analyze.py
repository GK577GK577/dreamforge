"""Evaluate trained runs on held-out seeds and write results/. Usage: python -m dreamforge.analyze scores|openloop|dreams|probes|figures"""
import json, sys
from pathlib import Path
import numpy as np
import torch
from .env import METEOR, STAR, Starfall, heuristic
from .joint_prior import load_joint
from .ppo import Net, Stack
from .train import DreamPolicy, evaluate, load

RUNS, OUT = Path("runs"), Path("results")
EPISODES, EVAL_SEED = 256, 10_000


def write(name, data):
    OUT.mkdir(exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(data, indent=1))
    print(json.dumps(data, indent=1)[:3000])


def agent(run, n):
    if run.name.startswith("ppo"):
        net, st = Net(), Stack(n)
        net.load_state_dict(torch.load(run / "model.pt", weights_only=True))
        return torch.no_grad()(lambda t, _: net(st(t))[0].sample().numpy())
    wm, ac, _ = load(run / "model.pt")
    pol = DreamPolicy(wm, ac, n)
    return lambda t, _: pol(t)


def scores():
    rng, res = np.random.default_rng(0), {}
    for name, f in (("random", lambda t, e: rng.integers(0, 3, e.n)), ("heuristic (reads true state)", lambda t, e: heuristic(e))):
        s, l = evaluate(f, EPISODES, EVAL_SEED)
        res[name] = dict(mean=s.mean(), ci95=1.96 * s.std(ddof=1) / len(s) ** 0.5, length=l.mean(), seeds=[s.mean()])
    for group in ("dream", "nomem", "ppo", "ppo-long"):
        per = []
        for run in sorted(RUNS.glob(f"{group}-s?")):
            if (run / "model.pt").exists():
                torch.manual_seed(0)
                per.append(evaluate(agent(run, EPISODES), EPISODES, EVAL_SEED))
        if per:
            m = np.array([s.mean() for s, _ in per])
            # Three training seeds: Student-t interval over seeds, not over episodes.
            t = {2: 12.71, 3: 4.30}.get(len(m), float("nan"))
            res[group] = dict(mean=m.mean(), ci95=t * m.std(ddof=1) / len(m) ** 0.5 if len(m) > 1 else None,
                              length=np.mean([l.mean() for _, l in per]), seeds=m.tolist())
    write("scores", res)


def rollout(run, steps, n, seed, eps=0.3):
    """Real trajectories from the agent (with exploration), plus posterior states and true state."""
    wm, ac, c = load(run / "model.pt")
    env, pol, rng = Starfall(n, seed), DreamPolicy(wm, ac, n), np.random.default_rng(seed)
    tr, a, rec = env.reset(), np.zeros(n, int), []
    for _ in range(steps):
        prev, act = a, pol(tr)
        rec.append(dict(obs=tr["obs"], action=prev, first=tr["first"], h=pol.h.numpy().copy(), z=pol.z.numpy().copy(),
                        ship=env.ship.copy(), lives=env.lives.copy(), active=env.active.copy(), star=env.star.copy(),
                        x=env.x.copy(), y=env.y.copy(), dx=env.dx.copy(), vy=env.vy.copy()))
        a = np.where(rng.random(n) < eps, rng.integers(0, 3, n), act)
        pol.a = torch.from_numpy(a)
        tr = env.step(a)
    return wm, {k: np.stack([r[k] for r in rec]) for k in rec[0]}


@torch.no_grad()
def openloop(ctx=20, horizon=40, n=256):
    res = {}
    for run in sorted(RUNS.glob("dream-s?")):
        torch.manual_seed(0)
        wm, d = rollout(run, ctx + horizon, n, 20_000)
        ok = ~d["first"][1:].any(0)  # windows within a single episode
        real = torch.from_numpy(d["obs"][:, ok]).float() / 255
        act = torch.from_numpy(d["action"][:, ok])
        h, z = (torch.from_numpy(d[k][ctx - 1, ok]) for k in "hz")
        dream, frozen, blind = [], [], []
        mean = real.mean((0, 1))
        for t in range(ctx, ctx + horizon):
            h, z = wm.imagine_step(h, z, act[t])
            mse = lambda p: (p - real[t]).square().sum((-1, -2, -3)).mean().item()
            dream.append(mse(wm.decode(torch.cat([h, z], -1)))), frozen.append(mse(real[ctx - 1])), blind.append(mse(mean))
        res[run.name] = dict(windows=int(ok.sum()), dream=dream, frozen_frame=frozen, mean_frame=blind)
    write("openloop", res)


def count_objects(img):
    """Average number of star- or meteor-coloured 9-pixel sprites per frame."""
    hit = sum(((img - torch.tensor(c.astype("f4")) / 255).square().sum(-1) < 0.2).float() for c in (STAR, METEOR))
    return (hit.sum((-1, -2)) / 9).mean().item()


@torch.no_grad()
def dreams(ctx=20, horizon=50, n=128):
    """Do long dreams stay populated? Compares independent and staged sampling."""
    res = {}
    for run in sorted(RUNS.glob("dream-s?")):
        torch.manual_seed(0)
        wm, d = rollout(run, ctx + horizon, n, 20_000)
        ok = ~d["first"][1:].any(0)
        real, act = torch.from_numpy(d["obs"][:, ok]).float() / 255, torch.from_numpy(d["action"][:, ok])
        out = dict(windows=int(ok.sum()), real=[count_objects(real[t]) for t in range(ctx, ctx + horizon)])
        j = load_joint(run, wm.c)
        for name, step in (("independent", wm.imagine_step), ("staged", lambda *s: j.imagine_step(wm, *s))):
            h, z = (torch.from_numpy(d[k][ctx - 1, ok]) for k in "hz")
            cnt, err = [], []
            for t in range(ctx, ctx + horizon):
                h, z = step(h, z, act[t])
                img = wm.decode(torch.cat([h, z], -1))
                cnt.append(count_objects(img)), err.append((img - real[t]).square().sum((-1, -2, -3)).mean().item())
            out[name], out[name + "_error"] = cnt, err
        res[run.name] = out
    write("dreams", res)


def ridge_r2(X, Y, group, lam=10.0):
    """Closed-form ridge probe, split by environment so no trajectory is in both halves."""
    tr = group % 2 == 0
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-3
    X, ym = (X - mu) / sd, Y[tr].mean(0)
    W = np.linalg.solve(X[tr].T @ X[tr] + lam * np.eye(X.shape[1]), X[tr].T @ (Y[tr] - ym))
    err, var = (Y[~tr] - ym - X[~tr] @ W) ** 2, (Y[~tr] - Y[~tr].mean(0)) ** 2
    return 1 - err.sum(0) / var.sum(0)


def probes(n=128, steps=300):
    """Can a linear map read game state from the latent? Velocity is the interesting row:
    a single frame does not contain it."""
    res = {}
    for run in sorted(RUNS.glob("dream-s?")):
        torch.manual_seed(0)
        _, d = rollout(run, steps, n, 30_000)
        g = np.broadcast_to(np.arange(n), (steps, n))
        one = (d["active"].sum(-1) == 1) & ~d["first"]
        s = d["active"][one].argmax(-1)[:, None]
        pick = lambda k: np.take_along_axis(d[k][one], s, 1)[:, 0].astype(float)
        # Objects need two frames on screen before velocity is observable at all.
        moved = pick("y") >= 8
        Y = np.stack([d["ship"][one], d["lives"][one]] + [pick(k) for k in ("x", "y", "dx", "vy", "star")], 1).astype(float)[moved]
        G = g[one][moved]
        latent = np.concatenate([d["h"], d["z"]], -1)[one][moved].astype(float)
        pix = d["obs"][one][moved].reshape(len(G), -1).astype(float) / 255
        names = ["ship x", "lives", "object x", "object y", "object horizontal velocity", "object fall speed", "object is a star"]
        res[run.name] = dict(samples=len(G), latent=dict(zip(names, ridge_r2(latent, Y, G))),
                             single_frame=dict(zip(names, ridge_r2(pix, Y, G))))
    write("probes", res)


def figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "figure.dpi": 150})
    sc = json.loads((OUT / "scores.json").read_text())
    C = {"dream": ("#2563eb", "DreamForge"), "nomem": ("#d97706", "DreamForge, two frames only"), "ppo": ("#6b7280", "PPO")}
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for g, (col, lab) in C.items():
        L = [[json.loads(l) for l in open(r / "log.jsonl")] for r in sorted(RUNS.glob(f"{g}-s?"))]
        if not L:
            continue
        k = min(map(len, L))
        x, Y = [r["frames"] / 1000 for r in L[0][:k]], np.array([[r["score"] for r in l[:k]] for l in L])
        ax.plot(x, Y.mean(0), color=col, label=lab, lw=2)
        ax.fill_between(x, Y.min(0), Y.max(0), color=col, alpha=0.15, lw=0)
    for n, lab in (("heuristic (reads true state)", "Heuristic with true state"), ("random", "Random")):
        ax.axhline(sc[n]["mean"], color="#111", ls=":", lw=1)
        ax.text(1, sc[n]["mean"] + 0.25, lab, fontsize=8)
    ax.set(xlabel="Real game frames (thousands)", ylabel="Score per episode")
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0.02, 0.93))
    fig.tight_layout(), fig.savefig(OUT / "learning_curves.png")

    o = json.loads((OUT / "openloop.json").read_text())
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for k, col, lab in (("dream", "#2563eb", "Dream"), ("frozen_frame", "#6b7280", "Repeat last frame"), ("mean_frame", "#d97706", "Average frame")):
        Y = np.array([v[k] for v in o.values()])
        ax.plot(range(1, Y.shape[1] + 1), Y.mean(0), color=col, label=lab, lw=2)
    ax.set(xlabel="Steps imagined without seeing the game", ylabel="Squared pixel error", ylim=(0, None))
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(), fig.savefig(OUT / "openloop.png")

    torch.manual_seed(0)
    wm, d = rollout(RUNS / best(), 60, 64, 20_000)
    e = int(np.flatnonzero(~d["first"][1:].any(0))[0])
    h, z = (torch.from_numpy(d[k][19, e:e + 1]) for k in "hz")
    ims = []
    with torch.no_grad():
        for t in range(20, 60):
            h, z = wm.imagine_step(h, z, torch.from_numpy(d["action"][t, e:e + 1]))
            ims.append(wm.decode(torch.cat([h, z], -1))[0].clamp(0, 1).numpy())
    pick = [0, 2, 4, 7, 10, 14, 19, 29, 39]
    fig, ax = plt.subplots(2, len(pick), figsize=(9, 2.3))
    for j, t in enumerate(pick):
        ax[0, j].imshow(d["obs"][20 + t, e]), ax[1, j].imshow(ims[t])
        ax[0, j].set_title(f"+{t + 1}", fontsize=8)
        for r in (0, 1):
            ax[r, j].set(xticks=[], yticks=[])
    ax[0, 0].set_ylabel("Real"), ax[1, 0].set_ylabel("Dream")
    fig.tight_layout(), fig.savefig(OUT / "filmstrip.png")


def best():
    """The demo uses the median-scoring seed, not the luckiest one."""
    s = json.loads((OUT / "scores.json").read_text())["dream"]["seeds"]
    return f"dream-s{int(np.argsort(s)[len(s) // 2])}"


if __name__ == "__main__":
    torch.set_num_threads(2)
    globals()[sys.argv[1]]()
