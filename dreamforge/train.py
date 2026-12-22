"""Train DreamForge: act in the real game, learn the simulator, learn to play inside it."""
import argparse, json, os, time
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
from .env import ACTIONS, Starfall
from .model import ActorCritic, Config, WorldModel
from .power import wait_for_power
from .replay import KEYS, Replay


class DreamPolicy:
    """Runs the learned agent on real pixels, carrying its recurrent belief state."""

    def __init__(self, wm, ac, n, greedy=False):
        self.wm, self.ac, self.greedy = wm, ac, greedy
        self.h, self.z = wm.initial(n)
        self.a = torch.zeros(n, dtype=torch.long)

    @torch.no_grad()
    def __call__(self, tr):
        emb = self.wm.embed(torch.from_numpy(tr["obs"]))
        self.h, self.z, _ = self.wm.observe_step(self.h, self.z, self.a, emb, torch.from_numpy(tr["first"]))
        d = self.ac.policy(torch.cat([self.h, self.z], -1))
        self.a = d.probs.argmax(-1) if self.greedy else d.sample()
        return self.a.numpy()


def evaluate(act, episodes=64, seed=10_000):
    """Mean over one full episode in each of `episodes` parallel games (no short-episode bias)."""
    env = Starfall(episodes, seed)
    tr, total, alive = env.reset(), np.zeros(episodes), np.ones(episodes, bool)
    length = np.zeros(episodes)
    while alive.any():
        tr = env.step(act(tr, env))
        total += tr["reward"] * alive
        length += alive
        alive &= ~tr["last"]
    return total, length


def save(path, wm, ac, c):
    torch.save(dict(wm=wm.state_dict(), ac=ac.state_dict(), config=asdict(c)), path)


def load(path):
    k = torch.load(path, weights_only=True)
    c = Config(**k["config"])
    wm, ac = WorldModel(c), ActorCritic(c)
    wm.load_state_dict(k["wm"]), ac.load_state_dict(k["ac"])
    return wm.eval(), ac.eval(), c


def save_resume(path, step, minutes, nets, opts, env, buf, actor, tr, rng):
    """Everything needed to continue bit-for-bit. Written to a temp file first so a power cut
    mid-write cannot destroy the previous checkpoint."""
    arrays = {k: getattr(buf, k)[:buf.len] for k in KEYS}
    state = dict(step=step, minutes=minutes, nets=[n.state_dict() for n in nets], opts=[o.state_dict() for o in opts],
                 env=env, arrays=arrays, buf_rng=buf.rng, actor=(actor.h, actor.z, actor.a), tr=tr, rng=rng, torch_rng=torch.get_rng_state())
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--frames", type=int, default=60_000)
    p.add_argument("--envs", type=int, default=8)
    p.add_argument("--prefill", type=int, default=2_000)
    p.add_argument("--updates", type=int, default=1, help="gradient steps per vectorised env step")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--length", type=int, default=32)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--eval-every", type=int, default=6_000)
    p.add_argument("--no-memory", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    out = Path("runs") / a.name
    out.mkdir(parents=True, exist_ok=True)
    c = Config(memory=not a.no_memory)
    wm, ac = WorldModel(c), ActorCritic(c)
    ac_params = [q for q in ac.parameters() if q.requires_grad]
    wopt = torch.optim.Adam(wm.parameters(), c.model_lr, eps=1e-8)
    aopt = torch.optim.Adam(ac_params, c.ac_lr, eps=1e-5)
    steps = a.frames // a.envs
    env, buf = Starfall(a.envs, a.seed), Replay(steps + 1, a.envs, seed=a.seed)
    rng, actor = np.random.default_rng(a.seed), DreamPolicy(wm, ac, a.envs)
    tr, start = env.reset(), time.time()
    buf.add(np.zeros(a.envs, int), tr)
    alogs = {}
    first_step, ckpt = 1, out / "resume.pt"
    if ckpt.exists():  # our own file: it holds NumPy and environment objects, so needs full unpickling
        k = torch.load(ckpt, weights_only=False)
        for o, sd in zip((wm, ac, wopt, aopt), k["nets"] + k["opts"]):
            o.load_state_dict(sd)
        env, tr, rng, buf.rng = k["env"], k["tr"], k["rng"], k["buf_rng"]
        buf.len = len(k["arrays"]["obs"])
        for name, v in k["arrays"].items():
            getattr(buf, name)[:buf.len] = v
        actor.h, actor.z, actor.a = k["actor"]
        torch.set_rng_state(k["torch_rng"])
        first_step, start = k["step"] + 1, time.time() - 60 * k["minutes"]
        print(f"resumed at {k['step'] * a.envs} frames", flush=True)
    log = open(out / "log.jsonl", "a" if first_step > 1 else "w")
    for step in range(first_step, steps + 1):
        if step % 25 == 0:
            start += wait_for_power()
        frames, act = step * a.envs, actor(tr)
        if frames <= a.prefill:
            act = rng.integers(0, ACTIONS, a.envs)
            actor.a = torch.from_numpy(act)
        tr = env.step(act)
        buf.add(act, tr)
        if frames < a.prefill:
            continue
        for _ in range(a.updates):
            loss, h, z, logs = wm.loss(buf.sample(a.batch, a.length))
            wopt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(wm.parameters(), 100.0)
            wopt.step()
            if step % c.ac_every:
                continue
            i = torch.randperm(a.batch * a.length)[:c.starts]
            aloss, alogs = ac.loss(wm, h.flatten(0, 1)[i], z.flatten(0, 1)[i])
            aopt.zero_grad(set_to_none=True)
            aloss.backward()
            torch.nn.utils.clip_grad_norm_(ac_params, 100.0)
            aopt.step()
            ac.update_slow()
        if frames % a.eval_every < a.envs or step == steps:
            pol = DreamPolicy(wm, ac, 32)
            score, length = evaluate(lambda t, _: pol(t), 32, seed=5_000)
            row = dict(frames=frames, score=float(score.mean()), length=float(length.mean()),
                       minutes=(time.time() - start) / 60, **logs, **alogs)
            print(json.dumps({k: round(v, 3) for k, v in row.items()}), flush=True)
            log.write(json.dumps(row) + "\n"), log.flush()
            save(out / "model.pt", wm, ac, c)
            save_resume(ckpt, step, row["minutes"], (wm, ac), (wopt, aopt), env, buf, actor, tr, rng)


if __name__ == "__main__":
    main()
