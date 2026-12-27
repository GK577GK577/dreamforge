from dataclasses import replace
import numpy as np
import torch
from dreamforge.env import LIFE, METEOR, SHIP_Y, STAR, Starfall, heuristic
from dreamforge.joint_prior import JointPrior
from dreamforge.model import ActorCritic, Config, TwoHot, WorldModel, lambda_returns
from dreamforge.replay import Replay
from dreamforge.train import evaluate

SMALL = Config(channels=8, groups=2, classes=4, hidden=32, depth=4, horizon=4, overshoot=2)


def place(env, star, y=SHIP_Y - 2):
    env.active[0, 0], env.star[0, 0] = True, star
    env.x[0, 0], env.y[0, 0], env.dx[0, 0], env.vy[0, 0] = env.ship[0], y, 0, 1


def test_star_rewards_and_meteor_costs_life():
    env = Starfall(1, 0, spawn_p=0)
    env.reset()
    place(env, True)
    assert env.step([0])["reward"][0] == 1 and env.lives[0] == 3
    place(env, False)
    assert env.step([0])["reward"][0] == -1 and env.lives[0] == 2
    assert not env.active.any()


def test_game_over_then_reset():
    env = Starfall(1, 0, spawn_p=0)
    env.reset()
    env.lives[0] = 1
    place(env, False)
    tr = env.step([0])
    assert tr["terminal"][0] and tr["last"][0] and not tr["first"][0]
    tr = env.step([1])
    assert tr["first"][0] and tr["reward"][0] == 0 and env.lives[0] == 3


def test_time_limit_is_not_terminal():
    env = Starfall(1, 0, spawn_p=0)
    env.reset()
    for _ in range(300):
        tr = env.step([0])
    assert tr["last"][0] and not tr["terminal"][0]


def test_env_is_deterministic_per_seed_and_rendered():
    a, b = Starfall(4, 7), Starfall(4, 7)
    a.reset(), b.reset()
    seen = set()
    for _ in range(80):
        x, y = a.step([0, 1, 2, 0])["obs"], b.step([0, 1, 2, 0])["obs"]
        assert (x == y).all()
        seen |= {tuple(c) for c in x.reshape(-1, 3)[::1]}
    assert {tuple(STAR), tuple(METEOR), tuple(LIFE)} <= seen


def test_heuristic_beats_random():
    r = np.random.default_rng(0)
    good, _ = evaluate(lambda t, e: heuristic(e), 16)
    bad, _ = evaluate(lambda t, e: r.integers(0, 3, e.n), 16)
    assert good.mean() > bad.mean() + 5


def test_replay_windows_are_contiguous():
    buf = Replay(50, 2)
    for t in range(50):
        buf.add(np.full(2, t), dict(obs=np.full((2, 32, 32, 3), t), reward=np.full(2, t), first=[t == 0] * 2, terminal=[False] * 2))
    b = buf.sample(64, 10)
    assert (b["action"][1:] - b["action"][:-1] == 1).all()
    assert (b["obs"][..., 0, 0, 0] == b["reward"]).all()
    assert b["action"].max() == 49 or b["action"].min() == 0


def test_twohot_roundtrip():
    x, th = torch.tensor([-20.0, -1.0, 0.0, 0.3, 1.0, 50.0]), TwoHot(41)
    enc = th.encode(x)
    assert torch.allclose(enc.sum(-1), torch.ones(6))
    assert torch.allclose(th.mean(enc.clamp(min=1e-12).log()), x, atol=1e-3, rtol=1e-3)


def test_lambda_returns_by_hand():
    r, c, v = torch.tensor([9.0, 1.0, 2.0]), torch.tensor([9.0, 1.0, 0.0]), torch.tensor([9.0, 4.0, 100.0])
    # t=1: 2 + 0 (terminal). t=0: 1 + .9 * (.5 * 4 + .5 * 2)
    assert torch.allclose(lambda_returns(r, c, v, 0.9, 0.5), torch.tensor([3.7, 2.0]))


def batch(T=6, B=3):
    first = torch.zeros(T, B, dtype=torch.bool)
    first[0] = True
    return dict(obs=torch.randint(0, 255, (T, B, 32, 32, 3), dtype=torch.uint8), action=torch.randint(0, 3, (T, B)),
                reward=torch.zeros(T, B), first=first, terminal=torch.zeros(T, B, dtype=torch.bool))


def test_every_world_model_parameter_learns():
    # Free bits legitimately silence the prior while KL < 1 nat, so disable them here.
    wm = WorldModel(replace(SMALL, free_bits=0.0))
    torch.nn.init.normal_(wm.reward.mlp[-1].weight)  # zero-initialised output blocks upstream gradients
    wm.loss(batch())[0].backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in wm.parameters())


def test_actor_loss_never_touches_world_model():
    wm, ac = WorldModel(SMALL), ActorCritic(SMALL)
    h, z = wm.initial(5)
    ac.loss(wm, h, z)[0].backward()
    assert all(p.grad is None for p in wm.parameters())
    assert all(p.grad is None for p in ac.slow.parameters())
    assert ac.critic.mlp[-1].weight.grad.abs().sum() > 0


def test_first_flag_erases_history():
    wm = WorldModel(SMALL).eval()
    emb, first = wm.embed(batch(1, 2)["obs"][0]), torch.ones(2, dtype=torch.bool)
    a = wm.observe_step(*wm.initial(2), torch.zeros(2, dtype=torch.long), emb, first)
    b = wm.observe_step(torch.randn(2, SMALL.deter), torch.randn(2, SMALL.stoch), torch.ones(2, dtype=torch.long), emb, first)
    assert torch.allclose(a[0], b[0]) and torch.allclose(a[2], b[2])


def test_ablation_sees_exactly_two_frames():
    def last_state(memory, change):
        torch.manual_seed(0)
        wm, b = WorldModel(replace(SMALL, memory=memory)).eval(), batch(5, 2)
        if change is not None:
            b["obs"][change] = 255 - b["obs"][change]
        torch.manual_seed(1)
        h, z = wm.initial(2)
        for t in range(5):
            h, z, post = wm.observe_step(h, z, b["action"][t], wm.embed(b["obs"][t]), b["first"][t])
        return torch.cat([h, post.flatten(1)], -1)

    for change, seen_with, seen_without in ((2, True, False), (3, True, True), (4, True, True)):
        assert torch.equal(last_state(True, None), last_state(True, change)) != seen_with
        assert torch.equal(last_state(False, None), last_state(False, change)) != seen_without


def test_staged_sampler_starts_as_the_original_prior_and_samples_validly():
    wm, j = WorldModel(SMALL), JointPrior(SMALL, width=8, passes=4)
    h, m = torch.randn(3, SMALL.deter), SMALL.cells * SMALL.groups
    z = torch.zeros(3, m, SMALL.classes)
    assert torch.allclose(j(wm, h, z, torch.zeros(3, m, dtype=torch.bool)), wm.prior_logits(h), atol=1e-6)
    out = j.sample(wm, h).reshape(3, m, -1)
    assert torch.allclose(out.sum(-1), torch.ones(3, m)) and out.max() == 1  # every variable set exactly once
