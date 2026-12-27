# DreamForge

**A neural network that learns to simulate a video game from raw pixels, and an agent that learns to play it entirely inside that simulation.** Written from scratch in PyTorch, trained on a laptop CPU, playable in a browser.

![Real game above, dream below](results/filmstrip.png)

*Top: the real game. Bottom: the network's prediction after its input is cut off at step 0. It is told only which way the ship is steered.*

## Try it

**[Play it in your browser](https://gk577gk577.github.io/dreamforge/web/dist/)**, or open `web/dist/index.html` from a local copy. Nothing to install: the network runs in about 150 lines of plain JavaScript, tested against PyTorch. Close the network's eyes and watch it imagine, or steer the dream yourself with the arrow keys.

## Results

Average score over 256 unseen games per run, three training seeds per method.

| Method | Real frames | Score | Individual seeds |
|---|---|---|---|
| Hand-written policy that reads the game's internal state | - | 12.8 | - |
| **DreamForge** | **60,000** | **9.7** | 10.6, 8.1, 10.4 |
| DreamForge without long-term memory (sees two frames) | 60,000 | 3.5 | 0.6, 4.9, 5.0 |
| PPO, four stacked frames | 1,000,000 | 10.2 | 10.9, 9.3, 10.5 |
| PPO, four stacked frames | 60,000 | 0.0 | 0.3, -0.1, -0.1 |
| Random | - | 0.1 | - |

**DreamForge reaches PPO-level play from about 14 times fewer real frames.** PPO's three-seed average first passed 9.7 at roughly 850,000 frames (periodic 32-game checks). With a full million frames PPO ends slightly ahead, and the gap is well within the variation between seeds. The saving is in real experience, not computation: PPO's million frames took about 30 minutes to train, DreamForge about 3 hours.

**Memory matters.** The same system limited to the current and previous frame scored 3.5, and its best seed (5.0) fell short of the full model's worst (8.1). Two of its three seeds were still improving at 60,000 frames, so this shows slower learning, not a proven ceiling.

![Learning curves](results/learning_curves.png)

## How it works

1. **World model.** A CNN encodes each 32x32 frame. A convolutional GRU keeps an 8x8 grid of memory, plus three 8-way categorical variables per cell for anything unpredictable. Heads predict the next frame, reward and game over.
2. **Agent.** An actor and critic train only on imagined 12-step rollouts, using lambda-returns.
3. **Loop.** Play the real game a little, improve the simulator, practise inside it, repeat.

The training recipe (KL balancing, free bits, two-hot regression, percentile return scaling) follows [DreamerV3](https://arxiv.org/abs/2301.04104). The parts below are where this project departs from it.

## What went wrong, and what fixed it

Each problem was found by measuring where information was lost, not by tuning until the score rose.

| Symptom | Diagnosis | Fix | Effect |
|---|---|---|---|
| Score stuck at random | Falling objects cover about 1% of pixels, so the model erased them | Weight reconstruction by difference from the average frame | Object pixels recovered: 0% to 56% in a 6-minute controlled test |
| Agent ran into meteors | The reward head spotted hits by a life icon vanishing, which dreams rarely showed, so dreamed meteors were harmless | Grade the model on its own multi-step dreams | Star/meteor ranking one step ahead: 0.78 to 0.86 AUC against a control |
| Dreamed objects drifted | A flat memory must relearn motion at every screen position | Spatial memory with a convolutional GRU | 6-step position error: 2.8 px to about 2 px, with about a tenth of the updates |
| Long dreams went empty | Independent sampling almost never switches on all the variables a new object needs | Sample in eight stages, each conditioned on the last (as in MaskGIT) | Objects on screen after 40+ steps: 0.1 to 1.9 (real game: 2.0) |

The last fix applies to the demo only. The agent was trained with independent sampling, over dreams short enough for the problem not to bite.

## What the memory contains

Linear probes on the latent state, scored by R² on held-out games and averaged over seeds:

| Quantity | From memory | From a single frame |
|---|---|---|
| Ship position | 0.99 | 1.00 |
| Object position (x, y) | 0.96, 0.97 | 1.00, 1.00 |
| Object fall speed | **0.64** | -0.06 |
| Object sideways velocity | **0.52** | -0.57 |

One frame cannot show velocity, so the network must be integrating motion over time.

## Limitations

- One small game that I designed. This says nothing yet about Atari or 3D environments.
- PPO uses standard settings and was not tuned; DreamForge was developed on this game.
- Development used extra runs beyond the 60,000 frames reported per final run.
- With three seeds the 95% interval on the mean is wide (9.7 ± 3.5, against 10.2 ± 2.1 for long PPO). One seed took 42,000 frames to start improving.
- The memory comparison is also three seeds, and its interval is wider still (3.5 ± 6.3). My first version of it was invalid: it hid the previous state from the simulator as well, so I fixed it, added a test and reran it.
- Staged sampling raises pixel error, since invented objects do not match the real random ones.

## Reproduce

```bash
python -m venv .venv && .venv/Scripts/pip install -r requirements.txt   # Windows paths
.venv/Scripts/python -m pytest            # 15 tests; the browser parity test needs Node
./run_all.sh dream                        # three seeds, about 3 hours on a 6-core laptop, resumable
.venv/Scripts/python -m dreamforge.joint_prior runs/dream-s2
.venv/Scripts/python -m dreamforge.analyze scores    # then openloop, dreams, probes, figures
.venv/Scripts/python -m dreamforge.export runs/dream-s2
```

The demo uses the median-scoring seed, not the best one. Tests cover the game rules, replay boundaries, lambda-returns, what the memory comparison can see, gradient isolation between agent and simulator, exact resume (single-threaded), and JavaScript/PyTorch agreement.

| File | Contents |
|---|---|
| `dreamforge/model.py` | World model and actor-critic |
| `dreamforge/joint_prior.py` | Staged sampling |
| `dreamforge/train.py`, `ppo.py` | Training loop and baseline |
| `dreamforge/analyze.py` | Every number and figure above |
| `web/dreamforge.js` | Browser inference |

Built with AI assistance (Claude Code).
