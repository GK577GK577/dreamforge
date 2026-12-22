# DreamForge: project plan

## Goal
Learn a neural simulator of a game from raw pixels, train an agent **only inside that
simulator**, and measure how well the behaviour transfers back to the real game.
Everything is trained from scratch on a laptop CPU.

## Research questions
1. **Transfer** - does a policy trained purely on imagined rollouts work in the real game?
2. **Sample efficiency** - how does it compare with model-free PPO given the same number of real frames?
3. **Fidelity** - how quickly do open-loop predictions drift from reality?
4. **Representation** - does the latent state encode position and *velocity*, which no single frame shows?

## Environment: Starfall
32x32 RGB. Steer a ship, catch stars (+1), avoid meteors (-1 and a life). Chosen to stress a world model:
- random spawns: the model must be stochastic;
- drifting, bouncing objects at two speeds: it must remember velocity;
- lives drawn as pixels: it must persist state for hundreds of steps;
- game over: it must predict termination.

## Model (DreamerV3-style)
| Part | Design |
|---|---|
| Encoder / decoder | 3-layer CNNs, 32x32 <-> 4x4 |
| Dynamics | RSSM: layer-norm GRU + 16x16 categorical latent, straight-through gradients |
| Heads | two-hot symlog reward, Bernoulli continue |
| Actor / critic | MLPs trained on 15-step imagined rollouts, lambda-returns, EMA critic |
| Stability | KL balancing, free bits, 1% unimix, percentile return normalisation |

## Phases
1. Vectorised environment, reference policies, replay.
2. World model and actor-critic.
3. Unit tests: env rules, replay boundaries, lambda-returns, two-hot, gradient isolation.
4. Multi-seed training vs. PPO at an equal real-frame budget.
5. Evaluation on held-out seeds: returns with confidence intervals, open-loop error, linear probes.
6. Dependency-free JavaScript inference, checked numerically against PyTorch, with a playable dream.
7. README with measured results and limitations.

## Rules for honest results
Evaluation seeds are never used in training; all seeds are reported; negative results stay in the README.
