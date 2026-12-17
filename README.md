# The Curious CartPole: Mastering Balance with Q-Learning

Computational Cognitive Science, Fall 2026

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ibrahimqqq11-collab/CartPole-DQN/blob/main/CartPole_DQN.ipynb)

A Deep Q-Network (DQN) learns to balance a pole on a moving cart (Gymnasium `CartPole-v1`).

| | Result |
|---|---|
| Random agent | 23.7 steps on average |
| Trained DQN, 100 new test episodes | **500.0** (all 100 reach the maximum) |
| Solved? (needs ≥ 475) | **Yes**, 21× better than random |
| Best learning rate (Stage 5.1) | 1e-4: highest training average after 200 episodes |
| Replay buffer 1,000 / 10,000 / 50,000 (Stage 5.1) | All three solve it in 500 episodes; 1,000 reached a 195 average first (episode 291) |
| Architectures (Stage 5.2) | Wide 4-512-2 (3,586 parameters) did as well as Deep 4-256-128-64-2 (42,562) |

![Trained agent](figures/cartpole_trained.gif)

## Files

| File | What it is |
|---|---|
| `CartPole_DQN.ipynb` | The whole project: Stages 1–5 of the handout, in order, with all outputs |
| `dqn_cartpole.py` | The Stage 2 module: ReplayBuffer, DQN, train_episode, train_batch, train_dqn, validate_agent, save/load |
| `cartpole_dqn.pth` | The trained model |
| `results.json` | Every number the notebook measured |
| `figures/` | Plots `fig1`–`fig6` (saved by the notebook), `cartpole_trained.gif` and the demo video `cartpole_demo.mp4` |

## How to run

Click **Open in Colab** above, then *Runtime → Run all* (about 20 minutes).
Locally: `pip install "gymnasium[classic-control]" torch matplotlib imageio`, then open the notebook.

## Changes from the handout code

1. **Bellman target:** the handout stored `terminated or truncated` as `done`, so the target stopped bootstrapping when the 500-step time limit was hit. We store `terminated` only: a time limit is not a real end of the task.
2. `train_episode`: `step` was used but never defined; it is now passed in and returned.
3. Soft target update after every step, θ_target ← τ·θ + (1 − τ)·θ_target with τ = 0.005, instead of copying every 10 episodes, and the best validated model is kept, because DQN was unstable without them.
4. `train_dqn` creates its own training and validation environments (separate, with different seeds) instead of taking `env`, and takes `network_class` and `seed`. `validate_agent` returns the list of episode rewards instead of their mean.
5. `save_model`: no longer uses global variables, and stores the architecture. `load_model` rebuilds DQN, DeepDQN or WideDQN from it.
6. `convergence_episode`: returns `None` when the threshold is never reached (`np.argmax` returned 0), and uses the 20-episode average instead of single episodes.
7. `render_mode='rgb_array'` instead of `'human'` (which needs a screen and fails on Colab).
8. Stage 5.1 also tests the handout's replay buffer sizes (1,000 / 10,000 / 50,000), which its sweep code lists but never runs.
