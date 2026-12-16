# The Curious CartPole: Mastering Balance with Q-Learning

Computational Cognitive Science, Fall 2026

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ibrahimqqq11-collab/CartPole-DQN/blob/main/CartPole_DQN.ipynb)

A Deep Q-Network (DQN) learns to balance a pole on a moving cart (Gymnasium `CartPole-v1`).

| | Result |
|---|---|
| Random agent | 23.7 steps on average |
| Trained DQN, 100 new test episodes | **500.0** (all 100 reach the maximum) |
| Solved? (needs ≥ 475) | **Yes**, 21× better than random |

![Trained agent](figures/cartpole_trained.gif)

## Files

| File | What it is |
|---|---|
| `CartPole_DQN.ipynb` | The whole project: Stages 1–5 of the handout, in order, with all outputs |
| `dqn_cartpole.py` | The Stage 2 module: ReplayBuffer, DQN, train_episode, train_batch, train_dqn, validate_agent, save/load |
| `cartpole_dqn.pth` | The trained model |
| `results.json` | Every number the notebook measured |
| `figures/` | Plots, `cartpole_trained.gif` and the demo video `cartpole_demo.mp4` |

## How to run

Click **Open in Colab** above, then *Runtime → Run all* (about 12 minutes).
Locally: `pip install "gymnasium[classic-control]" torch matplotlib imageio`, then open the notebook.

## Changes from the handout code

1. `train_episode`: `step` was used but never defined; it is now passed in and returned.
2. `save_model`: no longer uses global variables.
3. `convergence_episode`: returns `None` when the threshold is never reached (`np.argmax` returned 0).
4. `render_mode='rgb_array'` instead of `'human'` (which needs a screen and fails on Colab).
5. Soft target update (0.5% per step) instead of copying every 10 episodes, and the best validated model is kept, because DQN was unstable without them.
