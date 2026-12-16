# The Curious CartPole: Mastering Balance with Q-Learning

Computational Cognitive Science, Fall 2026 (Prof. Alaa E. Abdel-Hakim)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ibrahimqqq11-collab/CartPole-DQN/blob/main/CartPole_DQN.ipynb)

DQN agent for Gymnasium `CartPole-v1`. The final agent scores **500.0 on all 100 unseen test episodes**.

## Files

| File | Contents |
|---|---|
| `CartPole_DQN.ipynb` | Full notebook, Stages 1-5, executed with all outputs |
| `dqn_cartpole.py` | Module: ReplayBuffer, DQN / DeepDQN / WideDQN, train_batch, train_episode, train_dqn, validate_agent, save_model / load_model |
| `experiments.py` | All 45 Stage 5 training runs (about 26 min on 2 CPU cores) |
| `results/experiments.json` | Raw results of every run (curves, losses, test scores) |
| `results_log.txt` | Console log of the experiment run |
| `cartpole_dqn.pth` | Trained final model |
| `make_demo_video.py` | Builds the MP4 demo video |
| `figures/` | All figures, `cartpole_trained.gif` and `cartpole_demo.mp4` |

## Run

```
pip install "gymnasium[classic-control]" torch numpy pandas matplotlib imageio
jupyter notebook CartPole_DQN.ipynb      # trains the final agent (~2 min), loads Stage 5 results
python experiments.py                    # optional: regenerate results/experiments.json
```

On Colab: click the **Open in Colab** badge above and run all cells. The first cell clones this repository automatically, so every path works.

Demo video: `figures/cartpole_demo.mp4` (random agent vs trained agent, plus a push-recovery test).

## Changes from the handout skeleton

1. `train_episode`: the undefined `step` variable is now an argument and a return value.
2. Bellman target stops bootstrapping only on `terminated`, not on the 500-step time limit.
3. Validation runs on a separate environment with its own seeds; a separate 100-episode test set is used for reporting.
4. The best validated checkpoint is kept (DQN collapses late in training on CartPole).
5. Soft target update (tau = 0.005) replaces the hard copy every 10 episodes (test score 385.6 -> 500.0 over 3 seeds).
6. `save_model` takes its data as arguments (no globals); `convergence_episode` returns None when the threshold is never reached.
7. `render_mode='rgb_array'` and a recorded GIF replace `render_mode='human'`, which fails without a display.
8. Solved thresholds of both 195 (CartPole-v0) and 475 (CartPole-v1) are shown.
