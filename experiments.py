"""
experiments.py - Stage 5 experiments (hyperparameter sweep, architecture
comparison, exploration schedule, target-update ablation).

Every configuration is trained with several random seeds, and each trained
agent is scored on 100 *test* episodes whose seeds are never used during
training or validation.  Results are written to results/experiments.json,
which the notebook loads (or regenerates with RUN_EXPERIMENTS = True).

Usage:  python experiments.py            (about 25 minutes on 2 CPU cores)
"""

import json
import os
import time
from multiprocessing import Pool

import numpy as np

TEST_SEED = 500_000          # test episodes use seeds 500000..500099
TEST_EPISODES = 100

# Improved default configuration used for the final agent and the sweeps
BASE = dict(episodes=500, hidden_dim=128, lr=1e-3, buffer_capacity=10000,
            batch_size=64, gamma=0.99, epsilon_decay=200, val_every=25,
            target_update="soft", tau=0.005, loss_fn="mse")


def run_config(job):
    """Train one (config, seed) pair and return its metrics (worker process)."""
    import torch
    torch.set_num_threads(1)
    import gymnasium as gym
    from dqn_cartpole import (ARCHITECTURES, ENV_ID, SOLVED_V0, SOLVED_V1,
                              convergence_episode, train_dqn, validate_agent)

    group, label, cfg, seed = job
    cfg = dict(cfg)
    arch = cfg.pop("arch", "Shallow")
    t0 = time.time()
    q, train_r, val_r, losses = train_dqn(network_class=ARCHITECTURES[arch],
                                          seed=seed, verbose=False, **cfg)
    test = validate_agent(gym.make(ENV_ID), q, TEST_EPISODES,
                          seed=TEST_SEED, return_all=True)
    return dict(group=group, label=label, arch=arch, seed=seed, config=cfg,
                train_rewards=train_r, val_rewards=val_r,
                losses=[None if np.isnan(x) else x for x in losses],
                best_val=q.history["best_val"], best_episode=q.history["best_episode"],
                test_mean=float(np.mean(test)), test_std=float(np.std(test)),
                test_solved_v1=bool(np.mean(test) >= SOLVED_V1),
                conv_195=convergence_episode(train_r, SOLVED_V0),
                conv_475=convergence_episode(train_r, SOLVED_V1),
                final_train=float(np.mean(train_r[-20:])),
                env_steps=int(sum(train_r)), seconds=time.time() - t0)


def build_jobs():
    jobs = []
    seeds3, seeds2 = [0, 1, 2], [0, 1]

    # A. Target-network ablation: handout settings vs. improved settings
    handout = dict(BASE, target_update="hard")
    for s in seeds3:
        jobs.append(("target_update", "Hard copy every 10 ep (handout)", handout, s))
        jobs.append(("target_update", "Soft update tau=0.005", BASE, s))

    # B. Hyperparameter sweep: learning rate x hidden size (300 episodes)
    for lr in [1e-2, 1e-3, 1e-4]:
        for h in [64, 128, 256]:
            cfg = dict(BASE, episodes=300, lr=lr, hidden_dim=h)
            for s in seeds2:
                jobs.append(("lr_hidden", f"lr={lr:g}, hidden={h}", cfg, s))

    # C. Replay-buffer capacity (300 episodes)
    for b in [1000, 10000, 50000]:
        cfg = dict(BASE, episodes=300, buffer_capacity=b)
        for s in seeds2:
            jobs.append(("buffer", f"buffer={b}", cfg, s))

    # D. Architecture comparison (500 episodes, 3 seeds)
    for arch in ["Shallow", "Deep", "Wide"]:
        for s in seeds3:
            jobs.append(("architecture", arch, dict(BASE, arch=arch), s))

    # E. Exploration schedule: epsilon decay constant (400 episodes)
    for d in [50, 200, 500]:
        cfg = dict(BASE, episodes=400, epsilon_decay=d)
        for s in seeds2:
            jobs.append(("epsilon", f"decay={d}", cfg, s))
    return jobs


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    jobs = build_jobs()
    # longest jobs first so the two workers finish together
    jobs.sort(key=lambda j: -j[2]["episodes"])
    print(f"{len(jobs)} training runs")
    t0, results = time.time(), []
    with Pool(2) as pool:
        for i, r in enumerate(pool.imap_unordered(run_config, jobs), 1):
            results.append(r)
            print(f"[{i:2d}/{len(jobs)}] {r['group']:13s} {r['label']:34s} seed={r['seed']} "
                  f"test={r['test_mean']:6.1f}  best_val={r['best_val']:6.1f}  "
                  f"({r['seconds']:.0f}s, total {time.time() - t0:.0f}s)", flush=True)
            with open("results/experiments.json", "w") as f:
                json.dump(results, f)
    print("done in %.0f s" % (time.time() - t0))
