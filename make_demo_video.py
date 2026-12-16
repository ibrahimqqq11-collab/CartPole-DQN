"""make_demo_video.py - MP4 demo: random agent vs trained DQN agent, plus a push-recovery test.

Usage: python make_demo_video.py   ->  figures/cartpole_demo.mp4
Needs ffmpeg on the PATH and opencv-python.
"""
import subprocess

import cv2
import gymnasium as gym
import numpy as np

from dqn_cartpole import ENV_ID, load_model

W, H, FPS = 600, 400, 50          # CartPole runs at 0.02 s per step -> 50 fps is real time
q_network, _, _ = load_model("cartpole_dqn.pth")


def label(frame, lines, color=(20, 20, 20)):
    f = frame.copy()
    for i, (txt, scale) in enumerate(lines):
        cv2.putText(f, txt, (15, 32 + i * 30), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)
    return f


def card(title, subtitle, seconds=2.0):
    img = np.full((H, W, 3), 255, np.uint8)
    for txt, y, s in [(title, 180, 0.9), (subtitle, 230, 0.6)]:
        (tw, _), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, s, 2)
        cv2.putText(img, txt, ((W - tw) // 2, y), cv2.FONT_HERSHEY_SIMPLEX, s, (20, 20, 20), 2, cv2.LINE_AA)
    return [img] * int(seconds * FPS)


def episode(policy, name, seed, push_at=None, push=0.0, max_steps=500):
    env = gym.make(ENV_ID, render_mode="rgb_array")
    s, _ = env.reset(seed=seed)
    frames, t, done, pushed_until = [], 0, False, -1
    while not done and t < max_steps:
        if push_at is not None and t == push_at:
            env.unwrapped.state = np.array(env.unwrapped.state) + np.array([0, 0, 0, push])
            s = np.array(env.unwrapped.state, dtype=np.float32)
            pushed_until = t + 40
        s, r, term, trunc, _ = env.step(policy(s))
        t += 1
        done = term or trunc
        lines = [(name, 0.75), (f"step {t} / 500", 0.65),
                 (f"pole angle {np.degrees(s[2]):+5.1f} deg", 0.55)]
        if t <= pushed_until:
            lines.append(("PUSH!", 0.8))
        frames.append(label(env.render(), lines))
    env.close()
    end = "balanced the full 500 steps" if t == 500 and not term else f"pole fell after {t} steps"
    frames += [label(frames[-1], [(name, 0.75), (end, 0.75)], (0, 0, 200) if t < 500 else (0, 130, 0))] * FPS
    return frames, t


rng = np.random.default_rng(0)
random_policy = lambda s: int(rng.integers(2))
greedy = lambda s: q_network.act(s, epsilon=0.0)

frames = card("The Curious CartPole", "Deep Q-Network agent - CartPole-v1")
frames += card("1. Random agent", "actions chosen at random", 1.5)
f, n_random = episode(random_policy, "Random agent", seed=500_000)
frames += f
frames += card("2. Trained DQN agent", "greedy policy, unseen test episode", 1.5)
f, n_trained = episode(greedy, "Trained DQN", seed=500_001)
frames += f
frames += card("3. Robustness test", "the pole is pushed at step 150", 1.5)
f, n_push = episode(greedy, "Trained DQN + push", seed=500_002, push_at=150, push=-0.5, max_steps=300)
frames += f
frames += card(f"Random: {n_random} steps   |   DQN: {n_trained} steps",
               "Test score over 100 unseen episodes: 500.0 / 500", 2.5)

proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                         "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
                         "-crf", "23", "-pix_fmt", "yuv420p", "figures/cartpole_demo.mp4"], stdin=subprocess.PIPE)
for fr in frames:
    proc.stdin.write(np.ascontiguousarray(fr, dtype=np.uint8).tobytes())
proc.stdin.close()
proc.wait()
print(f"figures/cartpole_demo.mp4: {len(frames)} frames, {len(frames) / FPS:.1f} s "
      f"(random {n_random} steps, trained {n_trained}, push test {n_push})")
