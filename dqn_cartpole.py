"""
dqn_cartpole.py - Deep Q-Network agent for Gymnasium CartPole-v1.

Computational Cognitive Science - Fall 2026 Project
"The Curious CartPole - Mastering Balance with Q-Learning"

Contents
--------
ReplayBuffer    : experience replay memory (Stage 2.1)
DQN             : Q-network, 2 hidden layers + epsilon-greedy act() (Stage 2.2)
DeepDQN, WideDQN: alternative architectures (Stage 5.2)
train_episode   : one training episode, fixed version of the Stage 2.3 skeleton
train_batch     : Bellman / TD update on one mini-batch (Stage 3.1)
train_dqn       : full training loop with target network, epsilon decay and
                  periodic validation on a separate environment (Stage 3.2)
validate_agent  : greedy evaluation, no exploration (Stage 3.3)
save_model / load_model : checkpointing (Stage 4.3)

Fixes relative to the skeleton given in the project handout
-----------------------------------------------------------
1. train_episode used an undefined variable `step`; it now takes and returns
   a global step counter.
2. The Bellman target only stops bootstrapping on *termination* (pole fell /
   cart left the track).  Truncation at 500 steps is a time limit, not a
   failure, so the value of the next state is still bootstrapped.
3. Validation runs on a *separate* environment instance with its own seeds,
   so training and validation episodes never share an initial state stream.
4. The best validated weights are kept (early-stopping style checkpoint),
   because DQN on CartPole is known to oscillate late in training.
5. save_model no longer depends on global variables.
6. Convergence is measured on a moving average and returns None when the
   threshold is never reached (np.argmax returned 0 in that case).
"""

import copy
import random

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

ENV_ID = "CartPole-v1"
SOLVED_V0 = 195.0   # classic threshold (CartPole-v0, 200-step episodes)
SOLVED_V1 = 475.0   # official threshold for CartPole-v1 (500-step episodes)


def set_seed(seed):
    """Make a run reproducible (Python, NumPy and PyTorch RNGs)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# --------------------------------------------------------------------------
# Stage 2.1 - Experience Replay Buffer
# --------------------------------------------------------------------------
class ReplayBuffer:
    """Fixed-size circular memory of transitions (s, a, r, s', done).

    Sampling random mini-batches breaks the strong correlation between
    consecutive steps, which makes neural-network training far more stable.
    """

    def __init__(self, capacity):
        self.capacity = capacity
        self.buffer = []
        self.position = 0

    def push(self, state, action, reward, next_state, done):
        """Save a transition, overwriting the oldest one when full."""
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        self.buffer[self.position] = (state, action, reward, next_state, done)
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size):
        """Sample a random batch (without replacement) for training."""
        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        batch = [self.buffer[idx] for idx in indices]
        states, actions, rewards, next_states, dones = zip(*batch)
        return (np.array(states, dtype=np.float32),
                np.array(actions, dtype=np.int64),
                np.array(rewards, dtype=np.float32),
                np.array(next_states, dtype=np.float32),
                np.array(dones, dtype=np.float32))

    def __len__(self):
        return len(self.buffer)


# --------------------------------------------------------------------------
# Stage 2.2 - Q-Network architectures
# --------------------------------------------------------------------------
class DQN(nn.Module):
    """Shallow MLP: state(4) -> 128 -> 128 -> Q-value per action(2)."""

    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x):
        return self.network(x)

    def act(self, state, epsilon=0.0):
        """Epsilon-greedy action selection."""
        if np.random.random() < epsilon:
            # Explore: random action
            return np.random.randint(self.network[-1].out_features)
        # Exploit: action with the highest predicted Q-value
        with torch.no_grad():
            state_tensor = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
            return self.forward(state_tensor).argmax().item()


class DeepDQN(DQN):
    """Deeper, tapering MLP: 4 -> 256 -> 128 -> 64 -> 2."""

    def __init__(self, state_dim, action_dim, hidden_dim=None):
        super().__init__(state_dim, action_dim)
        self.network = nn.Sequential(
            nn.Linear(state_dim, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, action_dim),
        )


class WideDQN(DQN):
    """Single wide hidden layer: 4 -> 512 -> 2."""

    def __init__(self, state_dim, action_dim, hidden_dim=None):
        super().__init__(state_dim, action_dim)
        self.network = nn.Sequential(
            nn.Linear(state_dim, 512), nn.ReLU(),
            nn.Linear(512, action_dim),
        )


ARCHITECTURES = {"Shallow": DQN, "Deep": DeepDQN, "Wide": WideDQN}


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


# --------------------------------------------------------------------------
# Stage 3.1 - Bellman update
# --------------------------------------------------------------------------
def train_batch(q_network, target_network, optimizer, replay_buffer,
                batch_size, gamma, loss_fn="mse"):
    """One gradient step on the TD error of a random mini-batch.

    target  y = r + gamma * max_a' Q_target(s', a') * (1 - terminated)
    loss      = MSE( Q(s, a), y )
    The TD error (y - Q(s,a)) is the quantity linked to dopamine firing.
    """
    states, actions, rewards, next_states, dones = replay_buffer.sample(batch_size)

    states = torch.from_numpy(states)
    actions = torch.from_numpy(actions).unsqueeze(1)
    rewards = torch.from_numpy(rewards).unsqueeze(1)
    next_states = torch.from_numpy(next_states)
    dones = torch.from_numpy(dones).unsqueeze(1)

    # Q-values of the actions that were actually taken
    current_q = q_network(states).gather(1, actions)

    # Targets from the (frozen) target network
    with torch.no_grad():
        next_q = target_network(next_states).max(1, keepdim=True)[0]
        target_q = rewards + gamma * next_q * (1 - dones)

    if loss_fn == "huber":   # robust to large TD errors (used in the DQN Nature paper)
        loss = nn.SmoothL1Loss()(current_q, target_q)
    else:
        loss = nn.MSELoss()(current_q, target_q)

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(q_network.parameters(), 1.0)  # stability
    optimizer.step()
    return loss.item()


# --------------------------------------------------------------------------
# Stage 2.3 - Training-episode skeleton (fixed)
# --------------------------------------------------------------------------
def train_episode(env, q_network, target_network, optimizer, replay_buffer,
                  step=0, batch_size=64, gamma=0.99, decay_steps=1000):
    """Run one training episode with linear epsilon decay over global steps.

    Returns (episode_reward, updated_global_step).
    """
    state, _ = env.reset()
    episode_reward = 0.0
    terminated = truncated = False

    while not (terminated or truncated):
        epsilon = max(0.01, 1.0 - step / decay_steps)
        action = q_network.act(state, epsilon)
        next_state, reward, terminated, truncated, _ = env.step(action)
        replay_buffer.push(state, action, reward, next_state, terminated)

        if len(replay_buffer) >= batch_size:
            train_batch(q_network, target_network, optimizer,
                        replay_buffer, batch_size, gamma)

        state = next_state
        episode_reward += reward
        step += 1

    return episode_reward, step


# --------------------------------------------------------------------------
# Stage 3.3 - Validation (greedy policy, no exploration)
# --------------------------------------------------------------------------
def validate_agent(env, q_network, episodes=10, seed=None, return_all=False):
    """Average return of the greedy policy over `episodes` episodes."""
    total_rewards = []
    for ep in range(episodes):
        state, _ = env.reset(seed=None if seed is None else seed + ep)
        episode_reward = 0.0
        terminated = truncated = False
        while not (terminated or truncated):
            action = q_network.act(state, epsilon=0.0)  # no exploration
            state, reward, terminated, truncated, _ = env.step(action)
            episode_reward += reward
        total_rewards.append(episode_reward)
    return total_rewards if return_all else float(np.mean(total_rewards))


# --------------------------------------------------------------------------
# Stage 3.2 - Complete training function
# --------------------------------------------------------------------------
def train_dqn(env=None, episodes=500, hidden_dim=128, lr=1e-3,
              buffer_capacity=10000, batch_size=64, gamma=0.99,
              target_update_freq=10, epsilon_start=1.0, epsilon_end=0.01,
              epsilon_decay=200, val_every=50, val_episodes=5,
              network_class=DQN, seed=0, keep_best=True, verbose=True,
              target_update="hard", tau=0.005, loss_fn="mse"):
    """Train a DQN agent.

    target_update="hard": copy weights every `target_update_freq` episodes
                          (handout default).
    target_update="soft": Polyak averaging every step,
                          theta_target <- tau*theta + (1-tau)*theta_target.
    loss_fn: "mse" (handout default) or "huber".

    Returns q_network, training_rewards, validation_rewards, losses
    (validation_rewards is a list of (episode, mean_val_reward)).
    q_network.history holds extra metrics (epsilon per episode, best episode).
    """
    set_seed(seed)
    if env is None:
        env = gym.make(ENV_ID)
    val_env = gym.make(ENV_ID)          # separate validation environment
    env.reset(seed=seed)
    env.action_space.seed(seed)
    val_seed_base = 10_000 + seed * 1000  # validation seeds never used in training

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    q_network = network_class(state_dim, action_dim, hidden_dim)
    target_network = network_class(state_dim, action_dim, hidden_dim)
    target_network.load_state_dict(q_network.state_dict())

    optimizer = optim.Adam(q_network.parameters(), lr=lr)
    replay_buffer = ReplayBuffer(buffer_capacity)

    training_rewards, validation_rewards, losses, epsilons = [], [], [], []
    best_val, best_state, best_episode = -np.inf, None, None

    for episode in range(episodes):
        epsilon = epsilon_end + (epsilon_start - epsilon_end) * np.exp(-episode / epsilon_decay)
        epsilons.append(epsilon)

        state, _ = env.reset()
        episode_reward = 0.0
        terminated = truncated = False
        episode_losses = []

        while not (terminated or truncated):
            action = q_network.act(state, epsilon)
            next_state, reward, terminated, truncated, _ = env.step(action)
            # bootstrap through truncation, stop only on real termination
            replay_buffer.push(state, action, reward, next_state, terminated)
            state = next_state
            episode_reward += reward

            if len(replay_buffer) >= batch_size:
                episode_losses.append(train_batch(q_network, target_network, optimizer,
                                                  replay_buffer, batch_size, gamma, loss_fn))
                if target_update == "soft":
                    soft_update(target_network, q_network, tau)

        if target_update == "hard" and episode % target_update_freq == 0:
            target_network.load_state_dict(q_network.state_dict())

        training_rewards.append(episode_reward)
        losses.append(float(np.mean(episode_losses)) if episode_losses else np.nan)

        if episode % val_every == 0 or episode == episodes - 1:
            val_reward = validate_agent(val_env, q_network, episodes=val_episodes,
                                        seed=val_seed_base + episode)
            validation_rewards.append((episode, val_reward))
            if keep_best and val_reward >= best_val:
                best_val, best_episode = val_reward, episode
                best_state = copy.deepcopy(q_network.state_dict())
            if verbose:
                print(f"Episode {episode:4d}: Train Reward = {episode_reward:6.1f}, "
                      f"Val Reward = {val_reward:6.1f}, Epsilon = {epsilon:.3f}")

    if keep_best and best_state is not None:
        q_network.load_state_dict(best_state)
    q_network.history = {"epsilons": epsilons, "best_val": best_val,
                         "best_episode": best_episode}
    val_env.close()
    return q_network, training_rewards, validation_rewards, losses


def soft_update(target_network, q_network, tau):
    """Polyak averaging of the target network towards the online network."""
    with torch.no_grad():
        for t, p in zip(target_network.parameters(), q_network.parameters()):
            t.mul_(1 - tau).add_(tau * p)


def convergence_episode(rewards, threshold=SOLVED_V0, window=20):
    """First episode at which the moving average reaches `threshold`, else None."""
    if len(rewards) < window:
        return None
    ma = np.convolve(rewards, np.ones(window) / window, mode="valid")
    hits = np.where(ma >= threshold)[0]
    return int(hits[0] + window - 1) if len(hits) else None


# --------------------------------------------------------------------------
# Stage 4.3 - Save / load
# --------------------------------------------------------------------------
def save_model(q_network, training_rewards, validation_rewards,
               path="cartpole_dqn.pth", hidden_dim=128):
    torch.save({"model_state_dict": q_network.state_dict(),
                "hidden_dim": hidden_dim,
                "training_rewards": training_rewards,
                "validation_rewards": validation_rewards}, path)
    print(f"Model saved to {path}")


def load_model(path="cartpole_dqn.pth", state_dim=4, action_dim=2):
    checkpoint = torch.load(path, weights_only=False)
    q_network = DQN(state_dim, action_dim, checkpoint.get("hidden_dim", 128))
    q_network.load_state_dict(checkpoint["model_state_dict"])
    q_network.eval()
    return q_network, checkpoint["training_rewards"], checkpoint["validation_rewards"]
