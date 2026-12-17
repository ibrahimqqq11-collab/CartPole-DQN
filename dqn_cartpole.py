"""dqn_cartpole.py - DQN for CartPole-v1 (same code as the notebook)."""

import copy, random, json, time
import numpy as np
import gymnasium as gym
import torch, torch.nn as nn, torch.optim as optim
import matplotlib.pyplot as plt
torch.set_num_threads(1)


class ReplayBuffer:
    """Memory of past transitions (s, a, r, s', done). Random sampling breaks
    the correlation between consecutive steps."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.buffer = []
        self.position = 0

    def push(self, state, action, reward, next_state, done):
        """Save a transition (overwrite the oldest one when full)."""
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        self.buffer[self.position] = (state, action, reward, next_state, done)
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size):
        """Return a random batch of transitions as NumPy arrays."""
        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        states, actions, rewards, next_states, dones = zip(*[self.buffer[i] for i in indices])
        return (np.array(states, dtype=np.float32), np.array(actions, dtype=np.int64),
                np.array(rewards, dtype=np.float32), np.array(next_states, dtype=np.float32),
                np.array(dones, dtype=np.float32))

    def __len__(self):
        return len(self.buffer)


class DQN(nn.Module):
    """Q-network: state (4 numbers) -> one Q-value per action (2)."""

    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x):
        return self.network(x)

    def act(self, state, epsilon=0.0):
        """Epsilon-greedy: random action with probability epsilon, else the best one."""
        if np.random.random() < epsilon:
            return np.random.randint(self.network[-1].out_features)      # explore
        with torch.no_grad():
            q_values = self.forward(torch.as_tensor(state, dtype=torch.float32).unsqueeze(0))
            return q_values.argmax().item()                             # exploit


class DeepDQN(DQN):
    """Deeper network: 4 -> 256 -> 128 -> 64 -> 2."""
    def __init__(self, state_dim, action_dim, hidden_dim=None):
        super().__init__(state_dim, action_dim)
        self.network = nn.Sequential(
            nn.Linear(state_dim, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, action_dim))


class WideDQN(DQN):
    """Wider, shallower network: 4 -> 512 -> 2."""
    def __init__(self, state_dim, action_dim, hidden_dim=None):
        super().__init__(state_dim, action_dim)
        self.network = nn.Sequential(
            nn.Linear(state_dim, 512), nn.ReLU(),
            nn.Linear(512, action_dim))


def train_batch(q_network, target_network, optimizer, replay_buffer, batch_size, gamma):
    """One learning step with the Bellman equation (handout Task 3.1):
       target = r + gamma * max_a' Q_target(s', a') * (1 - done)"""
    states, actions, rewards, next_states, dones = replay_buffer.sample(batch_size)
    states, next_states = torch.from_numpy(states), torch.from_numpy(next_states)
    actions = torch.from_numpy(actions).unsqueeze(1)
    rewards = torch.from_numpy(rewards).unsqueeze(1)
    dones = torch.from_numpy(dones).unsqueeze(1)

    current_q = q_network(states).gather(1, actions)              # Q(s, a) of the actions taken
    with torch.no_grad():
        next_q = target_network(next_states).max(1, keepdim=True)[0]
        target_q = rewards + gamma * next_q * (1 - dones)

    loss = nn.MSELoss()(current_q, target_q)
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(q_network.parameters(), 1.0)
    optimizer.step()
    return loss.item()


def train_episode(env, q_network, target_network, optimizer, replay_buffer,
                  step, batch_size=64, gamma=0.99):
    """One training episode (handout Task 2.3).
    FIX: the handout used `step` without defining it; it is now passed in and returned."""
    state, _ = env.reset()
    episode_reward, done = 0, False
    while not done:
        epsilon = max(0.01, 1.0 - step / 1000)          # linear decay over steps
        action = q_network.act(state, epsilon)
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        replay_buffer.push(state, action, reward, next_state, terminated)
        if len(replay_buffer) >= batch_size:
            train_batch(q_network, target_network, optimizer, replay_buffer, batch_size, gamma)
        state = next_state
        episode_reward += reward
        step += 1
    return episode_reward, step


def validate_agent(env, q_network, episodes=10, seed=None):
    """Average reward of the greedy policy (no exploration). Returns the list of rewards."""
    rewards = []
    for ep in range(episodes):
        state, _ = env.reset(seed=None if seed is None else seed + ep)
        total, done = 0, False
        while not done:
            state, r, terminated, truncated, _ = env.step(q_network.act(state, epsilon=0.0))
            total += r
            done = terminated or truncated
        rewards.append(total)
    return rewards


def train_dqn(episodes=500, hidden_dim=128, lr=1e-3, buffer_capacity=10000, batch_size=64,
              gamma=0.99, network_class=None, val_every=50, seed=0, verbose=True):
    """Complete DQN training (handout Task 3.2).
    Returns q_network, training_rewards, validation_rewards [(episode, reward)], losses."""
    network_class = network_class or DQN
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    env, val_env = gym.make('CartPole-v1'), gym.make('CartPole-v1')   # separate validation env
    env.reset(seed=seed); env.action_space.seed(seed)

    q_network = network_class(4, 2, hidden_dim)
    target_network = network_class(4, 2, hidden_dim)
    target_network.load_state_dict(q_network.state_dict())
    optimizer = optim.Adam(q_network.parameters(), lr=lr)
    replay_buffer = ReplayBuffer(buffer_capacity)

    training_rewards, validation_rewards, losses = [], [], []
    best_val, best_weights = -1, None

    for episode in range(episodes):
        epsilon = 0.01 + 0.99 * np.exp(-episode / 200)                # exponential decay
        state, _ = env.reset()
        episode_reward, episode_losses, done = 0, [], False

        while not done:
            action = q_network.act(state, epsilon)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            replay_buffer.push(state, action, reward, next_state, terminated)
            state = next_state
            episode_reward += reward

            if len(replay_buffer) >= batch_size:
                episode_losses.append(train_batch(q_network, target_network, optimizer,
                                                  replay_buffer, batch_size, gamma))
                # soft target update: move the target network 0.5% towards the online network
                with torch.no_grad():
                    for t, p in zip(target_network.parameters(), q_network.parameters()):
                        t.mul_(0.995).add_(0.005 * p)

        training_rewards.append(episode_reward)
        losses.append(float(np.mean(episode_losses)) if episode_losses else float('nan'))

        if episode % val_every == 0 or episode == episodes - 1:
            val = float(np.mean(validate_agent(val_env, q_network, 5, seed=10_000 + episode)))
            validation_rewards.append((episode, val))
            if val >= best_val:                                        # keep the best model
                best_val, best_weights = val, copy.deepcopy(q_network.state_dict())
            if verbose:
                print(f"Episode {episode:3d}: Train Reward = {episode_reward:5.0f}, "
                      f"Val Reward = {val:5.1f}, Epsilon = {epsilon:.3f}")

    q_network.load_state_dict(best_weights)
    return q_network, training_rewards, validation_rewards, losses


def convergence_episode(rewards, threshold=195, window=20):
    """First episode where the 20-episode average reaches the threshold (None if never).
    FIX: np.argmax returned 0 when the threshold was never reached."""
    ma = np.convolve(rewards, np.ones(window) / window, mode='valid')
    hits = np.where(ma >= threshold)[0]
    return int(hits[0] + window - 1) if len(hits) else None


def save_model(q_network, training_rewards, validation_rewards, path='cartpole_dqn.pth'):
    """Save weights, training history and the architecture (FIX: no global variables).
    The architecture name and hidden size are stored so load_model can rebuild any network."""
    hidden_dim = q_network.network[0].out_features if type(q_network) is DQN else None
    torch.save({'model_state_dict': q_network.state_dict(),
                'architecture': type(q_network).__name__,
                'hidden_dim': hidden_dim,
                'training_rewards': training_rewards,
                'validation_rewards': validation_rewards}, path)
    print(f"Model saved to {path}")


def load_model(path='cartpole_dqn.pth', state_dim=4, action_dim=2):
    """Rebuild the saved network (DQN, DeepDQN or WideDQN) and load its weights.
    Older checkpoints without an 'architecture' entry are loaded as DQN with 128 hidden units."""
    checkpoint = torch.load(path, weights_only=False)
    architectures = {cls.__name__: cls for cls in [DQN, *DQN.__subclasses__()]}   # DQN, DeepDQN, WideDQN
    network_class = architectures[checkpoint.get('architecture', 'DQN')]
    q_network = network_class(state_dim, action_dim, checkpoint.get('hidden_dim') or 128)
    q_network.load_state_dict(checkpoint['model_state_dict'])
    q_network.eval()
    return q_network, checkpoint['training_rewards'], checkpoint['validation_rewards']
