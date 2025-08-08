# -*- coding: utf-8 -*-
"""
PPO for CreateRedBall-v0 to follow red ball effectively
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributions as distributions
import gymnasium as gym
import random
import numpy as np
import time
import matplotlib.pyplot as plt
import aisd_examples.envs  # Explicitly import to trigger registration

# GPU setup
use_cuda = torch.cuda.is_available()
device = torch.device("cuda:0" if use_cuda else "cpu")
Tensor = torch.Tensor
LongTensor = torch.LongTensor  # Added LongTensor

env = gym.make("aisd_examples/CreateRedBall-v0")  # Correct namespace
seed_value = 23
torch.manual_seed(seed_value)
random.seed(seed_value)
env.reset(seed=seed_value)

###### PARAMS ######
learning_rate = 0.0003
num_episodes = 100  # Match non-RL and DQN
gamma = 0.99
clip_epsilon = 0.2
hidden_layer = 128  # Match DQN efficiency
batch_size = 32  # Match DQN
ppo_epochs = 10
update_frequency = 10  # Update policy every 10 steps
report_interval = 5  # Match DQN
score_to_solve = 10  # Match DQN
####################

# Discretize state space
def get_state_id(obs):
    prev, curr = int(obs[0] // 10), int(obs[1] // 10)  # Discretize to 0-63
    return [prev / 63, curr / 63]  # Normalize to [0, 1]

number_of_inputs = 2  # Discretized and normalized
number_of_outputs = env.action_space.n  # 641

class ActorCritic(nn.Module):
    def __init__(self):
        super(ActorCritic, self).__init__()
        self.shared = nn.Sequential(
            nn.Linear(number_of_inputs, hidden_layer),
            nn.ReLU(),
            nn.Linear(hidden_layer, hidden_layer // 2),
            nn.ReLU()
        )
        self.actor = nn.Linear(hidden_layer // 2, number_of_outputs)  # Logits for categorical
        self.critic = nn.Linear(hidden_layer // 2, 1)  # Value estimate

    def forward(self, x):
        shared = self.shared(x)
        action_logits = self.actor(shared)
        value = self.critic(shared)
        return action_logits, value

class PPOAgent:
    def __init__(self):
        self.policy = ActorCritic().to(device)
        self.old_policy = ActorCritic().to(device)
        self.old_policy.load_state_dict(self.policy.state_dict())
        self.optimizer = optim.Adam(self.policy.parameters(), lr=learning_rate)
        self.memory = []

    def select_action(self, state):
        state = Tensor(np.array([state], dtype=np.float32)).to(device)
        with torch.no_grad():
            action_logits, _ = self.old_policy(state)
            action_probs = torch.softmax(action_logits, dim=-1)
            dist = distributions.Categorical(action_probs)
            action = dist.sample()
            log_prob = dist.log_prob(action)
        return action.item(), log_prob.item()

    def store_transition(self, state, action, log_prob, reward, next_state, done):
        self.memory.append((state, action, log_prob, reward, next_state, done))

    def update_policy(self):
        states, actions, old_log_probs, rewards, next_states, dones = zip(*self.memory)
        states = Tensor(np.array(states, dtype=np.float32)).to(device)
        actions = LongTensor(actions).to(device)  # Now defined
        old_log_probs = Tensor(old_log_probs).to(device)
        rewards = Tensor(rewards).to(device)
        dones = Tensor(dones).to(device)

        # Compute returns
        returns = []
        R = 0
        for r, d in zip(reversed(rewards), reversed(dones)):
            R = r + gamma * R * (1 - d)
            returns.insert(0, R)
        returns = Tensor(returns).to(device)

        # Normalize returns
        returns = (returns - returns.mean()) / (returns.std() + 1e-8)

        for _ in range(ppo_epochs):
            action_logits, values = self.policy(states)
            dist = distributions.Categorical(torch.softmax(action_logits, dim=-1))
            new_log_probs = dist.log_prob(actions)
            entropy = dist.entropy().mean()

            ratio = torch.exp(new_log_probs - old_log_probs)
            advantage = returns - values.squeeze(-1)
            surr1 = ratio * advantage
            surr2 = torch.clamp(ratio, 1 - clip_epsilon, 1 + clip_epsilon) * advantage
            policy_loss = -torch.min(surr1, surr2).mean() - 0.01 * entropy  # Add entropy bonus

            value_loss = nn.MSELoss()(values.squeeze(-1), returns)
            total_loss = policy_loss + 0.5 * value_loss

            self.optimizer.zero_grad()
            total_loss.backward()
            self.optimizer.step()

        self.old_policy.load_state_dict(self.policy.state_dict())
        self.memory = []

agent = PPOAgent()

returns_total = []
solved = False
start_time = time.time()

for i_episode in range(num_episodes):
    print(f"Training - Current Episode: {i_episode + 1}/{num_episodes}")  # Log progress
    state = get_state_id(env.reset()[0])
    total_reward = 0
    step = 0

    while step < 50:  # Limit to 50 steps
        step += 1
        action, log_prob = agent.select_action(state)
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        next_state = get_state_id(next_state)

        agent.store_transition(state, action, log_prob, reward, next_state, done)
        state = next_state
        total_reward += reward

        if step % update_frequency == 0 or done:
            agent.update_policy()

        if done:
            break

    returns_total.append(total_reward)
    mean_return = sum(returns_total[-report_interval:]) / min(len(returns_total), report_interval)
    if mean_return > score_to_solve and not solved:
        print(f"SOLVED! After {i_episode} episodes")
        solved = True

    if i_episode % report_interval == 0:
        print(f"Episode {i_episode}: Avg Return (last {report_interval}): {mean_return:.2f}")

print(f"\nAverage return: {sum(returns_total) / num_episodes:.2f}")
if solved:
    print(f"Solved after {i_episode} episodes")

plt.figure(figsize=(10, 5))
plt.plot(returns_total, label="Return")
plt.title("PPO Performance on CreateRedBall-v0")
plt.xlabel("Episode")
plt.ylabel("Return")
plt.legend()
plt.grid(True)
plt.savefig("ppo_returns_plot.png")
print("Plot saved to ppo_returns_plot.png")

env.close()
