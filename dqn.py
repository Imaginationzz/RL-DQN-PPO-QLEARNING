# -*- coding: utf-8 -*-
"""
Adapted DQN for CreateRedBall-v0 to follow red ball effectively
"""

import torch
import torch.nn as nn
import torch.optim as optim
import gymnasium as gym
import random
import math
import time
import matplotlib.pyplot as plt
import aisd_examples.envs  # Explicitly import to trigger registration
import numpy as np

# GPU setup
use_cuda = torch.cuda.is_available()
device = torch.device("cuda:0" if use_cuda else "cpu")
Tensor = torch.Tensor
LongTensor = torch.LongTensor

env = gym.make("aisd_examples/CreateRedBall-v0")  # Correct namespace
seed_value = 23
torch.manual_seed(seed_value)
random.seed(seed_value)
env.reset(seed=seed_value)

###### PARAMS ######
learning_rate = 0.001
num_episodes = 500
gamma = 0.99
hidden_layer = 128  # Reduced for efficiency
replay_mem_size = 5000  # Smaller buffer
batch_size = 32  # Smaller batch
update_target_frequency = 50  # Faster updates
egreedy = 1.0  # Start with full exploration
egreedy_final = 0.05
egreedy_decay = 500  # Faster decay
report_interval = 5  # Frequent reporting
score_to_solve = 10  # Adjusted based on reduced scale
clip_error = True
####################

# Discretize state space
def get_state_id(obs):
    prev, curr = int(obs[0] // 10), int(obs[1] // 10)  # Discretize to 0-63
    return [prev / 63, curr / 63]  # Normalize to [0, 1] for neural net

number_of_inputs = 2  # Discretized and normalized
number_of_outputs = env.action_space.n  # 641

class ExperienceReplay:
    def __init__(self, capacity):
        self.capacity = capacity
        self.memory = []
        self.position = 0

    def push(self, state, action, new_state, reward, done):
        transition = (state, action, new_state, reward, done)
        if self.position >= len(self.memory):
            self.memory.append(transition)
        else:
            self.memory[self.position] = transition
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size):
        return zip(*random.sample(self.memory, batch_size))

    def __len__(self):
        return len(self.memory)

class NeuralNetwork(nn.Module):
    def __init__(self):
        super(NeuralNetwork, self).__init__()
        self.linear1 = nn.Linear(number_of_inputs, hidden_layer)
        self.linear2 = nn.Linear(hidden_layer, hidden_layer // 2)
        self.linear3 = nn.Linear(hidden_layer // 2, number_of_outputs)
        self.activation = nn.ReLU()

    def forward(self, x):
        x = self.activation(self.linear1(x))
        x = self.activation(self.linear2(x))
        return self.linear3(x)

class QNet_Agent:
    def __init__(self):
        self.nn = NeuralNetwork().to(device)
        self.target_nn = NeuralNetwork().to(device)
        self.loss_func = nn.MSELoss()
        self.optimizer = optim.Adam(self.nn.parameters(), lr=learning_rate)
        self.update_target_counter = 0

    def select_action(self, state, epsilon):
        if random.random() > epsilon:
            with torch.no_grad():
                state = Tensor(np.array([state], dtype=np.float32)).to(device)  # Batch shape
                q_values = self.nn(state)
                action = torch.argmax(q_values).item()
        else:
            action = env.action_space.sample()
        return action

    def optimize(self):
        if len(memory) < batch_size:
            return

        state, action, new_state, reward, done = memory.sample(batch_size)
        state = Tensor(np.array(state, dtype=np.float32)).to(device)
        new_state = Tensor(np.array(new_state, dtype=np.float32)).to(device)
        reward = Tensor(reward).to(device)
        action = LongTensor(action).to(device)
        done = Tensor(done).to(device)

        max_new_q = self.target_nn(new_state).detach().max(1)[0]
        target = reward + (1 - done) * gamma * max_new_q
        predicted = self.nn(state).gather(1, action.unsqueeze(1)).squeeze(1)

        loss = self.loss_func(predicted, target)
        self.optimizer.zero_grad()
        loss.backward()

        if clip_error:
            for param in self.nn.parameters():
                param.grad.data.clamp_(-1, 1)

        self.optimizer.step()

        if self.update_target_counter % update_target_frequency == 0:
            self.target_nn.load_state_dict(self.nn.state_dict())
        self.update_target_counter += 1

memory = ExperienceReplay(replay_mem_size)
qnet_agent = QNet_Agent()

returns_total = []
frames_total = 0
solved = False
start_time = time.time()

for i_episode in range(num_episodes):
    print(f"Training - Current Episode: {i_episode + 1}/{num_episodes}")  # Log progress
    state = get_state_id(env.reset()[0])
    total_reward = 0
    step = 0

    while step < 50:  # Limit to 50 steps
        step += 1
        frames_total += 1

        epsilon = egreedy_final + (egreedy - egreedy_final) * math.exp(-1. * frames_total / egreedy_decay)
        action = qnet_agent.select_action(state, epsilon)
        new_state, reward, terminated, truncated, _ = env.step(action)  # Capture terminated and truncated
        done = terminated or truncated
        new_state = get_state_id(new_state)

        memory.push(state, action, new_state, reward, done)
        qnet_agent.optimize()
        state = new_state
        total_reward += reward

        if done:
            break

    returns_total.append(total_reward)
    mean_return = sum(returns_total[-report_interval:]) / min(len(returns_total), report_interval)
    if mean_return > score_to_solve and not solved:
        print(f"SOLVED! After {i_episode} episodes")
        solved = True

    if i_episode % report_interval == 0:
        print(f"Episode {i_episode}: Avg Return (last {report_interval}): {mean_return:.2f}, Epsilon: {epsilon:.2f}")

print(f"\nAverage return: {sum(returns_total) / num_episodes:.2f}")
if solved:
    print(f"Solved after {i_episode} episodes")

plt.figure(figsize=(10, 5))
plt.plot(returns_total, label="Return")
plt.title("DQN Performance on CreateRedBall-v0")
plt.xlabel("Episode")
plt.ylabel("Return")
plt.legend()
plt.grid(True)
plt.savefig("dqn_returns_plot.png")
print("Plot saved to dqn_returns_plot.png")

env.close()
