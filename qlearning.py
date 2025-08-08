import gymnasium as gym
import aisd_examples.envs  # Explicitly import to trigger registration
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use Agg backend for saving without GUI
import matplotlib.pyplot as plt

# Initialize environment
env = gym.make("aisd_examples/CreateRedBall-v0")
n_actions = env.action_space.n

# Reduced state space: discretize [0-640] to [0-63]
n_states = 64 * 64

# Q-table initialization
Q = np.zeros((n_states, n_actions))

# Hyperparameters
alpha = 0.1
gamma = 0.99
epsilon_start = 1.0
epsilon_end = 0.05
epsilon_decay_episodes = 50
epsilon_decay = (epsilon_start - epsilon_end) / epsilon_decay_episodes
returns = []
episode_rewards = []

# State conversion function with reduced granularity
def get_state_id(obs):
    prev, curr = int(obs[0] // 10), int(obs[1] // 10)  # Discretize to 0-63
    return prev * 64 + curr if 0 <= prev < 64 and 0 <= curr < 64 else 0

# Training loop with episode and step logging
for episode in range(100):  # Reduced to 100 episodes
    print(f"Training - Current Episode: {episode + 1}/100")  # Log current episode
    state_obs, _ = env.reset()
    state = get_state_id(state_obs)
    total_reward = 0
    done = False
    step_count = 0
    epsilon = max(epsilon_end, epsilon_start - episode * epsilon_decay)
    
    while not done and step_count < 2000:  # Cap at 2000 steps
        print(f"Episode {episode + 1}, Step {step_count}, State {state}, Obs {state_obs}")
        if np.random.rand() < epsilon:
            action = env.action_space.sample()
            print(f"Random action: {action}")
        else:
            action = np.argmax(Q[state])
            print(f"Greedy action: {action}")
        next_state_obs, reward, done, truncated, _ = env.step(action)
        next_state = get_state_id(next_state_obs)
        print(f"Reward: {reward}, Done: {done}, Next Obs: {next_state_obs}")
        
        td_target = reward + gamma * np.max(Q[next_state]) if not done else reward
        Q[state, action] += alpha * (td_target - Q[state, action])
        state = next_state
        total_reward += reward
        step_count += 1
    
    returns.append(total_reward)
    episode_rewards.append(total_reward)
    print(f"Episode {episode + 1} completed: Return = {total_reward}, Epsilon = {epsilon:.3f}")

# Smoothed plot
window_size = 5
smoothed_returns = [np.mean(returns[i:i+window_size]) for i in range(0, len(returns) - window_size + 1, window_size)]

plt.figure(figsize=(10, 6))
plt.plot(smoothed_returns, label="Smoothed Return")
plt.title("Q-Learning Performance on CreateRedBall-v0")
plt.xlabel("Episode (binned by 5)")
plt.ylabel("Average Return")
plt.legend()
plt.grid(True)
plt.savefig("qlearning_plot.png")
print("Plot saved to qlearning_plot.png")

env.close()
