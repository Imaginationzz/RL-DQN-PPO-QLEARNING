import gymnasium as gym
import aisd_examples.envs  # Explicitly import to trigger registration
import matplotlib
matplotlib.use('Agg')  # Use Agg backend for saving without GUI
import matplotlib.pyplot as plt
import numpy as np

env = gym.make("aisd_examples/CreateRedBall-v0")
returns = []
search_angle = 320  # Start searching from center, adjust dynamically

for episode in range(1000):  # Reduced to 20 episodes
    observation, _ = env.reset()
    total_reward = 0
    for step in range(50):  # Reduced to 50 steps
        if observation[1] != 320:  # Ball detected (not default center)
            action = observation[1]  # Align with ball position
        else:
            # Search: Incrementally adjust angle, reverse if out of bounds
            action = search_angle
            search_angle = (search_angle + 50) % 641  # Step by 50, wrap around
            if search_angle == 0:
                search_angle = 320  # Reset to center after full cycle
        observation, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward
        if total_reward > -1.0:  # Early termination if reward improves
            break
    returns.append(total_reward)
    print(f"Episode {episode + 1}: Return = {total_reward}")
    search_angle = 320  # Reset search angle per episode

plt.plot(returns)
plt.title("Non-RL Agent Performance")
plt.xlabel("Episode")
plt.ylabel("Return")
plt.savefig("non_rl_plot.png")
print("Plot saved to non_rl_plot.png")

env.close()
