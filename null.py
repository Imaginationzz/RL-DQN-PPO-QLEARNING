import gymnasium as gym
import aisd_examples.envs  # Explicitly import to trigger registration
import numpy as np

env = gym.make("aisd_examples/CreateRedBall-v0")
observation, info = env.reset()

for _ in range(1000):
    action = env.action_space.sample()
    observation, reward, terminated, truncated, info = env.step(action)
    print(f"Observation: {observation}, Reward: {reward}")
    if terminated or truncated:
        observation, info = env.reset()

env.close()
