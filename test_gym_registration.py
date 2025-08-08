import gymnasium as gym
print("Available environments:", gym.envs.registry.keys())
env = gym.make("aisd_examples/CreateRedBall-v0")
print("Environment created successfully")
