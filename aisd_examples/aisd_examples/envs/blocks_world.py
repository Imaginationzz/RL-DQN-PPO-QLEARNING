import gymnasium as gym
from gymnasium import spaces
from swiplserver import PrologMQI, PrologThread
from screen import Display
import numpy as np
import random
import pygame

class BlocksWorldEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 4}

    def __init__(self, render_mode=None, size=(12, 4)):
        self.render_mode = render_mode

        # Start the Prolog engine and load the blocks world
        self.mqi = PrologMQI()
        self.prolog_thread = self.mqi.create_thread()
        result = self.prolog_thread.query("[blocks_world]")  # Load blocks_world.pl

        # Query all possible states from Prolog and build state-to-integer dictionary
        self.states_dict = {}
        result = self.prolog_thread.query("state(State)")
        for i, entry in enumerate(result):
            self.states_dict[entry["State"]] = i

        # Query all valid actions and build action number to string dictionary
        self.actions_dict = {}
        result = self.prolog_thread.query("action(A)")
        for i, A in enumerate(result):
            # Build a Prolog-style action string like move(a,b,c)
            action_string = A['A']['functor']
            first = True
            for arg in A['A']['args']:
                if first:
                    first = False
                    action_string += '('
                else:
                    action_string += ','
                action_string += str(arg)
            action_string += ')'
            self.actions_dict[i] = action_string

        # Define discrete state and action spaces
        self.observation_space = spaces.Discrete(len(self.states_dict))
        self.action_space = spaces.Discrete(len(self.actions_dict))

        # Initial state (first one in dict) and random goal
        self.current_state = list(self.states_dict.values())[0]
        self.target_state = random.choice(list(self.states_dict.values()))

        # Initialize PyGame display if rendering in human mode
        if self.render_mode == "human":
            self.display = Display()
            self.display.target = list(self.states_dict.keys())[self.target_state]

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # Random target state
        self.target_state = random.choice(list(self.states_dict.values()))
        if hasattr(self, 'display'):
            self.display.target = list(self.states_dict.keys())[self.target_state]

        # Reset state in Prolog
        self.prolog_thread.query("reset")

        # Get initial state from Prolog
        result = self.prolog_thread.query("current_state(State)")
        state_str = result[0]["State"]
        self.current_state = self.states_dict[state_str]

        return self.current_state, {}

    def step(self, action):
        # Convert action number to Prolog move string
        action_str = self.actions_dict[action]

        # Try to apply the action
        result = self.prolog_thread.query(f"step({action_str})")

        if result:
            # Valid move: get updated state
            result = self.prolog_thread.query("current_state(State)")
            state_str = result[0]["State"]
            self.current_state = self.states_dict[state_str]
            reward = -1
        else:
            # Invalid move
            reward = -10

        # Check if we've reached the goal
        terminated = self.current_state == self.target_state
        if terminated:
            reward = 100

        truncated = False
        info = {}

        if self.render_mode == "human":
            self.render()

        return self.current_state, reward, terminated, truncated, info

    def render(self):
        if self.render_mode == "human" and hasattr(self, 'display'):
            state_str = list(self.states_dict.keys())[self.current_state]
            self.display.step(state_str)

    def close(self):
        if hasattr(self, 'mqi'):
            self.mqi.stop()

