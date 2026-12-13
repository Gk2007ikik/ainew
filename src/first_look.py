"""Open a BabyAI room in a window and take a few random actions."""

import random
import time

import gymnasium as gym
import minigrid  # registers the BabyAI envs

LEVEL = "BabyAI-GoToLocal-v0"
SEED = 0
NUM_ACTIONS = 10
PAUSE = 0.7

ACTIONS = ["turn left", "turn right", "go forward", "pick up", "drop", "toggle"]

env = gym.make(LEVEL, render_mode="human")
obs, _ = env.reset(seed=SEED)
print("Mission:", obs["mission"])
print("View shape:", obs["image"].shape)
time.sleep(2)

rng = random.Random(SEED)
for step in range(1, NUM_ACTIONS + 1):
    action = rng.randrange(len(ACTIONS))
    obs, reward, terminated, truncated, _ = env.step(action)
    print(f"Step {step:2}: {ACTIONS[action]:10}  reward = {reward}")
    time.sleep(PAUSE)
    if terminated or truncated:
        print("Episode ended early.")
        break

input("Press Enter to close the window. ")
env.close()
