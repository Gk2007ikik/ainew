"""A first look at the robot's world: open one room and take 10 random actions.

Run it with:  python src/first_look.py
"""

import random
import time

import gymnasium as gym
import minigrid  # not used by name, but importing it adds the BabyAI levels to Gymnasium

LEVEL = "BabyAI-GoToLocal-v0"
SEED = 0          # the same seed always builds the same room
NUM_ACTIONS = 10
PAUSE = 0.7       # seconds between actions, so we can follow along

# The simulator takes numbers, not words. These are the six actions our model will use.
# (MiniGrid also has action 6, "done", but these tasks don't need it.)
ACTIONS = {
    0: "turn left",
    1: "turn right",
    2: "go forward",
    3: "pick up",
    4: "drop",
    5: "toggle",  # opens or closes a door or box
}

# 1. Create the world. render_mode="human" means "show it in a window".
env = gym.make(LEVEL, render_mode="human")

# 2. Start a new episode (one attempt at one task).
#    obs is what the robot observes: a small image, its direction, and its mission.
obs, info = env.reset(seed=SEED)
print("Mission:", obs["mission"])
print("View shape:", obs["image"].shape)
time.sleep(2)  # time to look at the room before the robot moves

# 3. Take random actions. Seeding the random generator makes every run identical.
rng = random.Random(SEED)
for step in range(1, NUM_ACTIONS + 1):
    action = rng.choice(list(ACTIONS))

    # step() does the action and reports back:
    #   obs        - what the robot sees now
    #   reward     - above 0 only when the task is completed
    #   terminated - True if the task ended (for example, it was completed)
    #   truncated  - True if the robot ran out of time
    obs, reward, terminated, truncated, info = env.step(action)
    print(f"Step {step:2}: {ACTIONS[action]:10}  reward = {reward}")
    time.sleep(PAUSE)

    if terminated or truncated:
        print("The episode ended early.")
        break

# 4. Keep the window open until we are done looking, then close it.
input("Press Enter here to close the window. ")
env.close()
