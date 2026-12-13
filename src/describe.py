"""Turn the agent's 7x7 egocentric view into short English sentences."""

import gymnasium as gym
import minigrid  # registers the BabyAI envs
from minigrid.core.constants import COLOR_TO_IDX, OBJECT_TO_IDX

IDX_TO_OBJECT = {idx: name for name, idx in OBJECT_TO_IDX.items()}
IDX_TO_COLOR = {idx: name for name, idx in COLOR_TO_IDX.items()}
DOOR_STATES = {0: "open", 1: "closed", 2: "locked"}

VIEW_SIZE = 7
# The agent always sits at the bottom-middle cell of its own view.
AGENT_COL, AGENT_ROW = 3, 6

SKIP = {"unseen", "empty", "wall", "floor"}


def steps(n):
    return f"{n} step" if n == 1 else f"{n} steps"


def describe_position(col, row):
    parts = []
    forward = AGENT_ROW - row
    if forward > 0:
        parts.append(f"{steps(forward)} forward")

    side = col - AGENT_COL
    if side:
        parts.append(f"{steps(abs(side))} {'left' if side < 0 else 'right'}")

    return " and ".join(parts)


def describe(obs):
    image = obs["image"]  # indexed [col, row]
    sentences = []

    for col in range(VIEW_SIZE):
        for row in range(VIEW_SIZE):
            if (col, row) == (AGENT_COL, AGENT_ROW):
                continue
            obj, color, state = image[col, row]
            name = IDX_TO_OBJECT[obj]
            if name in SKIP:
                continue

            thing = f"{IDX_TO_COLOR[color]} {name}"
            if name == "door":
                thing += f" ({DOOR_STATES[state]})"
            sentences.append(f"a {thing} {describe_position(col, row)}")

    # A carried object shows up in the agent's own cell.
    obj, color, _ = image[AGENT_COL, AGENT_ROW]
    name = IDX_TO_OBJECT[obj]
    if name in SKIP:
        sentences.append("the robot is carrying nothing")
    else:
        sentences.append(f"the robot is carrying a {IDX_TO_COLOR[color]} {name}")

    return sentences


if __name__ == "__main__":
    assert describe_position(3, 4) == "2 steps forward"
    assert describe_position(2, 4) == "2 steps forward and 1 step left"
    assert describe_position(5, 6) == "2 steps right"

    env = gym.make("BabyAI-GoToLocal-v0")
    obs, _ = env.reset(seed=0)
    print("Mission:", obs["mission"])
    for sentence in describe(obs):
        print(" -", sentence)
    env.close()
