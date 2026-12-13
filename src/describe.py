"""Turn the robot's view (a grid of number codes) into words.

Run it with:  python src/describe.py

There are 4 TODOs. Do them in order, and run the file after each one.
"""

import gymnasium as gym
import minigrid  # not used by name, but importing it adds the BabyAI levels to Gymnasium
from minigrid.core.constants import COLOR_TO_IDX, OBJECT_TO_IDX

# MiniGrid's dictionaries go from word to number, for example {"ball": 6}.
# We have numbers and want words, so we flip them around: {6: "ball"}.
IDX_TO_OBJECT = {number: word for word, number in OBJECT_TO_IDX.items()}

# TODO 1: make the same kind of flipped dictionary for colours.
IDX_TO_COLOR = {num: w for w, num in COLOR_TO_IDX.items()}

# Only doors use the third number (the state).
DOOR_STATES = {0: "open", 1: "closed", 2: "locked"}

# The robot is always in the same square of its own view: bottom row, middle column.
VIEW_SIZE = 7
ROBOT_COLUMN = 3
ROBOT_ROW = 6

# Things we don't put in the description (for now).
SKIP = ["unseen", "empty", "wall", "floor"]


def describe_position(column, row):
    """Say where a square is, from the robot's point of view.

    Examples of what this should return:
        describe_position(3, 4)  ->  "2 steps forward"
        describe_position(2, 4)  ->  "2 steps forward and 1 step left"
        describe_position(5, 6)  ->  "2 steps right"
    """
    parts = []

    # TODO 2: work out how far forward the square is, and add it to parts.
    #   - Row 6 is the robot's own row, and row 0 is the furthest away.
    #   - Add nothing if the distance is 0.
    #   - Write "1 step" but "2 steps".
    
    forward =  ROBOT_ROW - row
    if forward>0:
        word = "step" if forward == 1 else "steps"
        parts.append(f"{forward} {word} forward")
    

    # TODO 3: work out how far left or right the square is, and add it to parts.
    #   - Column 3 is straight ahead. Smaller columns are to the left, bigger to the right.
    #   - Add nothing if the square is straight ahead.

    sideways = column - ROBOT_COLUMN
    if sideways != 0:
        distance = abs(sideways)
        word = "step" if distance == 1 else "steps"
        direction = "left" if sideways < 0 else "right"
        parts.append(f"{distance} {word} {direction}")

    return " and ".join(parts)


def describe(obs):
    """Return a list of sentences, one for each object the robot can see."""
    image = obs["image"]
    sentences = []

    for column in range(VIEW_SIZE):
        for row in range(VIEW_SIZE):
            # The position is where we look. The three numbers are what we find there.
            object_code, color_code, state_code = image[column, row]

            # TODO 4: turn this square into a sentence and add it to sentences.
            #   a. Skip the robot's own square. (If the robot is carrying something, it
            #      shows up there, and we will describe that separately later.)
            #   b. Look up the object's name. If it is in SKIP, move on to the next square.
            #      Hint: the word "continue" jumps to the next turn of a loop.
            #   c. Look up the colour's name.
            #   d. Build a sentence like "a red ball 2 steps forward and 1 step left".
            #      Use describe_position for the second half.
            #   e. For doors, include the state: "a blue door (closed) 3 steps forward".

            if column == ROBOT_COLUMN and row == ROBOT_ROW:
                continue

            object_name = IDX_TO_OBJECT[object_code]
            if object_name in SKIP:
                continue

            color_name = IDX_TO_COLOR[color_code]
            if object_name == "door":
                thing = f"{color_name} door ({DOOR_STATES[state_code]})"
            else:
                thing = f"{color_name} {object_name}"

            sentences.append(f"a {thing} {describe_position(column, row)}")

    # What the robot is carrying shows up in its own square.
    object_code, color_code, _ = image[ROBOT_COLUMN, ROBOT_ROW]
    object_name = IDX_TO_OBJECT[object_code]
    if object_name in SKIP:
        sentences.append("the robot is carrying nothing")
    else:
        sentences.append(f"the robot is carrying a {IDX_TO_COLOR[color_code]} {object_name}")

    return sentences


if __name__ == "__main__":
    # Try it on the room from first_look.py.
    env = gym.make("BabyAI-GoToLocal-v0")
    obs, _ = env.reset(seed=0)

    print("Colours:", IDX_TO_COLOR)
    print("Position test 1:", describe_position(3, 4))
    print("Position test 2:", describe_position(2, 4))
    print("Position test 3:", describe_position(5, 6))

    print("\nMission:", obs["mission"])
    print("The robot sees:")
    for sentence in describe(obs):
        print(" -", sentence)
    env.close()
