"""Download the expert recordings and check that they match our simulator.

Run it with:  python src/download_data.py
"""

import contextlib
import io
import os
import warnings
from collections import Counter
from pathlib import Path

# Keep the downloads inside this project instead of Minari's default folder (~/.minari).
# Minari reads this setting when it is imported, so it must be set first.
PROJECT = Path(__file__).resolve().parent.parent
os.environ["MINARI_DATASETS_PATH"] = str(PROJECT / "data" / "minari")

import gymnasium as gym
import minari
import minigrid  # not used by name, but importing it adds the BabyAI levels to Gymnasium
import numpy as np

warnings.filterwarnings("ignore")  # hide harmless library warnings

# Four single-task levels. Together they use all six actions.
LEVELS = [
    "GoToLocal",     # go to the red ball
    "PickupLoc",     # pick up the box on your right
    "OpenDoor",      # open the blue door
    "PutNextLocal",  # put the red box next to the grey ball
]

ACTION_NAMES = ["turn left", "turn right", "go forward", "pick up", "drop", "toggle", "done"]


def load_level(level):
    """Return one level's dataset, downloading it first if we don't have it yet."""
    dataset_id = f"minigrid/BabyAI-{level}/optimal-v0"
    if dataset_id not in minari.list_local_datasets():
        minari.download_dataset(dataset_id)
    return minari.load_dataset(dataset_id)


def print_summary(level, dataset):
    """Show how big the dataset is, an example mission, and how often each action is used."""
    counts = Counter()
    for episode in dataset.iterate_episodes():
        counts.update(int(action) for action in episode.actions)

    print(f"\n{level}: {dataset.total_episodes} episodes, {dataset.total_steps} steps")
    print("  example mission:", dataset[0].observations["mission"][0])
    for action, count in sorted(counts.items()):
        print(f"  {ACTION_NAMES[action]:10} {count:5}  ({count / dataset.total_steps:.1%})")


def count_matching_episodes(level, dataset):
    """Replay every episode in our simulator and count how many match the recording.

    Each recording stores the seed that built its room. If we use the same seed and the
    same actions, we should see exactly what the expert saw at every step.
    """
    env = gym.make(f"BabyAI-{level}-v0")
    all_metadata = dataset.storage.get_episode_metadata(range(dataset.total_episodes))
    matching = 0

    for episode, metadata in zip(dataset.iterate_episodes(), all_metadata):
        # MiniGrid prints a line each time it re-rolls a room. Catch those lines to hide them.
        with contextlib.redirect_stdout(io.StringIO()):
            obs, _ = env.reset(seed=int(metadata["seed"]))

        recorded_views = episode.observations["image"]
        same = obs["mission"] == episode.observations["mission"][0]
        same = same and np.array_equal(obs["image"], recorded_views[0])

        # There is one more view than there are actions: the first view comes before
        # any action. So action number t leads to view number t + 1.
        reward = 0
        for t, action in enumerate(episode.actions):
            obs, reward, _, _, _ = env.step(int(action))
            same = same and np.array_equal(obs["image"], recorded_views[t + 1])

        # A final reward above 0 means the task was completed.
        if same and reward > 0:
            matching += 1

    env.close()
    return matching


if __name__ == "__main__":
    for level in LEVELS:
        dataset = load_level(level)
        print_summary(level, dataset)

        matching = count_matching_episodes(level, dataset)
        print(f"  replay check: {matching} of {dataset.total_episodes} episodes match")
        if matching != dataset.total_episodes:
            raise SystemExit("The recordings don't match. Check the minigrid version.")

    print("\nAll datasets are ready in data/minari/")
