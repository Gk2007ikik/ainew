"""Download the BabyAI expert datasets from Minari and check them by replaying every episode."""

import contextlib
import io
import os
import warnings
from collections import Counter
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
# Must be set before minari is imported.
os.environ["MINARI_DATASETS_PATH"] = str(PROJECT / "data" / "minari")

import gymnasium as gym
import minari
import minigrid  # registers the BabyAI envs
import numpy as np

warnings.filterwarnings("ignore")

LEVELS = ["GoToLocal", "PickupLoc", "OpenDoor", "PutNextLocal"]
ACTION_NAMES = ["turn left", "turn right", "go forward", "pick up", "drop", "toggle", "done"]


def load_level(level):
    dataset_id = f"minigrid/BabyAI-{level}/optimal-v0"
    if dataset_id not in minari.list_local_datasets():
        minari.download_dataset(dataset_id)
    return minari.load_dataset(dataset_id)


def episode_seeds(dataset):
    metadata = dataset.storage.get_episode_metadata(range(dataset.total_episodes))
    return [int(m["seed"]) for m in metadata]


def print_summary(level, dataset):
    counts = Counter()
    for episode in dataset.iterate_episodes():
        counts.update(int(a) for a in episode.actions)

    print(f"\n{level}: {dataset.total_episodes} episodes, {dataset.total_steps} steps")
    print("  example mission:", dataset[0].observations["mission"][0])
    for action, count in sorted(counts.items()):
        print(f"  {ACTION_NAMES[action]:10} {count:5}  ({count / dataset.total_steps:.1%})")


def count_matching_episodes(level, dataset):
    """Replay each episode from its seed and check every observation matches the recording."""
    env = gym.make(f"BabyAI-{level}-v0")
    matching = 0

    for episode, seed in zip(dataset.iterate_episodes(), episode_seeds(dataset)):
        with contextlib.redirect_stdout(io.StringIO()):  # silence MiniGrid's re-roll messages
            obs, _ = env.reset(seed=seed)

        views = episode.observations["image"]
        ok = obs["mission"] == episode.observations["mission"][0]
        ok = ok and np.array_equal(obs["image"], views[0])

        reward = 0
        for t, action in enumerate(episode.actions):
            obs, reward, _, _, _ = env.step(int(action))
            ok = ok and np.array_equal(obs["image"], views[t + 1])

        matching += ok and reward > 0

    env.close()
    return matching


if __name__ == "__main__":
    for level in LEVELS:
        dataset = load_level(level)
        print_summary(level, dataset)

        matching = count_matching_episodes(level, dataset)
        print(f"  replay check: {matching} of {dataset.total_episodes} episodes match")
        if matching != dataset.total_episodes:
            raise SystemExit("Recordings don't match the simulator. Check the minigrid version.")

    print("\nAll datasets are ready in data/minari/")
