"""Build SFT data from the expert episodes: one prompt/completion pair per step.

Writes data/sft/{train,validation,held_out}.jsonl. Run download_data.py first.
"""

import json
import random
from collections import Counter

from describe import describe
from download_data import ACTION_NAMES, LEVELS, PROJECT, load_level

OUTPUT_DIR = PROJECT / "data" / "sft"

ALLOWED_ACTIONS = ACTION_NAMES[:6]  # the expert never uses "done"

# The trained adapter depends on this exact wording.
SYSTEM_MESSAGE = (
    "You control a robot in a small grid world. "
    "Each turn you are told your mission and what you can see. "
    "Reply with exactly one action from this list: " + ", ".join(ALLOWED_ACTIONS) + "."
)

# Missions mentioning this colour are kept out of train/validation.
HELD_OUT_COLOR = "purple"
VALIDATION_SHARE = 0.1
SEED = 0


def build_prompt(obs):
    lines = [f"Mission: {obs['mission']}", "You see:"]
    lines += [f"- {s}" for s in describe(obs)]
    lines.append("What is your next action?")
    return [
        {"role": "system", "content": SYSTEM_MESSAGE},
        {"role": "user", "content": "\n".join(lines)},
    ]


def episode_examples(level, episode_idx, episode):
    views = episode.observations["image"]
    missions = episode.observations["mission"]
    examples = []
    # views has one more entry than actions; action t follows view t.
    for t, action in enumerate(episode.actions):
        obs = {"image": views[t], "mission": missions[t]}
        examples.append({
            "prompt": build_prompt(obs),
            "completion": [{"role": "assistant", "content": ALLOWED_ACTIONS[int(action)]}],
            "level": level,
            "episode": episode_idx,
            "step": t,
        })
    return examples


def split_episodes(level, dataset, rng):
    # Split by episode, not by step: steps within an episode are near-duplicates.
    train, validation, held_out = [], [], []
    for i, episode in enumerate(dataset.iterate_episodes()):
        examples = episode_examples(level, i, episode)
        if HELD_OUT_COLOR in episode.observations["mission"][0]:
            held_out += examples
        elif rng.random() < VALIDATION_SHARE:
            validation += examples
        else:
            train += examples
    return train, validation, held_out


def save_jsonl(examples, name):
    path = OUTPUT_DIR / f"{name}.jsonl"
    with open(path, "w") as f:
        for example in examples:
            f.write(json.dumps(example) + "\n")
    return path


def print_summary(name, examples):
    answers = Counter(ex["completion"][0]["content"] for ex in examples)
    print(f"\n{name}: {len(examples)} examples")
    for action in ALLOWED_ACTIONS:
        print(f"  {action:10} {answers[action]:6}  ({answers[action] / len(examples):.1%})")


if __name__ == "__main__":
    rng = random.Random(SEED)
    splits = {"train": [], "validation": [], "held_out": []}

    for level in LEVELS:
        train, validation, held_out = split_episodes(level, load_level(level), rng)
        splits["train"] += train
        splits["validation"] += validation
        splits["held_out"] += held_out
        print(f"{level}: {len(train)} train, {len(validation)} validation, "
              f"{len(held_out)} held-out examples")

    rng.shuffle(splits["train"])

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, examples in splits.items():
        print_summary(name, examples)
        print("  saved to", save_jsonl(examples, name).relative_to(PROJECT))

    example = splits["train"][0]
    print("\nExample:")
    for message in example["prompt"] + example["completion"]:
        print(f"[{message['role']}]\n{message['content']}\n")
