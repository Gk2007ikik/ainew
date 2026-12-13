"""Turn the expert recordings into training examples for the language model.

Run it with:  python src/make_dataset.py
(Run src/download_data.py first, so the recordings are on disk.)

Every step of every expert episode becomes one example:
    prompt:     the mission, plus describe() sentences for what the robot sees
    completion: the action the expert took, in words, such as "go forward"

The examples are written as JSONL files (one JSON object per line) in data/sft/.
"""

import json
import random
from collections import Counter

from describe import describe
from download_data import ACTION_NAMES, LEVELS, PROJECT, load_level

OUTPUT_FOLDER = PROJECT / "data" / "sft"

# The model may only answer with one of these. ("done" exists in MiniGrid, but the
# expert never uses it, so we leave it out.)
ALLOWED_ACTIONS = ACTION_NAMES[:6]

# The same rules go at the top of every prompt.
SYSTEM_MESSAGE = (
    "You control a robot in a small grid world. "
    "Each turn you are told your mission and what you can see. "
    "Reply with exactly one action from this list: " + ", ".join(ALLOWED_ACTIONS) + "."
)

# Missions that mention this colour are kept out of training completely. Later we test
# on them to see whether the model can handle a colour it was never trained on.
HELD_OUT_COLOR = "purple"

# 1 in 10 episodes goes to the validation file, used to check training as it runs.
VALIDATION_SHARE = 0.1

# A fixed seed, so the split comes out the same every time the script runs.
SEED = 0


def build_prompt(obs):
    """Make the chat messages the model reads for one step.

    The evaluation script will import this too, so the model sees exactly the same
    kind of prompt when it plays as when it was trained.
    """
    sentences = describe(obs)
    if not sentences:
        sentences = ["nothing"]

    lines = [f"Mission: {obs['mission']}", "You see:"]
    lines += [f"- {sentence}" for sentence in sentences]
    lines.append("What is your next action?")

    return [
        {"role": "system", "content": SYSTEM_MESSAGE},
        {"role": "user", "content": "\n".join(lines)},
    ]


def episode_examples(level, episode_number, episode):
    """Turn one recorded episode into one example per step."""
    views = episode.observations["image"]
    missions = episode.observations["mission"]
    examples = []

    # There is one more view than there are actions: action t is chosen after seeing view t.
    for t, action in enumerate(episode.actions):
        obs = {"image": views[t], "mission": missions[t]}
        examples.append({
            "prompt": build_prompt(obs),
            "completion": [{"role": "assistant", "content": ALLOWED_ACTIONS[int(action)]}],
            # Not used for training. Kept so we can trace an example back to its source.
            "level": level,
            "episode": episode_number,
            "step": t,
        })
    return examples


def split_episodes(level, dataset, rng):
    """Sort one level's episodes into train, validation and held-out lists of examples.

    We split by whole episodes, not by single steps. Steps from the same episode look
    almost the same, so splitting by step would let validation copy from training.
    """
    train, validation, held_out = [], [], []

    for episode_number, episode in enumerate(dataset.iterate_episodes()):
        examples = episode_examples(level, episode_number, episode)
        mission = episode.observations["mission"][0]

        if HELD_OUT_COLOR in mission:
            held_out += examples
        elif rng.random() < VALIDATION_SHARE:
            validation += examples
        else:
            train += examples

    return train, validation, held_out


def save_jsonl(examples, name):
    """Write the examples to data/sft/<name>.jsonl, one per line."""
    path = OUTPUT_FOLDER / f"{name}.jsonl"
    with open(path, "w") as file:
        for example in examples:
            file.write(json.dumps(example) + "\n")
    return path


def print_summary(name, examples):
    """Show how many examples there are, and how often each action is the answer."""
    answers = Counter(example["completion"][0]["content"] for example in examples)
    print(f"\n{name}: {len(examples)} examples")
    for action in ALLOWED_ACTIONS:
        count = answers[action]
        print(f"  {action:10} {count:6}  ({count / len(examples):.1%})")


if __name__ == "__main__":
    rng = random.Random(SEED)
    splits = {"train": [], "validation": [], "held_out": []}

    for level in LEVELS:
        dataset = load_level(level)
        train, validation, held_out = split_episodes(level, dataset, rng)
        splits["train"] += train
        splits["validation"] += validation
        splits["held_out"] += held_out
        print(f"{level}: {len(train)} train, {len(validation)} validation, "
              f"{len(held_out)} held-out examples")

    # Mix the levels together, so training doesn't see all of one level and then the next.
    rng.shuffle(splits["train"])

    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    for name, examples in splits.items():
        print_summary(name, examples)
        print("  saved to", save_jsonl(examples, name).relative_to(PROJECT))

    # Show one example in full, so we can check it reads well.
    example = splits["train"][0]
    print("\nOne training example:")
    for message in example["prompt"] + example["completion"]:
        print(f"[{message['role']}]\n{message['content']}\n")
