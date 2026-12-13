"""Let an agent play fresh BabyAI tasks and score it.

Run it with:  python src/evaluate.py random
              python src/evaluate.py random --episodes 20     (a quicker test run)

Every agent plays the same tasks: seeds 0, 1, 2, ... on each level. None of these
seeds appear in the expert recordings, so the tasks are new to every agent.

The scores are saved to results/<agent name>.json.
"""

import argparse
import contextlib
import io
import json
import random
from statistics import mean

import gymnasium as gym
from minigrid.utils.baby_ai_bot import BabyAIBot

from download_data import ACTION_NAMES, LEVELS, PROJECT, load_level
from make_dataset import ALLOWED_ACTIONS, HELD_OUT_COLOR

RESULTS_FOLDER = PROJECT / "results"

# MiniGrid's "done" action does nothing in these levels. When an agent's reply isn't
# one of the allowed actions, the robot does this instead: it loses a step but doesn't move.
DO_NOTHING = ACTION_NAMES.index("done")


# ---------------------------------------------------------------------------
# Agents
#
# An agent is anything with two methods:
#   reset()     called at the start of every task
#   reply(obs)  returns the agent's answer as text, such as "go forward"
# Agents answer in text because the language models will, and a reply can be invalid.
# ---------------------------------------------------------------------------

class RandomAgent:
    """Picks one of the six actions at random. The score of an agent with no skill."""

    name = "random"

    def __init__(self, seed=0):
        self.rng = random.Random(seed)  # fixed seed, so every run gives the same scores

    def reset(self):
        pass

    def reply(self, obs):
        return self.rng.choice(ALLOWED_ACTIONS)


AGENTS = {"random": RandomAgent}


# ---------------------------------------------------------------------------
# Playing and scoring
# ---------------------------------------------------------------------------

def parse_action(reply):
    """Turn a reply into an action number, or None if it isn't one of the allowed actions.

    Small differences are forgiven: capital letters, spaces around it, a full stop at the end.
    """
    cleaned = reply.strip().lower().rstrip(".").strip()
    if cleaned in ALLOWED_ACTIONS:
        return ALLOWED_ACTIONS.index(cleaned)
    return None


def reset_quietly(env, seed):
    """Reset the environment. MiniGrid prints a line when it re-rolls a room; hide it."""
    with contextlib.redirect_stdout(io.StringIO()):
        obs, _ = env.reset(seed=seed)
    return obs


def expert_steps(env, seed):
    """Count how many steps the expert bot needs for this task.

    This is the same bot that made the expert recordings, so it plays exactly like them.
    """
    reset_quietly(env, seed)
    bot = BabyAIBot(env.unwrapped)
    steps = 0
    while True:
        _, _, terminated, truncated, _ = env.step(bot.replan())
        steps += 1
        if terminated or truncated:
            return steps


def play_episode(env, agent, seed):
    """Let the agent play one task until it succeeds or runs out of steps."""
    obs = reset_quietly(env, seed)
    agent.reset()
    mission = obs["mission"]
    invalid_replies = 0
    steps = 0
    reward = 0

    while True:
        action = parse_action(agent.reply(obs))
        if action is None:
            invalid_replies += 1
            action = DO_NOTHING

        obs, reward, terminated, truncated, _ = env.step(action)
        steps += 1
        if terminated or truncated:
            break

    return {
        "seed": seed,
        "mission": mission,
        "success": reward > 0,  # BabyAI only gives a reward when the task is completed
        "steps": steps,
        "invalid_replies": invalid_replies,
    }


def evaluation_seeds(level, count):
    """Return the first `count` seeds that were not used in the expert recordings."""
    dataset = load_level(level)
    metadata = dataset.storage.get_episode_metadata(range(dataset.total_episodes))
    used = {int(episode["seed"]) for episode in metadata}

    seeds = []
    seed = 0
    while len(seeds) < count:
        if seed not in used:
            seeds.append(seed)
        seed += 1
    return seeds


def summarise(episodes):
    """Work out the scores for a list of played episodes."""
    total_replies = sum(episode["steps"] for episode in episodes)
    total_invalid = sum(episode["invalid_replies"] for episode in episodes)
    wins = [episode for episode in episodes if episode["success"]]
    held_out = [episode for episode in episodes if HELD_OUT_COLOR in episode["mission"]]
    seen = [episode for episode in episodes if HELD_OUT_COLOR not in episode["mission"]]

    def success_rate(group):
        return mean(episode["success"] for episode in group) if group else None

    return {
        "episodes": len(episodes),
        "success_rate": success_rate(episodes),
        "valid_action_rate": 1 - total_invalid / total_replies,
        # Only for tasks the agent completed: 1.0 means as few steps as the expert, 2.0 twice as many.
        "steps_vs_expert": mean(e["steps"] / e["expert_steps"] for e in wins) if wins else None,
        "seen_color_success": success_rate(seen),
        "held_out_color_success": success_rate(held_out),
        "held_out_color_episodes": len(held_out),
    }


def evaluate(agent, levels, episodes_per_level):
    """Play every level and return all the scores, ready to save as JSON."""
    results = {"agent": agent.name, "episodes_per_level": episodes_per_level, "levels": {}}
    all_episodes = []

    for level in levels:
        env = gym.make(f"BabyAI-{level}-v0")
        episodes = []
        for seed in evaluation_seeds(level, episodes_per_level):
            episode = play_episode(env, agent, seed)
            episode["expert_steps"] = expert_steps(env, seed)
            episode["level"] = level
            episodes.append(episode)
        env.close()

        results["levels"][level] = summarise(episodes)
        all_episodes += episodes
        print_scores(level, results["levels"][level])

    results["overall"] = summarise(all_episodes)
    results["episode_details"] = all_episodes
    return results


def print_scores(name, scores):
    """Print one line of scores."""
    def percent(value):
        return "  n/a" if value is None else f"{value:5.1%}"

    steps = "  n/a" if scores["steps_vs_expert"] is None else f"{scores['steps_vs_expert']:4.1f}x"
    print(f"{name:13} success {percent(scores['success_rate'])}   "
          f"valid {percent(scores['valid_action_rate'])}   "
          f"steps vs expert {steps}   "
          f"held-out colour {percent(scores['held_out_color_success'])} "
          f"({scores['held_out_color_episodes']} tasks)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("agent", choices=AGENTS, help="which agent plays")
    parser.add_argument("--episodes", type=int, default=200, help="tasks per level")
    args = parser.parse_args()

    agent = AGENTS[args.agent]()
    results = evaluate(agent, LEVELS, args.episodes)
    print_scores("Overall", results["overall"])

    RESULTS_FOLDER.mkdir(exist_ok=True)
    path = RESULTS_FOLDER / f"{agent.name}.json"
    with open(path, "w") as file:
        json.dump(results, file, indent=2)
    print("\nSaved to", path.relative_to(PROJECT))
