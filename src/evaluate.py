"""Let an agent play fresh BabyAI tasks and score it.

Run it with:  python src/evaluate.py random
              python src/evaluate.py random --episodes 20     (a quicker test run)
              python src/evaluate.py qwen                     (untrained Qwen3-0.6B, about 1 hour)
              python src/evaluate.py qwen-lora                (Qwen3-0.6B after LoRA training)
              python src/evaluate.py qwen-4b-fewshot          (Qwen3-4B shown 6 solved examples)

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
from make_dataset import ALLOWED_ACTIONS, HELD_OUT_COLOR, build_prompt

RESULTS_FOLDER = PROJECT / "results"

# MiniGrid's "done" action does nothing in these levels. When an agent's reply isn't
# one of the allowed actions, the robot does this instead: it loses a step but doesn't move.
DO_NOTHING = ACTION_NAMES.index("done")

# Every agent gets at most this many steps per task, on every level. The levels' own limits
# go up to 576 (OpenDoor), which makes a language model that keeps failing very slow to test.
# The expert never needs more than 25 steps on our tasks, so 64 still leaves plenty of room.
MAX_STEPS = 64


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


class QwenAgent:
    """Shows a Qwen3 language model the prompt from build_prompt() and uses its answer."""

    name = "qwen3-0.6b"
    model_id = "Qwen/Qwen3-0.6B"

    def __init__(self):
        # Imported here, not at the top, so the random agent runs without loading PyTorch.
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        # Use the fastest chip available: an NVIDIA GPU (Colab), the Mac's GPU, or the CPU.
        if torch.cuda.is_available():
            self.device = "cuda"
        elif torch.backends.mps.is_available():
            self.device = "mps"
        else:
            self.device = "cpu"

        # The first run downloads the model (about 1.5 GB) into the Hugging Face cache.
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self.model = AutoModelForCausalLM.from_pretrained(self.model_id, dtype="auto")
        self.model.to(self.device)
        self.model.eval()

    def reset(self):
        pass

    def messages(self, obs):
        """The chat the model reads for this step. The few-shot agent changes only this."""
        return build_prompt(obs)

    def reply(self, obs):
        # The chat template wraps the messages in the special markers Qwen was trained on.
        # enable_thinking=False: Qwen3 can "think out loud" before answering, but we want
        # just the action. Training on Colab must use the same setting.
        text = self.tokenizer.apply_chat_template(
            self.messages(obs),
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)

        with self.torch.no_grad():
            output = self.model.generate(
                **inputs,
                **self.reused_work(text, inputs),
                max_new_tokens=8,   # the longest action, "turn right", is only a few tokens
                do_sample=False,    # always pick the most likely word, so runs are repeatable
                temperature=None,   # these three only matter when sampling; unset them
                top_p=None,         # to stop transformers warning about them
                top_k=None,
            )

        # The output starts with the prompt. Keep only the new tokens: the answer.
        answer = output[0, inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(answer, skip_special_tokens=True)

    def reused_work(self, text, inputs):
        """Extra settings for generate(). Nothing here; the few-shot agent uses it to save time."""
        return {}


class QwenLoRAAgent(QwenAgent):
    """Qwen3-0.6B plus the LoRA adapter trained in notebooks/train_lora.ipynb.

    Everything else (the prompt, the settings, the reply) is inherited from QwenAgent, so the
    only difference between the two agents is the training.
    """

    name = "qwen3-0.6b-lora"
    adapter_folder = PROJECT / "outputs" / "qwen3-0.6b-lora"

    def __init__(self):
        # Check first, so we don't spend time loading the model for nothing.
        if not (self.adapter_folder / "adapter_config.json").exists():
            raise SystemExit(
                f"No adapter found in {self.adapter_folder}.\n"
                "Train one with notebooks/train_lora.ipynb, then unzip it there:\n"
                "  mkdir -p outputs\n"
                "  unzip ~/Downloads/qwen3-0.6b-lora.zip -d outputs/qwen3-0.6b-lora"
            )
        super().__init__()

        from peft import PeftModel

        # Put the adapter on top of the model, then fold it into the model's own numbers,
        # so each step runs as fast as the untrained model.
        self.model = PeftModel.from_pretrained(self.model, self.adapter_folder)
        self.model = self.model.merge_and_unload()
        self.model.to(self.device)
        self.model.eval()


class FewShotQwenAgent(QwenAgent):
    """Qwen3-4B, untrained, shown a few solved examples before each question.

    This tests whether a bigger model can learn the task from examples in the prompt alone
    ("in-context learning"), without any training.
    """

    name = "qwen3-4b-fewshot"
    model_id = "Qwen/Qwen3-4B"   # about 8 GB; downloaded on the first run
    training_file = PROJECT / "data" / "sft" / "train.jsonl"

    def __init__(self):
        if not self.training_file.exists():
            raise SystemExit("No training examples found. Run src/make_dataset.py first.")
        super().__init__()
        self.examples = self.pick_examples()
        self.fixed_part = None   # filled in at the first step; see reused_work()

    def pick_examples(self):
        """Take one expert example for each of the six actions, so every action is shown once.

        The examples come from the training file, so they never overlap with the test tasks.
        """
        chosen = {}
        with open(self.training_file) as file:
            for line in file:
                example = json.loads(line)
                action = example["completion"][0]["content"]
                if action not in chosen:
                    chosen[action] = example
                if len(chosen) == len(ALLOWED_ACTIONS):
                    break
        return [chosen[action] for action in ALLOWED_ACTIONS]

    def messages(self, obs):
        # The rules first, then each example as an earlier question and answer, then the
        # real question. To the model it looks like a chat where it already answered correctly.
        rules, question = build_prompt(obs)
        chat = [rules]
        for example in self.examples:
            chat.append(example["prompt"][1])        # the example's question
            chat.append(example["completion"][0])    # the expert's answer
        chat.append(question)
        return chat

    def reused_work(self, text, inputs):
        """Read the rules and examples once, and reuse that work at every step.

        The rules and examples are the same at every step (about 580 of the 720 tokens).
        The first time, the model reads them and we keep its notes on them (its "KV cache").
        After that, each step starts from a copy of those notes and only reads the new
        question. The answers are exactly the same, about 3 times faster.
        """
        import copy

        if self.fixed_part is None:
            # Cut the finished prompt text just before the real question. (Formatting the
            # examples on their own would not work: the chat template writes the last
            # message of a chat slightly differently, so the text wouldn't match.)
            fixed_text = text[: text.rindex("<|im_start|>user")]
            fixed_ids = self.tokenizer(fixed_text, return_tensors="pt").input_ids.to(self.device)
            with self.torch.no_grad():
                notes = self.model(fixed_ids, use_cache=True).past_key_values
            self.fixed_part = (fixed_ids, notes)

        fixed_ids, notes = self.fixed_part
        # Safety check: the prompt must really start with the part we read before.
        start = inputs["input_ids"][0, : fixed_ids.shape[1]]
        if not self.torch.equal(start, fixed_ids[0]):
            raise RuntimeError("The prompt no longer starts with the saved rules and examples.")

        # generate() adds to the notes as it goes, so give it a copy and keep the original clean.
        return {"cache": copy.deepcopy(notes)}


AGENTS = {
    "random": RandomAgent,
    "qwen": QwenAgent,
    "qwen-lora": QwenLoRAAgent,
    "qwen-4b-fewshot": FewShotQwenAgent,
}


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


def play_episode(env, agent, seed, max_steps=MAX_STEPS):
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
        if terminated or truncated or steps >= max_steps:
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


def evaluate(agent, levels, episodes_per_level, max_steps=MAX_STEPS):
    """Play every level and return all the scores, ready to save as JSON."""
    results = {
        "agent": agent.name,
        "episodes_per_level": episodes_per_level,
        "max_steps": max_steps,
        "levels": {},
    }
    all_episodes = []

    for level in levels:
        env = gym.make(f"BabyAI-{level}-v0")
        episodes = []
        for seed in evaluation_seeds(level, episodes_per_level):
            episode = play_episode(env, agent, seed, max_steps)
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
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS, help="step limit per task")
    args = parser.parse_args()

    agent = AGENTS[args.agent]()
    results = evaluate(agent, LEVELS, args.episodes, args.max_steps)
    print_scores("Overall", results["overall"])

    RESULTS_FOLDER.mkdir(exist_ok=True)
    path = RESULTS_FOLDER / f"{agent.name}.json"
    with open(path, "w") as file:
        json.dump(results, file, indent=2)
    print("\nSaved to", path.relative_to(PROJECT))
