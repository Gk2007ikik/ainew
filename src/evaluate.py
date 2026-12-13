"""Evaluate an agent on fresh BabyAI tasks.

    python src/evaluate.py random
    python src/evaluate.py qwen
    python src/evaluate.py qwen-lora
    python src/evaluate.py qwen-4b-fewshot
    python src/evaluate.py random --episodes 20

Each level uses seeds 0, 1, 2, ..., skipping any seed that appears in the expert data.
Results go to results/<agent>.json.
"""

import argparse
import contextlib
import copy
import io
import json
import random
from statistics import mean

import gymnasium as gym
from minigrid.utils.baby_ai_bot import BabyAIBot

from download_data import ACTION_NAMES, LEVELS, PROJECT, episode_seeds, load_level
from make_dataset import ALLOWED_ACTIONS, HELD_OUT_COLOR, build_prompt

RESULTS_DIR = PROJECT / "results"

# Invalid replies cost a step but don't move the agent ("done" is a no-op in these levels).
NOOP = ACTION_NAMES.index("done")

# Same cap for every agent. The level limits go up to 576 (OpenDoor), but the expert
# never needs more than 25 steps on these tasks.
MAX_STEPS = 64


class RandomAgent:
    name = "random"

    def __init__(self, seed=0):
        self.rng = random.Random(seed)

    def reset(self):
        pass

    def reply(self, obs):
        return self.rng.choice(ALLOWED_ACTIONS)


class QwenAgent:
    name = "qwen3-0.6b"
    model_id = "Qwen/Qwen3-0.6B"

    def __init__(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        if torch.cuda.is_available():
            self.device = "cuda"
        elif torch.backends.mps.is_available():
            self.device = "mps"
        else:
            self.device = "cpu"

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self.model = AutoModelForCausalLM.from_pretrained(self.model_id, dtype="auto")
        self.model.to(self.device).eval()

    def reset(self):
        pass

    def messages(self, obs):
        return build_prompt(obs)

    def extra_generate_kwargs(self, text, inputs):
        return {}

    def reply(self, obs):
        # Must match the formatting used for training (enable_thinking=False).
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
                **self.extra_generate_kwargs(text, inputs),
                max_new_tokens=8,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
            )
        answer = output[0, inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(answer, skip_special_tokens=True)


class QwenLoRAAgent(QwenAgent):
    name = "qwen3-0.6b-lora"
    adapter_dir = PROJECT / "outputs" / "qwen3-0.6b-lora"

    def __init__(self):
        if not (self.adapter_dir / "adapter_config.json").exists():
            raise SystemExit(
                f"No adapter in {self.adapter_dir}. Train one with notebooks/train_lora.ipynb, then:\n"
                "  mkdir -p outputs\n"
                "  unzip ~/Downloads/qwen3-0.6b-lora.zip -d outputs/qwen3-0.6b-lora"
            )
        super().__init__()

        from peft import PeftModel

        self.model = PeftModel.from_pretrained(self.model, self.adapter_dir).merge_and_unload()
        self.model.to(self.device).eval()


class FewShotQwenAgent(QwenAgent):
    """Untrained Qwen3-4B with one solved training example per action in the prompt."""

    name = "qwen3-4b-fewshot"
    model_id = "Qwen/Qwen3-4B"
    train_file = PROJECT / "data" / "sft" / "train.jsonl"

    def __init__(self):
        if not self.train_file.exists():
            raise SystemExit("No training data. Run src/make_dataset.py first.")
        super().__init__()
        self.examples = self.pick_examples()
        self.prefix = None

    def pick_examples(self):
        chosen = {}
        with open(self.train_file) as f:
            for line in f:
                example = json.loads(line)
                chosen.setdefault(example["completion"][0]["content"], example)
                if len(chosen) == len(ALLOWED_ACTIONS):
                    break
        return [chosen[action] for action in ALLOWED_ACTIONS]

    def messages(self, obs):
        system, question = build_prompt(obs)
        chat = [system]
        for example in self.examples:
            chat += [example["prompt"][1], example["completion"][0]]
        chat.append(question)
        return chat

    def extra_generate_kwargs(self, text, inputs):
        # The system message and examples (~580 of ~720 tokens) never change, so compute
        # their KV cache once and start each step from a copy of it.
        if self.prefix is None:
            # Cut the rendered text rather than rendering the examples on their own: the
            # chat template formats the final assistant turn differently.
            prefix_text = text[: text.rindex("<|im_start|>user")]
            prefix_ids = self.tokenizer(prefix_text, return_tensors="pt").input_ids.to(self.device)
            with self.torch.no_grad():
                cache = self.model(prefix_ids, use_cache=True).past_key_values
            self.prefix = (prefix_ids, cache)

        prefix_ids, cache = self.prefix
        if not self.torch.equal(inputs["input_ids"][0, : prefix_ids.shape[1]], prefix_ids[0]):
            raise RuntimeError("Prompt no longer starts with the cached prefix.")
        return {"cache": copy.deepcopy(cache)}  # generate() extends the cache in place


AGENTS = {
    "random": RandomAgent,
    "qwen": QwenAgent,
    "qwen-lora": QwenLoRAAgent,
    "qwen-4b-fewshot": FewShotQwenAgent,
}


def parse_action(reply):
    cleaned = reply.strip().lower().rstrip(".").strip()
    return ALLOWED_ACTIONS.index(cleaned) if cleaned in ALLOWED_ACTIONS else None


def reset_quietly(env, seed):
    with contextlib.redirect_stdout(io.StringIO()):  # silence MiniGrid's re-roll messages
        obs, _ = env.reset(seed=seed)
    return obs


def expert_steps(env, seed):
    """Steps the BabyAI bot needs (the same bot that generated the expert data)."""
    reset_quietly(env, seed)
    bot = BabyAIBot(env.unwrapped)
    n = 0
    while True:
        _, _, terminated, truncated, _ = env.step(bot.replan())
        n += 1
        if terminated or truncated:
            return n


def play_episode(env, agent, seed, max_steps=MAX_STEPS):
    obs = reset_quietly(env, seed)
    agent.reset()
    mission = obs["mission"]
    invalid = 0
    n = 0
    reward = 0

    while True:
        action = parse_action(agent.reply(obs))
        if action is None:
            invalid += 1
            action = NOOP
        obs, reward, terminated, truncated, _ = env.step(action)
        n += 1
        if terminated or truncated or n >= max_steps:
            break

    return {
        "seed": seed,
        "mission": mission,
        "success": reward > 0,
        "steps": n,
        "invalid_replies": invalid,
    }


def evaluation_seeds(level, count):
    used = set(episode_seeds(load_level(level)))
    seeds = []
    seed = 0
    while len(seeds) < count:
        if seed not in used:
            seeds.append(seed)
        seed += 1
    return seeds


def summarise(episodes):
    def success_rate(group):
        return mean(e["success"] for e in group) if group else None

    wins = [e for e in episodes if e["success"]]
    held_out = [e for e in episodes if HELD_OUT_COLOR in e["mission"]]
    seen = [e for e in episodes if HELD_OUT_COLOR not in e["mission"]]
    total_steps = sum(e["steps"] for e in episodes)

    return {
        "episodes": len(episodes),
        "success_rate": success_rate(episodes),
        "valid_action_rate": 1 - sum(e["invalid_replies"] for e in episodes) / total_steps,
        # Successful episodes only.
        "steps_vs_expert": mean(e["steps"] / e["expert_steps"] for e in wins) if wins else None,
        "seen_color_success": success_rate(seen),
        "held_out_color_success": success_rate(held_out),
        "held_out_color_episodes": len(held_out),
    }


def evaluate(agent, levels, episodes_per_level, max_steps=MAX_STEPS):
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
        print_scores(level, results["levels"][level])
        all_episodes += episodes

    results["overall"] = summarise(all_episodes)
    results["episode_details"] = all_episodes
    return results


def print_scores(name, scores):
    def pct(value):
        return "  n/a" if value is None else f"{value:5.1%}"

    ratio = scores["steps_vs_expert"]
    ratio = "  n/a" if ratio is None else f"{ratio:4.1f}x"
    print(f"{name:13} success {pct(scores['success_rate'])}   "
          f"valid {pct(scores['valid_action_rate'])}   "
          f"steps vs expert {ratio}   "
          f"held-out colour {pct(scores['held_out_color_success'])} "
          f"({scores['held_out_color_episodes']} tasks)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate an agent on fresh BabyAI tasks.")
    parser.add_argument("agent", choices=AGENTS)
    parser.add_argument("--episodes", type=int, default=200, help="tasks per level")
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    args = parser.parse_args()

    agent = AGENTS[args.agent]()
    results = evaluate(agent, LEVELS, args.episodes, args.max_steps)
    print_scores("Overall", results["overall"])

    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{agent.name}.json"
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved to", path.relative_to(PROJECT))
