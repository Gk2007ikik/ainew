# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Fine-tuning Qwen3-0.6B with LoRA to turn plain-English commands ("go to the green ball") into robot actions in BabyAI (MiniGrid). At each step the model reads a text description of the robot's view and replies with one of six actions; it learns by imitating the BabyAI expert bot. The plan compares four agents (random, untrained Qwen3-0.6B, few-shot Qwen3-4B in 4-bit, Qwen3-0.6B + LoRA) on 200 seeded tasks per level, measuring success rate, valid-action rate, steps vs expert, and success on a held-out colour. Training runs on Colab (`notebooks/`); everything else runs locally on macOS.

This is a learning project: the owner is a beginner preparing to explain the code in interviews. Code and comments are written in plain English for that reader, and some files are handed over as scaffolds with numbered `TODO`s for the owner to fill in. Keep existing comments and `__main__` tests when editing, match that style in new code, and don't overwrite uncommitted edits the owner is making by hand.

## Commands

Python 3.12, with dependencies pinned in `requirements.txt` (`python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt`). Always run from the repo root with the venv's interpreter:

```bash
.venv/bin/python src/download_data.py        # download the 4 expert datasets and verify them by replay (run first)
.venv/bin/python src/describe.py             # self-test: position examples + description of the seed-0 room
.venv/bin/python src/make_dataset.py         # write data/sft/{train,validation,held_out}.jsonl
.venv/bin/python src/evaluate.py random      # score an agent -> results/random.json (~12 s)
.venv/bin/python src/evaluate.py random --episodes 20   # quicker run
.venv/bin/python src/evaluate.py qwen        # untrained Qwen3-0.6B on the Mac GPU, about 1 hour
.venv/bin/python src/evaluate.py qwen-lora   # needs the trained adapter in outputs/qwen3-0.6b-lora/
.venv/bin/python src/evaluate.py qwen-4b-fewshot   # Qwen3-4B + 6 solved examples, ~0.4 s/step on the Mac
```

There is no test suite or linter. Each script's `__main__` block is its check. `describe.py` should print "2 steps forward", "2 steps forward and 1 step left", "2 steps right", and "a green ball 3 steps forward" for seed 0. `download_data.py` exits with an error if any recording fails to replay. `first_look.py` opens a GUI window.

## Architecture

A pipeline of scripts in `src/` that import each other by module name (this works because Python puts the script's folder on `sys.path`):

`download_data.py` → `describe.py` → `make_dataset.py` → `evaluate.py`

- **`download_data.py`** sets `MINARI_DATASETS_PATH` to `data/minari/` *before* importing `minari`, so any script that loads datasets must import it before `minari`. It also owns `LEVELS` (GoToLocal, PickupLoc, OpenDoor, PutNextLocal, which together use all six actions), `ACTION_NAMES`, `PROJECT` and `load_level()`.
- **`describe.py`** turns `obs["image"]` (7×7×3 codes of object, colour and state) into sentences. The image is indexed `image[column, row]`. The robot is always at column 3, row 6 of its own view, and a carried object appears in that square. Walls, floor, empty and unseen squares are skipped, so the model gets no wall information and no memory of earlier steps.
- **`make_dataset.py`** turns each expert step into a TRL conversational prompt/completion example (system rules + user message built from `describe()` → assistant action text). `build_prompt()` is the single source of the prompt format and is meant to be imported by the evaluation agents, so training and play prompts stay identical. Data is split by whole episode, not by step, to avoid leakage. Missions containing `HELD_OUT_COLOR` ("purple") go only to `held_out.jsonl`. The splits are seeded (`SEED = 0`).
- **`evaluate.py`** contains agent classes with `name`, `reset()` and `reply(obs) -> str`, registered in `AGENTS`. Replies go through `parse_action()`; an invalid reply costs a step and executes MiniGrid's no-op `done` action. Tasks use seeds 0, 1, 2, … and skip any seed found in the expert recordings. The expert step count comes from `minigrid.utils.baby_ai_bot.BabyAIBot`, which reproduces the recordings exactly. Results go to `results/<agent>.json` (summary + per-episode details).

Data conventions that hold across files:

- An episode has one more view than actions: action `t` is chosen after view `t` and produces view `t + 1`.
- Action numbers are 0–5 (`turn left, turn right, go forward, pick up, drop, toggle`). Action 6 `done` is never used by the expert.
- Success means final reward > 0.
- MiniGrid prints a line when it re-rolls a room on reset; scripts hide it with `contextlib.redirect_stdout`.
- `evaluate.py` caps every agent at `MAX_STEPS = 64` steps per task on every level (`--max-steps` to change). The levels' own limits are 64 / 64 / 576 / 128, but the expert never needs more than 25 steps, and a failing language model would otherwise take hours on OpenDoor.
- LoRA training happens in `notebooks/train_lora.ipynb` on Colab: upload `data/sft/{train,validation}.jsonl`, train, then download `qwen3-0.6b-lora.zip` and unzip it into `outputs/qwen3-0.6b-lora/` (gitignored; run `mkdir -p outputs` first, because macOS `unzip -d` won't create the parent folder). The notebook's `QUICK_TEST = True` runs the whole pipeline on 64 examples in about a minute, and the same code runs on the Mac. `QwenLoRAAgent` subclasses `QwenAgent` and merges the adapter, so the two agents differ only in training.
- `QwenAgent` uses the chat template with `enable_thinking=False` and greedy decoding. LoRA training must format prompts the same way. It runs on Apple GPU (`mps`) at about 77 ms per step.
- `FewShotQwenAgent` runs Qwen3-4B in full bf16 on the Mac (about 8 GB; it fits in 24 GB), not 4-bit as the README plan first said, because 4-bit `bitsandbytes` needs CUDA. Its prompt is the rules + one training example per action as earlier chat turns + the real question (about 720 tokens). `reused_work()` computes the KV cache of the fixed rules-and-examples part once and passes a deep copy to `generate(cache=...)` at each step, about 3× faster with identical answers. The fixed part must be cut from the finished template text (`rindex("<|im_start|>user")`), because Qwen's template renders the last assistant turn of a chat differently.
- `data/` is gitignored and rebuilt by the scripts. `results/` is tracked.
- Commits are one per script, with messages like `Add <script>.py: <what it does>`.
