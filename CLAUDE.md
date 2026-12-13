# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

LoRA fine-tuning of Qwen3-0.6B to map BabyAI (MiniGrid) missions plus a text description of the agent's view to one of six actions, by imitating the BabyAI expert bot. Four agents are compared on 200 seeded tasks per level: random, untrained Qwen3-0.6B, few-shot Qwen3-4B, and Qwen3-0.6B + LoRA. Training runs on Colab (`notebooks/train_lora.ipynb`); everything else runs locally on macOS (Apple GPU via `mps`).

Code style: keep comments to a minimum, only where the reason isn't obvious from the code. No tutorial-style explanations. The owner presents this project in interviews, so keep the code plain and readable.

## Commands

Python 3.12, dependencies pinned in `requirements.txt`. Run from the repo root with the venv interpreter:

```bash
.venv/bin/python src/download_data.py         # fetch the 4 expert datasets and verify them by replay
.venv/bin/python src/describe.py              # asserts on describe_position + describes the seed-0 room
.venv/bin/python src/make_dataset.py          # writes data/sft/{train,validation,held_out}.jsonl
.venv/bin/python src/evaluate.py random       # -> results/random.json (~12 s)
.venv/bin/python src/evaluate.py random --episodes 20
.venv/bin/python src/evaluate.py qwen         # ~1 h on the Mac
.venv/bin/python src/evaluate.py qwen-lora    # needs the adapter in outputs/qwen3-0.6b-lora/
.venv/bin/python src/evaluate.py qwen-4b-fewshot   # ~4 h on the Mac
```

There is no test suite. Scripts check themselves in `__main__`. For regression checks after refactors, the outputs are deterministic: `make_dataset.py` should reproduce `data/sft/*.jsonl` byte-for-byte, and `evaluate.py random` should reproduce `results/random.json`.

## Architecture

`download_data.py` → `describe.py` → `make_dataset.py` → `evaluate.py`. The scripts import each other by module name (the script's folder is on `sys.path`).

- `download_data.py` sets `MINARI_DATASETS_PATH` before importing `minari`, so it must be imported before `minari` anywhere datasets are loaded. It owns `LEVELS`, `ACTION_NAMES`, `PROJECT`, `load_level()` and `episode_seeds()`.
- `describe.py`: `obs["image"]` is indexed `[col, row]`. The agent is at (3, 6), and a carried object appears in that cell. Walls, floor, empty and unseen cells are skipped, so prompts have no wall information and no memory.
- `make_dataset.py`: `build_prompt()` is the single source of the prompt format and is shared with `evaluate.py`. `SYSTEM_MESSAGE` and the prompt layout must not change, or the trained adapter no longer matches. Data is split by episode (not by step), and missions containing `HELD_OUT_COLOR` ("purple") go only to `held_out.jsonl`.
- `evaluate.py`: agents have `name`, `reset()` and `reply(obs) -> str`, and are registered in `AGENTS`. Invalid replies execute the no-op `done` action. Eval seeds are 0, 1, 2, …, skipping seeds used in the expert data. Expert step counts come from `BabyAIBot`, which reproduces the recordings exactly. Every agent is capped at `MAX_STEPS = 64`.
- `QwenAgent` formats with `enable_thinking=False` and decodes greedily. The notebook's `to_text()` must format training data the same way. `QwenLoRAAgent` only adds the merged adapter.
- `FewShotQwenAgent` runs Qwen3-4B in bf16 (4-bit bitsandbytes needs CUDA). `extra_generate_kwargs()` caches the KV of the fixed system-plus-examples prefix once and passes a deep copy as `generate(cache=...)`. This is about 3× faster with identical answers. The prefix has to be cut from the rendered text, because Qwen's template renders the final assistant turn differently.

## Conventions

- An episode has one more view than actions: action `t` follows view `t`.
- Success means final reward > 0.
- `data/` and `outputs/` are gitignored. `results/` is tracked.
- The Colab notebook trains in fp32 on GPUs below compute capability 8.0 (T4). `torch.cuda.is_bf16_supported()` is True there, but TRL's chunked loss fails.
- Commit messages: no `Co-Authored-By` trailers.
- Unzipping the adapter: `mkdir -p outputs` first, because macOS `unzip -d` won't create parent folders.
