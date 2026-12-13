# Teaching a small language model to follow robot commands

Fine-tuning Qwen3-0.6B with LoRA to turn plain-English commands, such as
"go to the green ball", into robot actions in the BabyAI simulator (MiniGrid).

**Status:** all four agents are tested (see [Results](#results)).

## The idea

At every step, the model reads a short text description of what the robot sees and
replies with one action: turn left, turn right, go forward, pick up, drop, or toggle.
It learns by copying an expert that already solves these tasks.

## What will be compared

| Agent | What it shows |
|---|---|
| Random actions | The score you get with no skill at all |
| Qwen3-0.6B, untrained | What the small model can do before training |
| Qwen3-4B, given a few examples | Whether a bigger model can manage without training |
| Qwen3-0.6B + LoRA | What fine-tuning adds |

Each agent will play the same 200 fresh, seeded tasks per level. We will measure:

- **Success rate:** how often the task is completed
- **Valid-action rate:** how often the reply is one of the six allowed actions
- **Steps vs expert:** how many steps it takes compared with the expert
- **Held-out success:** success on a level or colour it never saw in training

## Results

200 fresh tasks per level (seeds the expert data never used), at most 64 steps per task for every agent.

| Agent | GoToLocal | PickupLoc | OpenDoor | PutNextLocal | **Overall** | Valid replies | Steps vs expert | Held-out colour |
|---|---|---|---|---|---|---|---|---|
| Random actions | 31.0% | 12.0% | 7.5% | 0.0% | **12.6%** | 100% | 6.9x | 13.5% |
| Qwen3-0.6B, untrained | 8.5% | 0.5% | 0.0% | 0.0% | **2.2%** | 99.9% | 1.0x | 3.2% |
| Qwen3-4B, 6 examples, untrained | 12.0% | 0.0% | 0.0% | 0.0% | **3.0%** | 100% | 1.0x | 3.2% |
| Qwen3-0.6B + LoRA | 87.0% | 81.0% | 58.5% | 72.0% | **74.6%** | 100% | 1.0x | 82.5% |

- The untrained model answers "go forward" almost every time. Its replies are valid, but it walks
  into a wall, so it does worse than random. It only wins when the target starts straight ahead.
- Qwen3-4B, nearly 7 times bigger and shown six solved examples (one per action), does barely better
  than the small untrained model: in test runs it also mostly answered "go forward", and it completed none of the 600
  PickupLoc, OpenDoor and PutNextLocal tasks. It ran in full 16-bit precision on a Mac, not 4-bit as
  first planned, because 4-bit loading needs an NVIDIA GPU and the full model fits in 24 GB.
- After LoRA training (1 epoch, 1.7% of the weights), Qwen3-0.6B completes three in four tasks, and when it
  succeeds it uses about as many steps as the expert.
- Every failed task ran out of steps rather than ending in a wrong move. Most of the model's
  mistakes are which way to turn: the prompt only describes the robot's 7x7 view, with no walls and
  no memory, while the expert knows the whole room.
- Held-out colour: missions that mention purple were never trained on, and the model did as well on
  them as on the others. Purple objects did still appear in training descriptions, so this tests
  new missions, not a colour the model has never seen.

Full per-task details are in `results/`. Reproduce with `python src/evaluate.py random|qwen|qwen-lora|qwen-4b-fewshot`.

## Setup

Needs Python 3.11 or newer (tested with 3.12).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Folders

| Folder | Contents |
|---|---|
| `src/` | Python scripts |
| `data/` | Downloaded and generated data (not stored in Git) |
| `notebooks/` | Colab training notebooks |
| `results/` | Evaluation scores |

## Expert data

The expert demonstrations are the BabyAI `optimal` datasets from
[Minari](https://minari.farama.org/datasets/minigrid/).
