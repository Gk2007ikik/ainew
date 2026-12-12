# Teaching a small language model to follow robot commands

Fine-tuning Qwen3-0.6B with LoRA to turn plain-English commands, such as
"go to the green ball", into robot actions in the BabyAI simulator (MiniGrid).

**Status:** setting up. Nothing has been trained and there are no results yet.

## The idea

At every step, the model reads a short text description of what the robot sees and
replies with one action: turn left, turn right, go forward, pick up, drop, or toggle.
It learns by copying an expert that already solves these tasks.

## What will be compared

| Agent | What it shows |
|---|---|
| Random actions | The score you get with no skill at all |
| Qwen3-0.6B, untrained | What the small model can do before training |
| Qwen3-4B in 4-bit, given a few examples | Whether a bigger model can manage without training |
| Qwen3-0.6B + LoRA | What fine-tuning adds |

Each agent will play the same 200 fresh, seeded tasks per level. We will measure:

- **Success rate:** how often the task is completed
- **Valid-action rate:** how often the reply is one of the six allowed actions
- **Steps vs expert:** how many steps it takes compared with the expert
- **Held-out success:** success on a level or colour it never saw in training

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
