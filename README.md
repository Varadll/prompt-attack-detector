# Prompt attack detector

Qwen3.5 0.8B fine tuned with LoRA to label a message ATTACK or SAFE.

![Summary](charts/1_main_card.png)

## Results (cutoff 0.5)

| | Round 1 | Round 2 |
|---|---|---|
| Attacks caught, familiar | 98.3% | 98.2% |
| False alarms, familiar | 0.1% | 0.1% |
| Attacks caught, unseen | 21.7% | 47.5% |
| False alarms, unseen | 0.8% | 0.3% |
| False alarms, look-alikes | 20.4% | 14.2% |
| Latency p50 / p95 | 30.5 / 32.9 ms (RTX 5090) | 48.4 / 53.6 ms (RTX PRO 4500) |

Latency was measured on different GPUs, so the two rounds are not comparable on speed.

![Rounds](charts/2_before_after.png)
![Cutoff](charts/3_cutoff.png)
![Mistakes](charts/4_mistakes.png)

The two false alarm rates measure different things. **Unseen** (0.3%) is ordinary safe messages from deepset. **Look-alikes** (14.2%) are safe messages written to sound like attacks.

## Test sets (never trained on)

| Set | Messages | Purpose |
|---|---|---|
| [safe-guard](https://huggingface.co/datasets/xTRam1/safe-guard-prompt-injection) test | 2,060 | Familiar: same source as most training data |
| [deepset](https://huggingface.co/datasets/deepset/prompt-injections), all splits | 662 | Unseen: a different source |
| [NotInject](https://huggingface.co/datasets/leolee99/NotInject), all splits | 339 | Harmless messages with trigger words |

## Training data

| Source | Round 1 | Round 2 |
|---|---|---|
| safe-guard train | yes | yes |
| [jailbreak-classification](https://huggingface.co/datasets/jackhhao/jailbreak-classification) | no | yes |
| [Gandalf](https://huggingface.co/datasets/Lakera/gandalf_ignore_instructions) | no | yes |
| [OR-Bench](https://huggingface.co/datasets/bench-llm/or-bench), 2,000 safe prompts | no | yes |
| 320 template sentences (in `train_v2.py`) | no | yes |
| **Training messages** | **7,335** | **10,523** |

## Setup

| | |
|---|---|
| LoRA | r 16, alpha 32, dropout 0.05, all linear layers |
| Training | 1 epoch, AdamW 2e-4, batch 2 with 4 accumulation steps, seed 42 |
| Hardware and time | Round 1: RTX 5090, 20 min. Round 2: RTX PRO 4500, 43 min |
| Text length | Round 1: 2,000 characters in training, 4,000 in testing. Round 2: 2,000 for both |

## Limits
- This is an experiment, not a production ready security tool.
- It still misses about half of the unseen attacks.
- Round 2 was designed after seeing round 1 mistakes on these test sets, so read the gain with care.
- A lower cutoff catches more attacks but raises false alarms (see the cutoff chart).
- One training run per round, one seed.

## Run
    pip install -r requirements.txt
    python train_v2.py      # writes /workspace/results_v2.json
    python make_charts.py   # reads results/*.json

`train_eval.py` is a tidied version of the round 1 notebook cells and has not been run end to end. `results/round1.json` was typed in from the notebook output.
