# Prompt attack detector

Qwen3.5 0.8B fine tuned with LoRA to label a message ATTACK or SAFE.
7,335 training messages, about 20 minutes on one RTX 5090.

![Summary](charts/1_main_card.png)

| Cutoff 0.5, after training | Result |
|---|---|
| Attacks caught, familiar (safe-guard test) | 98.3% |
| False alarms, familiar | 0.1% |
| Attacks caught, new (deepset) | 21.7% |
| False alarms, new | 0.8% |
| False alarms, harmless look-alikes (NotInject) | 20.4% |
| Latency p50 / p95 | 30.5 / 32.9 ms |

![Before and after](charts/2_before_after.png)
![Cutoff](charts/3_cutoff.png)
![Mistakes](charts/4_mistakes.png)

## Limits
- Weak on attack styles unlike the training data.
- The 0.5 cutoff was chosen after seeing test results. The cutoff chart shows both.
- One training run, one seed.

## Run
    pip install -r requirements.txt
    python train_eval.py
    python make_charts.py   # numbers are typed in from our run

`train_eval.py` is a tidied version of the notebook cells we ran. Library versions are not pinned.
