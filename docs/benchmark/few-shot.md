# Few-shot adaptation to a new policy

A world model's bias on a policy comes from data it never saw. `benchmarks/few_shot_adaptation.py` (issue #470) measures how many episodes of a held-out policy remove it: the small CPU state ensemble is fine-tuned from a base checkpoint on its own training data plus the first 0, 5, 20 and 50 episodes of the held-out policy, and each fine-tuned model is scored on that policy with Fidelity Protocol 1.0 on the dev start states.

```
python training/train_ensemble_dynamics.py --data data/pusht_random --out runs/ens/ensemble.pt
python benchmarks/few_shot_adaptation.py --base-ckpt runs/ens/ensemble.pt --base-data data/pusht_random \
    --policy chase:0 --shots 0 5 20 50 --seeds 30 --out-dir runs/few_shot
```

- `k = 0` is the control: the same fine-tuning steps on the base data only, so extra training alone is not mistaken for adaptation.
- The fine-tuning episodes are collected in physics from training seeds (`--collect-first-seed`, 100000 by default). Seeds that would reach the dev start states (200000 and above) are refused, so no scored start state is seen in fine-tuning.
- Reported per `k`: the policy's Cohen's kappa, false-fail and false-pass rates and mean coverage gap, each with a 95% bootstrap interval over start states (`few_shot_adaptation.json` in `--out-dir`). Kappa is `null` when physics or the model never passes.
- Collected episodes, fine-tuned checkpoints and Fidelity results are kept in `--out-dir` and reused when the command runs again, so an interrupted study resumes.

## Results (runs 107a, 108a, 109a and 112c)

Small CPU state ensemble, base data `pusht_random` chunks 0-1, 1000 fine-tuning steps per `k`, 30 dev start
states, Protocol 1.0. Result files: `research/results/push_t/few_shot_*_summary_30seeds_kaggle_run*.json`.

| Held-out policy (run) | Physics pass rate | Mean coverage gap at k = 0 / 5 / 20 / 50 | Kappa at every k |
| --- | --- | --- | --- |
| chase, noise 0 (107a) | 0.0 | −0.055 / −0.037 / −0.055 / −0.053 | undefined (no passes) |
| scripted planner, noise 0 (108a) | 0.5 | −0.610 / −0.621 / −0.649 / −0.647 | 0.0 (false-fail rate 1.0) |
| CEM planner, noise 0 (109a) | 0.0 | −0.043 / −0.084 / −0.081 / −0.070 | undefined (no passes) |
| scripted planner, noise 0.25 (112c) | 0.2 | −0.575 / −0.577 / −0.591 / −0.582 | 0.0 (false-fail rate 1.0) |

Up to 50 episodes of the held-out policy do not remove its bias in this model. On the scripted planner the model
under-predicts final coverage by about 0.6 at every `k` and never predicts a pass, so every physics pass is a
false fail. The model is the small ensemble trained on random play only; whether a stronger base model adapts
from a few episodes is not tested here.
