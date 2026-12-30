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

The full study has not been run yet; this page will link its result file when it is.
