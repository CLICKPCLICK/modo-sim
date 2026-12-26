# Fidelity Protocol 1.1 (draft)

**Status: draft, not adopted.** Protocol 1.0 ([protocol.md](protocol.md)) stays the default and the only protocol for
leaderboard entries. This page proposes what Protocol 1.1 would change, the evidence each change needs before it is
adopted, and how 1.0 results stay valid. `--protocol 1.1` exists so the proposal can be run and checked; its results
record `protocol_version: "1.1-draft"` and are refused by the submission check.

## Proposed changes

| # | Change | In `--protocol 1.1` now | Evidence needed before adoption | Status |
| --- | --- | --- | --- | --- |
| 1 | **Velocity channel.** Inside the world model the policy gets the pusher's velocity from the known position controller and the block's velocity by finite difference (`--velocity controller`), instead of finite differences for both. The physics oracle is then a fairer ceiling for pose-predicting models. | yes (fixed; any other `--velocity` is refused) | The full-pool runs on the headline models: Kaggle runs 91a-91d against finite differences on the same start states (runs 79b, 79d, 79e, 83d, repeated on cached physics by 92a and 92b), with paired intervals in `research/results/analysis/velocity_channel_comparison.json`. | Results are in. They show a gain for the oracle and none for the world models (see `research/results/README.md`, the run 91 entry). Whether that is reason enough to change the standard channel is the open decision below. |
| 2 | **Core pool first.** Every summary leads with the core metrics (without `random` and `hold`) and their start-state intervals; the all-policy metrics follow as a diagnostic. | already computed in 1.0 (`summary.core`, `summary.core.ci95`) | None: a reporting rule. | Ready |
| 3 | **Physics-episode equivalent.** `summary.core.physics_episode_equivalent` is reported with every result, censored (`pee_lower_bound`) when the curve does not cross. | already computed in 1.0, with its interval | Its interval (issue #233), so a single number is not read as more precise than it is. | Done: `pee_ci95` (start states resampled, a bound beyond half the start states left open) and `crossing_probability` are in 1.0 summaries. Ready |
| 4 | **Verdict ceiling.** The physics flip rate (how often physics itself changes an episode's verdict under the noise the policies already have) is reported next to the verdict kappa, so a model's kappa is read against what physics allows. | no | The implementation (issue #236) and its value on the mixed pool. | Implementation done (#236, merged as #313): `benchmarks/chaos_merge.py` gives the agreement and kappa ceilings from the chaos-map parts. Its value on the mixed pool comes with the chaos-map run, which is not committed yet. |
| 5 | **Verdict intervals.** Kappa, false-fail and false-pass rates with intervals clustered by start state. | already in 1.0 summaries where computed | None: a reporting rule. | Ready |

Changes 2, 3 and 5 do not change any rollout or score; they decide what a 1.1 result must show. Only change 1 changes
what the policy observes, so it is the only one the `--protocol 1.1` switch turns on today.

## Open decisions for the maintainer

1. **Adopt change 1 or not.** The controller channel removes a known error in the policy's observation (the oracle
   pilot and the full-pool oracle run both move towards physics), but the headline world models' verdicts do not
   improve with it. Options: (a) adopt it as the standard channel because the observation is closer to physics, and
   report world models against the controller-velocity oracle; (b) keep finite differences as standard and report the
   controller channel as a required ablation; (c) drop it from 1.1.
2. **Wait for #233 and #236** or adopt 1.1 without changes 3 and 4 and add them in 1.2.
3. **Name.** Keep `1.1-draft` as the recorded version until the decision; the accepted version would record `1.1`.

## Migration rule

- Protocol 1.0 is frozen. `--protocol 1.0` (the default) gives byte-identical results before and after this change;
  stored 1.0 results stay valid and keep their label.
- A 1.1 result is compared only with 1.1 results. Leaderboard tables would show the protocol of every row, and 1.0 rows
  are never mixed into a 1.1 table.
- Physics rollouts are the same in 1.0 and 1.1 (the same delta commands and hand-over), so the `--gt-cache` of a 1.0
  run can be reused by a 1.1 run of the same policies and start states; only the imagined side differs.
- The test start states are opened for 1.1 only after the decision, under `--split test --log-test-use`, as for 1.0.

## Running the draft

```bash
modo-eval --world-model oracle --track mixed --protocol 1.1        # the oracle under the draft channel
python benchmarks/fidelity.py --world-model kit/world_model/wm.pt --protocol 1.1 --expert-eps 0 0.25 0.5 --seeds 30
```

The summary of such a run has `protocol: "1.1"`, `protocol_version: "1.1-draft"` and `velocity: "controller"`, and the
world model's name ends in `+controller_velocity`.
