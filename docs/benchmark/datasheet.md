# Benchmark datasheet

A datasheet for the Modo Fidelity Benchmark, following the questions of "Datasheets for Datasets" (Gebru et
al., 2021) and of benchmark cards. Each answer links the file that holds it; when this page and that file
disagree, the file is right. Scores are not repeated here: they are on the [leaderboard](https://github.com/CLICKPCLICK/modo-sim/blob/main/benchmarks/LEADERBOARD.md)
and in the result files of [`research/results/`](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/results/README.md).

## Purpose

**Why was the benchmark made?** To measure whether a learned world model ranks robot policies the way physics
does, and whether it calls single episodes pass or fail as physics does. Every policy of a fixed pool runs from
the same start states once in MuJoCo and once closed loop inside the world model, and the two sets of scores are
compared ([index](index.md), [scope](scope.md)).

**What question does it answer, and which not?** It answers: for a fixed MuJoCo scene, task, policy pool,
start-state distribution, horizon, hand-over protocol and policy observation channel, how closely does a world
model keep the policy ranking and the single-episode calls of that simulator? It does not answer whether the
model ranks policies like a real robot ([scope: the simulator is the reference](scope.md#the-simulator-is-the-reference-not-reality)).

**Who made it?** Priyanshu Yadav ([`CITATION.cff`](https://github.com/CLICKPCLICK/modo-sim/blob/main/CITATION.cff)).

## Task and physics definition

| Item | Definition | Source |
| --- | --- | --- |
| Leaderboard task | `ModoPushT-v0`: push a T-shaped block onto a target pose with a planar pusher | [`docs/tasks.md`](../tasks.md) |
| Other tasks in the protocol | `ModoPushL-v0`, `ModoPushTPosts-v0`, `ModoPushU-v0`, `ModoPushTContact-v0`, `ModoPushTGoal-v0`; `ModoArmPushT-v0` is experimental | [Protocol 1.0](protocol.md), [`modo_sim/cli.py`](https://github.com/CLICKPCLICK/modo-sim/blob/main/modo_sim/cli.py) (`ENV_IDS`) |
| Scene | `modo_sim/physics/assets/push_t.xml`, hand-set masses, friction and servo gains | [scope](scope.md#the-simulator-is-the-reference-not-reality) |
| Simulator | MuJoCo 4.2.0, pinned by the `bench` extra; a golden-physics test in CI fails if outcomes change | [Protocol 1.0](protocol.md), [`pyproject.toml`](https://github.com/CLICKPCLICK/modo-sim/blob/main/pyproject.toml), [`tests/test_golden_physics.py`](https://github.com/CLICKPCLICK/modo-sim/blob/main/tests/test_golden_physics.py) |
| Control step | 20 ms (10 physics steps of 2 ms) | [Protocol 1.0](protocol.md) |
| Action | a delta of the pusher target, up to 2 cm in x and y per step | [Protocol 1.0](protocol.md) |
| Policy observation | the 11-D state: pusher position and velocity, block position, yaw as cos and sin, block velocity and yaw rate | [`docs/tasks.md`](../tasks.md) |
| Episode | 150 steps (3 s) by default; the experimental `mixed-long` track uses 300 | [Protocol 1.0](protocol.md) |
| Score | final coverage: the share of the target covered by the block at the last step | [Protocol 1.0](protocol.md), [metrics](metrics.md) |
| Episode pass | final coverage at least 0.95, the environment's success rule | [Protocol 1.0](protocol.md) |
| Hand-over | the world model gets the first `K` real frames and the actions between them; the policy is not restarted and is shown the states it saw in physics | [Protocol 1.0](protocol.md#one-episode-step-by-step) |
| World-model interface | `reset(frames, actions)` and `step(action)` returning the 6-number pose; only declared privileged references see true states | [`modo_sim/bench/world_model_api.py`](https://github.com/CLICKPCLICK/modo-sim/blob/main/modo_sim/bench/world_model_api.py) |

## Policy pools and families

**What are the instances?** One instance is an episode: one policy from one start state, run in physics and in
the world model. A result holds every episode's final coverage on both sides, so every summary number can be
recomputed ([Protocol 1.0: what a result file holds](protocol.md#what-a-result-file-holds)).

**Which policies?** The tracks are defined in [`modo_sim/cli.py`](https://github.com/CLICKPCLICK/modo-sim/blob/main/modo_sim/cli.py) (`TRACKS` and the per-task track tables):

| Family | Policy names | Where it comes from |
| --- | --- | --- |
| Diffusion Policy | `dp_pusht_state_step*`: checkpoints taken every 10k training steps on `ModoPushT-v0` expert demonstrations | [`clickpclick/modo-fidelity-kit`](https://huggingface.co/clickpclick/modo-fidelity-kit), card in [`cards/modo-fidelity-kit.md`](https://github.com/CLICKPCLICK/modo-sim/blob/main/cards/modo-fidelity-kit.md) |
| Scripted planner | `expert_eps*`: the scripted expert with action noise | [`modo_sim/experts.py`](https://github.com/CLICKPCLICK/modo-sim/blob/main/modo_sim/experts.py), [`modo_sim/bench/policies.py`](https://github.com/CLICKPCLICK/modo-sim/blob/main/modo_sim/bench/policies.py) |
| Scheduled-noise planner, shooting MPC | `sched_*`, `mpc_*` (`mixed-large` track) | [`modo_sim/bench/extra_policies.py`](https://github.com/CLICKPCLICK/modo-sim/blob/main/modo_sim/bench/extra_policies.py) |
| Held-out planners | `cem_eps*`, `chase_eps*` (`heldout` track), in no world model's training data | [`modo_sim/policies/heldout.py`](https://github.com/CLICKPCLICK/modo-sim/blob/main/modo_sim/policies/heldout.py) |
| Behaviour cloning | `bc_epochs*` (Push-U track), `gbc_epochs*` (random-goal track), built on the user's machine | [`modo_sim/cli.py`](https://github.com/CLICKPCLICK/modo-sim/blob/main/modo_sim/cli.py) (`PUSHU_TRACKS`, `GOAL_TRACKS`) |
| Anchors | `random`, `hold`: in every track; "core" metrics leave them out | [Protocol 1.0](protocol.md), [metrics](metrics.md#what-to-report-first) |

| Track | Policies | Start states | Leaderboard |
| --- | --- | --- | --- |
| `quick` | 3 Diffusion Policy checkpoints, `random`, `hold` | 5 | no (smoke test) |
| `mixed` | 5 Diffusion Policy checkpoints, the planner at noise 0, 0.25, 0.5, `random`, `hold` | 30 | yes |
| `gpu` | 10 Diffusion Policy checkpoints, `random`, `hold` | 50 | yes |
| `mixed-large` | 20 policies in four families | 30 | no |
| `heldout` | `mixed` plus the CEM planner and the chase rule | 30 | no |
| `mixed-long` [EXPERIMENTAL] | the `mixed` pool on 300-step episodes | 40 | no |

The leaderboard's Protocol 1.0 table uses the `mixed` pool on 80 dev start states ([`benchmarks/LEADERBOARD.md`](https://github.com/CLICKPCLICK/modo-sim/blob/main/benchmarks/LEADERBOARD.md)).
Other tasks get planner pools from `PLANNER_TRACKS` in the same file.

**Is the pool representative?** No claim is made beyond the families listed: the headline pool has eight
non-trivial policies from two families ([scope: the policy pool is small](scope.md#the-policy-pool-is-small)).

## Start-state splits

| Split | Start-state seeds | Use | Source |
| --- | --- | --- | --- |
| Dev | 200000-599999 (tracks start at 200000) | tuning, pilots and leaderboard submissions | [`modo_sim/bench/splits.py`](https://github.com/CLICKPCLICK/modo-sim/blob/main/modo_sim/bench/splits.py) |
| Out of distribution | from 600000 | separate split | [`modo_sim/bench/splits.py`](https://github.com/CLICKPCLICK/modo-sim/blob/main/modo_sim/bench/splits.py) |
| Locked test | 900000-999999 | paper runs only | [`modo_sim/bench/splits.py`](https://github.com/CLICKPCLICK/modo-sim/blob/main/modo_sim/bench/splits.py), [Protocol 1.0](protocol.md) |

**How is test use controlled?** The test seeds are refused unless `--split test --log-test-use "<reason>"`
appended a line to [`research/results/TEST_SEED_LOG.md`](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/results/TEST_SEED_LOG.md)
in the same process; this holds for the scripts and the Python API. `MODO_ALLOW_TEST_SEEDS=1` lifts the lock for
unit tests only, and such results are labelled `split: "unlocked-test"` and are never official. Every result
records `summary.split` ([`modo_sim/bench/splits.py`](https://github.com/CLICKPCLICK/modo-sim/blob/main/modo_sim/bench/splits.py), [scope](scope.md#the-locked-test-start-states)).

**Was anything tuned on the test states?** Tuning choices made before the split existed were made on the dev
states from 200000; the log shows every later opening ([scope](scope.md#the-locked-test-start-states)).

## Metrics and what each supports

All formulas are on [Metric definitions](metrics.md); the code is the definition, and
[`tests/test_metric_definitions.py`](https://github.com/CLICKPCLICK/modo-sim/blob/main/tests/test_metric_definitions.py) recomputes each one independently.

| Metric | Supports | Does not support |
| --- | --- | --- |
| Spearman, Kendall tau-b, pairwise agreement (`summary`, `summary.core`) | choosing between policies by their mean score | judging single episodes |
| MMRV | how costly the model's rank swaps are in true score | a per-episode claim |
| Core metrics (`random` and `hold` left out) | the ranking claim to quote first | comparing pools of different difficulty directly |
| Episode verdicts (`summary.verdicts`: agreement, Cohen's kappa, false-pass and false-fail rates) | whether imagined pass/fail calls match physics episode by episode | certifying one imagined rollout when kappa is low (`modo-eval` warns below 0.6) |
| Replay error | open-loop prediction drift on a policy's own actions | closed-loop ranking |
| `summary.ci95` and verdict intervals | start-state noise | variation between world-model training seeds ([`benchmarks/seed_bootstrap.py`](https://github.com/CLICKPCLICK/modo-sim/blob/main/benchmarks/seed_bootstrap.py)) |
| `summary.pool_difficulty` | comparing ranking scores across pools | |

Sources: [metrics](metrics.md), [scope: ranking fidelity is not episode certification](scope.md#ranking-fidelity-is-not-episode-certification).

**Reference bounds.** The physics oracle (`--world-model oracle`) is the upper reference and the frozen world
(`--world-model frozen`) the lower one ([index](index.md)).

## Known limits

Stated on [What the benchmark shows](scope.md):

- MuJoCo is the reference, not reality, and single-episode outcomes near the pass line depend on small physical details.
- Ranking fidelity is not episode certification.
- Pixel or latent models need a pose reader, and their score includes its error.
- The velocity channel the policies observe changes the verdicts.
- The policy pool is small.
- The real Push-T track is a dynamics check, not a policy-ranking test.

## Licences and provenance

Modo's code, scenes and datasets are Apache-2.0 ([`LICENSE`](https://github.com/CLICKPCLICK/modo-sim/blob/main/LICENSE), [`NOTICE`](https://github.com/CLICKPCLICK/modo-sim/blob/main/NOTICE)).
Every outside dataset, pretrained model and code base, with its licence as the source states it and what Modo
stores or redistributes, is in [`DATA_PROVENANCE.md`](https://github.com/CLICKPCLICK/modo-sim/blob/main/DATA_PROVENANCE.md);
[`tests/test_provenance.py`](https://github.com/CLICKPCLICK/modo-sim/blob/main/tests/test_provenance.py) fails if a script uses an outside source that is not listed there.
The Hugging Face artefacts have cards in [`cards/`](https://github.com/CLICKPCLICK/modo-sim/tree/main/cards).

## Maintenance and versioning

**Who maintains it, and how are problems reported?** The repository's issues and pull requests
([`CONTRIBUTING.md`](https://github.com/CLICKPCLICK/modo-sim/blob/main/CONTRIBUTING.md)); security problems privately
([`SECURITY.md`](https://github.com/CLICKPCLICK/modo-sim/blob/main/SECURITY.md)).

**How are results kept comparable?** By protocol version. Results from different protocols are not comparable;
Protocol 1.0 is the default and every result records `protocol_version` ([Protocol 1.0: versions](protocol.md#versions)).
Each result also records `git_commit`, `modo_version`, the MuJoCo version and the split, so a stored result is
reproduced with the commit it names ([scope](scope.md#which-commit-made-a-result)).

**How are stored results checked?** [`research/results/registry.json`](https://github.com/CLICKPCLICK/modo-sim/blob/main/research/results/registry.json)
lists every result file with its run, protocol and status; [`scripts/validate_results.py`](https://github.com/CLICKPCLICK/modo-sim/blob/main/scripts/validate_results.py)
checks them in the tests; `modo-eval verify RESULT.json` recomputes a file's summary from its per-start-state data
([`modo_sim/bench/verify.py`](https://github.com/CLICKPCLICK/modo-sim/blob/main/modo_sim/bench/verify.py)).
Physics rollouts are cached per policy, scene, modo-sim version and MuJoCo version, so a change to any of them
gives new rollouts ([Protocol 1.0](protocol.md#versions)).

**How are new results added?** Leaderboard entries arrive as pull requests to `benchmarks/submissions/`, checked
by [`scripts/check_submission.py`](https://github.com/CLICKPCLICK/modo-sim/blob/main/scripts/check_submission.py) against their track
([`benchmarks/LEADERBOARD.md`](https://github.com/CLICKPCLICK/modo-sim/blob/main/benchmarks/LEADERBOARD.md#how-to-submit)).
Releases and their changes are in the [changelog](../changelog.md).

## How to cite

Use [`CITATION.cff`](https://github.com/CLICKPCLICK/modo-sim/blob/main/CITATION.cff) (GitHub's "Cite this repository")
or the BibTeX on [Cite and license](../cite.md); the concept DOI
[10.5281/zenodo.24980992](https://doi.org/10.5281/zenodo.24980992) points to the latest version.
