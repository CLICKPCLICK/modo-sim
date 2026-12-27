# What the benchmark shows, and what it does not

Modo measures one thing: given a fixed MuJoCo scene, task version, policy pool, start-state distribution,
horizon, hand-over protocol and policy observation channel, **how closely does a learned world model
preserve the policy ranking and the single-episode pass/fail calls that MuJoCo gives?** This page states the
limits of that claim, so a result is not read as more than it is.

The [benchmark datasheet](datasheet.md) collects the task, policy pools, start-state splits, metrics,
licences and versioning in one place, with a link to the file that holds each.

## The simulator is the reference, not reality

MuJoCo gives the exact answer for the scene as modelled. It is not an exact model of real contact. The
Push-T scene (`modo_sim/physics/assets/push_t.xml`) is a planar pushing task with hand-set parameters:

| Parameter | Value |
| --- | --- |
| Physics time step | 2 ms (`opt.timestep`); one control step is 20 ms (10 physics steps) |
| Integrator, friction cone, solver iterations | implicit-fast, pyramidal, 100 |
| T block | 0.439 kg; planar joints (x, y slide, yaw hinge); joint damping 4.0 (slides), 0.04 (yaw) |
| Pusher | 0.085 kg cylinder (0.0848 kg compiled, including its 1.2 cm cap); position servo with gain 800 N/m per axis; joint damping 8.0 |
| Sliding friction | block 0.3, pusher 0.2, table and rails 1.0 (MuJoCo combines a contact pair by the larger value) |
| Table and workspace | tabletop 90 x 90 cm; rails leave a 68 x 68 cm arena; the pusher travels 63 x 63 cm (joint range ±0.315 m) |

A world model that scores well here ranks policies like *this simulator*. Whether the same model ranks
policies like a real robot is a different question that Modo does not answer yet (see below).

How much the reference itself depends on these choices is measured, not assumed:

- `benchmarks/contact_sensitivity.py`: friction scaled by 0.5 to 1.5, contact time constant and impedance,
  elliptic instead of pyramidal cone, 10 and 50 solver iterations; change in success rate and final block
  pose for the scripted planner and a random policy.
- `benchmarks/timestep_convergence.py`: the same rollouts with smaller time steps.

On the first 20 dev start states (`research/results/analysis/contact_sensitivity_planner_random_20seeds_local.json`
and `timestep_convergence_planner_random_20seeds_local.json`, MuJoCo 4.2.0, CPU) the planner's success
rate of 0.60 is unchanged by the solver iteration count and changes by at most 0.05 with contact impedance,
but it falls to 0.30-0.50 when friction is scaled by 0.5 to 1.5, to 0.20 and 0.10 when the contact time
constant is halved or doubled, and rises to 0.70 with an elliptic cone; mean final block pose moves by
0.2 to 0.9 cm. Halving or quartering the time step keeps 70% of the 40 episode outcomes (planner and
random policy) and moves the final block by 1.2 and 1.9 cm on average; the 2 ms step is therefore not
converged at the level of single episodes. Both results agree with the chaos map in "Ranking fidelity is
not episode certification": Push-T outcomes near the success line are decided by small physical details.
The benchmark therefore fixes one physics definition (the XML above, MuJoCo 4.2.0, a golden-physics test
in CI) as its reference, and its claims are about agreement with that definition. Whether policy *rankings*
survive these changes is measured by the failure-boundary runs below, not by these two files.
- The failure-boundary runs (`research/results/README.md`, runs 85b-86e) change block mass and joint friction
  and ask whether physics and the world models order policies the same way under the change.

## Ranking fidelity is not episode certification

On the 80 locked test start states the best world models rank the 10-policy pool with Spearman 0.92 to 0.93
(0.83 to 0.86 on the 8-policy core pool without `random` and `hold`), but agree with physics on single
pass/fail episodes with Cohen's kappa 0.18 to 0.28, and miss 61% to 70% of the episodes that succeed in
physics (runs 88b-88d). Modo currently supports **choosing between policies by their mean score**, not
deciding whether one imagined rollout passes. `modo-eval` prints a warning whenever kappa is below 0.6.

Part of this gap is a floor that no evaluator can beat. When the T block is moved by at most 0.5 mm and
turned by at most 0.1 degrees, eight copies of the same scripted-planner episode end with different
success in 15 of the first 30 dev start states (runs 89n and 89o, `benchmarks/chaos_map.py`), although
final coverage moves by only 0.04 to 0.06 on average. Such episodes sit on the pass/fail line, so a single
verdict there is decided by sub-millimetre detail that no camera or world model resolves. Mean scores over
many episodes are not affected in the same way, which is one reason ranking is much more reliable than
single-episode verdicts.

## Which world models it can score

The protocol needs a model that, after seeing context frames and actions, predicts the six-number planar pose
(pusher x, y, block x, y, cos and sin of yaw) step by step (`modo_sim/bench/world_model_api.py`). A pose-
predicting model fits directly. A pixel or latent video model needs a pose reader (a learned probe, a tracker
or the standard pose reader in `modo_sim/bench/pose_reader.py`), and its score then includes the reader's
errors. Results are therefore grouped as:

| Group | Examples | How to read the score |
| --- | --- | --- |
| Privileged references | physics oracle (true or estimated velocities), frozen world | Upper and lower bounds of the protocol |
| Native-pose models | World Model v0, ensembles, hybrid residual physics | Dynamics error and velocity estimation |
| Probed video or latent models | DINO-WM, LeWM, V-JEPA 2-AC adapters | Dynamics plus the readout's error; say which readout was used |

The DINO-WM and JEPA-WM numbers reported in their own pymunk Push-T are not comparable with the MuJoCo tracks.

## The observation channel matters

Policies receive velocities, which a pose-predicting model does not give directly. How they are estimated
changes the physics oracle's verdicts a lot: with true simulator velocities it agrees with physics at kappa
0.95 on the mixed pool, with one-step finite differences at 0.40 (runs 79a and 79b, 80 start states). Taking
the pusher's velocity from the known position controller (runs 91a-91d) lifts the oracle only to 0.49 on the
full pool (from 0.41 on the same physics episodes, run 92a), and shows no gain for the learned world models:
their kappa goes from 0.27, 0.21 and 0.20 to 0.27, 0.16 and 0.11 (`research/results/analysis/velocity_channel_comparison.json`;
every pair shares its physics episodes). These are point estimates: every paired 95% interval of the change
includes zero (oracle +0.08 [-0.02, 0.19]; world models +0.01 [-0.10, 0.11], -0.05 [-0.16, 0.08], -0.09
[-0.19, 0.01]). The data are consistent with the world models' weak single-episode verdicts coming mainly from
their dynamics rather than from the pusher-velocity estimate, but they do not establish it. Part of the
oracle's own gap remains in the block's finite-difference velocity.

The finite-difference error is mostly lag, not noise: measured in physics on training seeds, it correlates
with the change of the true velocity over the step at -0.92 for the block's velocity and -0.85 for its yaw
rate (`modo_sim/bench/fd_velocity_error.json`, `benchmarks/fd_velocity_error.py`). The diagnostic world
model `oracle-noisy-velocity` gives the policies the true velocities plus white noise of the same size, so
its verdicts separate the size of the error from its form. On the same 80 dev start states (Kaggle run 93c, `push_t/fidelity_oracle_noisy_velocity_mixed_80seeds_p10_kaggle_run93c.json`) the noisy-velocity oracle reaches verdict kappa 0.36 with false-fail rate 0.64, against 0.41 and 0.59 for the finite-difference oracle (run 92a); core Spearman is 0.93 for both. Noise of the finite-difference error's size costs the verdicts about as much as the lag itself, so on this evidence the size of the velocity error, not its form, drives the loss (point estimates from one run each; no interval for the difference is computed here). Diffusion Policies that observe only
poses (issue #240) are the other half of this test.

## The policy pool is small

The headline pool has five Diffusion Policy checkpoints, the scripted planner at three noise levels, `random`
and `hold`: eight non-trivial policies from two families. A model that ranks this pool well may not rank
PPO, behaviour-cloning or LeRobot policies well. Further families (BC pool #120, PPO #25, goal-conditioned
#121, LeRobot policies) are being added.

The 20-policy `mixed-large` track adds two planner families: the planner with scheduled noise (four
schedules) and shooting MPC (four budgets), next to six Diffusion Policy checkpoints and the planner at four
noise levels (runs 89h-89j, 30 dev start states). Leaving out any one family changes Spearman little: 0.96
to 1.00 for the kit's small world model, 0.99 for the large mix-20 world model, against a pool value of
0.98 and 0.99 (`research/results/analysis/family_holdout_mixed_large_run89{h,i,j}.json`,
`benchmarks/family_holdout.py`, start-state bootstrap). The families are biased differently, though: the
large world model under-predicts shooting MPC by 0.09 coverage on average and Diffusion Policy by less than
0.01, and the kit's model under-predicts all planner families by about 0.10. All four families are still
scripted or imitation policies of one task; learned RL and BC pools are not yet in.

## Real data is a dynamics check, not a policy-ranking test

The real Push-T track replays held-out public real episodes open loop from real context frames and actions,
and compares predicted block motion (fitted physics 0.50 cm after 1 s, World Model v0 3.0 cm; run 62). It does
not test whether a world model ranks real robot policies, or predicts closed-loop real success. That needs a
paired real-robot study with several policy families, which Modo does not have yet.

## The locked test start states

Start states 900000-999999 are opened only with `--split test --log-test-use "<reason>"`; every opening is
appended to `research/results/TEST_SEED_LOG.md`, and any other request for them is refused by the code.
Tuning choices made before the split existed (data mix, model size, thresholds) were made on the dev start
states from 200000, and the log shows how often the test states were opened since.

## Which commit made a result

Every result file records `git_commit`, `modo_version`, `mujoco_version` and (since this version)
`split`. The locked-test results of runs 88b-88d were made with modo-sim 0.8.1 at commit `ca666eb`; later
code changes (protocol, cache, metrics) may change numbers in the last digits, so reproduce a stored result
with the commit it names, not with the current `main`.

## How it relates to other work

World models have been used to evaluate robot policies before: WorldEval (Li et al., 2025,
[arXiv:2505.19017](https://arxiv.org/abs/2505.19017)) and WorldGym (Quevedo et al., 2025,
[arXiv:2506.00613](https://arxiv.org/abs/2506.00613)) rank real robot policies with video world models and
compare with real evaluations; SIMPLER (Li et al., CoRL 2024, PMLR 270,
[proceedings](https://proceedings.mlr.press/v270/li25c.html)) does the same with physics simulators and
introduced MMRV, which Modo uses. Modo's contribution is narrower and complementary: a controlled setting
where the exact answer is known, so the parts of an evaluator's error (dynamics, observation channel,
readout, ranking metric, single-episode calls) can be separated and measured.
