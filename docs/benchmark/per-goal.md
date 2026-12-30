# Per-goal fidelity on the goal track

On `ModoPushTGoal-v0` every start state draws its own target pose, so a world model can be right for easy goals
and wrong for hard ones. A single kappa over all episodes hides this. `modo_sim.bench.goal_fidelity` breaks a
goal-track result down by goal.

```bash
modo-eval --world-model wm.pt --track goal --seeds 30 --out goal_result.json
python -m modo_sim.bench.goal_fidelity goal_result.json --top 10 --out per_goal.json
```

The goal of each start state is recovered by resetting the task with that seed, so the result file itself is not
changed. The report has:

- **per goal:** verdict agreement over the pool's policies, the model's false passes and false fails, and the
  ranking Spearman over policies (NaN when physics or the model gives every policy the same score, which is common
  for very easy or very hard goals);
- **per goal group:** goals below and above the median of goal distance from the table centre, absolute goal yaw and
  start distance to the goal, with mean agreement, pass-rate bias (model minus physics) and mean Spearman, each with
  a 95% bootstrap interval over the goals in the group;
- **worst goals:** the goals with the lowest verdict agreement, with their goal pose and start distance.

Limits: with the goal track's 9 policies (random and hold included), one goal's agreement moves in steps of 1/9 and its Spearman is noisy, so
read single goals as pointers to inspect, and the groups for conclusions. No goal-track result is committed yet;
the full run is done separately.
