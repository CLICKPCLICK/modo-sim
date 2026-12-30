# Policy-family held-out evaluation across BC and PPO pools

The headline pool has learned policies from one family (Diffusion Policy checkpoints) plus the scripted planner.
Issue #377 asks whether rankings carry over to independently trained learned families. `benchmarks/family_crossrank.py`
answers this from committed dev-split results that already score behaviour cloning (BC) and PPO policies.

## Design (fixed before the numbers)

- Families by policy name: Diffusion Policy (`dp_`), scripted planner (`expert_`), behaviour cloning (`bc_`), PPO
  (`ppo_`). Random and hold are references and are never held out.
- For each world model and each family F with at least two policies:
  - **within-family Spearman:** F's own policies ranked by the world model against physics (needs 3 or more);
  - **cross-family pair agreement:** over every pair of one policy in F and one non-reference policy outside F whose
    physics scores differ, the share the world model orders like physics. This is the leave-one-family-out test;
  - **Spearman without F / with F:** the non-reference pool without F, then with F added back;
  - **family kappa:** verdict agreement on F's episodes alone.
- Intervals: 95% start-state bootstrap intervals in brackets. For the large model (three training seeds) the
  bracket is the range over seeds, and the value is their mean.

## Results

<!-- family-crossrank -->
**PPO pool (run 96a)**

| World model | Held-out family | Policies | Within-family Spearman | Cross-family pair agreement | Spearman without / with | Family kappa |
| --- | --- | --- | --- | --- | --- | --- |
| physics oracle | Diffusion Policy | 5 | 0.90 | 0.97 [0.93, 1.00] | 0.98 / 0.98 | -0.02 [-0.12, 0.16] |
| physics oracle | PPO | 5 | 0.90 | 1.00 [1.00, 1.00] | 0.95 / 0.98 | – |
| physics oracle | scripted planner | 3 | 1.00 | 0.97 [0.90, 1.00] | 0.98 / 0.98 | 0.65 [0.45, 0.84] |
| kit model | Diffusion Policy | 5 | 1.00 | 0.93 [0.88, 0.95] | 0.93 / 0.95 | -0.06 [-0.11, -0.01] |
| kit model | PPO | 5 | 0.70 | 1.00 [1.00, 1.00] | 0.86 / 0.95 | – |
| kit model | scripted planner | 3 | 1.00 | 0.90 [0.83, 0.93] | 0.96 / 0.95 | 0.07 [-0.00, 0.20] |

**BC pool (runs 100a, 102f)**

| World model | Held-out family | Policies | Within-family Spearman | Cross-family pair agreement | Spearman without / with | Family kappa |
| --- | --- | --- | --- | --- | --- | --- |
| physics oracle | behaviour cloning | 6 | 0.94 | 0.92 [0.83, 1.00] | – / 0.95 | 0.00 [0.00, 0.00] |
| physics oracle | scripted planner | 2 | – | 0.92 [0.83, 1.00] | 0.94 / 0.95 | 0.71 [0.49, 0.89] |
| kit model | behaviour cloning | 6 | 0.94 | 1.00 [0.83, 1.00] | – / 0.98 | 0.00 [0.00, 0.00] |
| kit model | scripted planner | 2 | – | 1.00 [0.83, 1.00] | 0.94 / 0.98 | 0.09 [-0.00, 0.27] |
| large model, seeds 0-2 | behaviour cloning | 6 | 0.94 | 0.92 [0.92, 0.92] | – / 0.94 | 0.00 [0.00, 0.00] |
| large model, seeds 0-2 | scripted planner | 2 | – | 0.92 [0.92, 0.92] | 0.94 / 0.94 | 0.40 [0.36, 0.44] |
<!-- /family-crossrank -->

Read with care:

- Held-out families are placed well among the others: cross-family pair agreement is 0.90 to 1.00 for every world
  model here. The ranking carries over between families on these pools.
- Kappa says little for the learned families: no PPO episode passes in physics, so kappa is undefined (–), and only
  2 of 180 BC episodes pass, so a model that fails them all gets kappa 0. These families test ranking, not verdicts.
- The kit model misjudges the Diffusion Policy family's verdicts (kappa −0.06), while ranking it well.
- These pools are small (2 to 6 policies per family) and dev-split only. A LeRobot family is not included: no
  committed result scores one yet. Until it is, keep the current scope wording.

To rebuild: `python benchmarks/family_crossrank.py` (`--check` to verify).
