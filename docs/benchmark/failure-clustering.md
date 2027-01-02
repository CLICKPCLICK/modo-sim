# Start states that fool every world model

Some start states are hard for every learned world model at once. `benchmarks/failure_clustering.py` (issue #436) reads the committed results of the Push-T mixed pool on the 80 dev start states (Protocol 1.0), keeps the learned world models, and asks for each start state how often their pass/fail verdicts differ from physics and for which policies every model is wrong. Each start state is described by its initial scene (rebuilt from its seed), the start states are grouped into three clusters, and the first frames of the six hardest are drawn below.

```
python benchmarks/failure_clustering.py          # writes the JSON, the table below and the image
python benchmarks/failure_clustering.py --check  # fails if the JSON or the table is out of date
```

<!-- failure-clustering -->
38 learned world models, 80 start states, 10 policies. Mean verdict error rate per start state: 0.16. (policy, start state) pairs that every model gets wrong: 4 of 800.

| Cluster | Start states | Error rate | True pass rate | Fooled-all pairs | T to goal (cm) | T angle error (deg) | pusher to T (cm) | initial coverage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 36 | 0.16 | 0.12 | 1 | 14.01 | 69.11 | 29.18 | 0.08 |
| 1 | 20 | 0.16 | 0.12 | 1 | 6.55 | 115.09 | 21.60 | 0.31 |
| 2 | 24 | 0.15 | 0.12 | 2 | 13.83 | 76.77 | 24.77 | 0.05 |

Rank correlation of each start-state feature with the error rate: t_goal_distance_cm -0.17, t_angle_error_deg -0.48, t_x_cm +0.09, t_y_cm -0.02, pusher_t_distance_cm -0.20, initial_coverage +0.15; with the start state's true pass rate: +0.94. Most verdict errors are false fails, so start states where physics succeeds more often have more errors to make.

Policies with the most fooled-all pairs: expert_eps0.25 2, expert_eps0 1, expert_eps0.5 1.

Hardest start states (seeds): 200041, 200015, 200050, 200046, 200033, 200068.
<!-- /failure-clustering -->

![Start states with the highest verdict disagreement between world models and physics.](../assets/failure_clustering_hardest.png)

Limits: one task and one pool; the world models share training data, so their errors are not independent; most verdict errors are false fails, so start states where physics passes more often carry more possible errors. Clusters describe the start states, they do not explain the errors.
