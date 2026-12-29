# One score across tasks

A method scored on several tasks needs one overall number, with its uncertainty. `benchmarks/task_aggregation.py` takes the methods listed in `benchmarks/task_aggregation.json` and, for each task, the leaderboard row that holds them. Today that is the physics oracle and World Model v0 on random and on random + 20% expert data, scored on the mixed pool of Push-T, Push-L and Push-T with posts. Per task, a method's score is the Spearman correlation between physics and imagined final coverage. There are two aggregates:

- **Normalised mean**: the mean over tasks of the score divided by the physics oracle's score on the same task. Dividing by it puts every task on the same "fraction of the reference" scale; 1 means level with the oracle on every task. The oracle is not perfect everywhere (below 1 on Push-L and on Push-T with posts), so a model can score above it on one task, as World Model v0 does on Push-L, and a normalised score above 1 is possible.
- **Mean rank**: the mean over tasks of the method's rank among the methods (1 is best). It needs no common scale and is not moved by one task with extreme scores, but it ignores how far apart the methods are.

The two can disagree. That is why both are reported: the normalised mean answers "how close to the ceiling", the mean rank answers "who wins most often". The intervals resample the policies within each task. Not every task's committed results keep per-start-state values, so start states cannot be resampled for all of them; resampling policies asks how much the aggregate depends on which policies happened to be in each pool.

```bash
python benchmarks/task_aggregation.py             # writes the JSON and the table below
python benchmarks/task_aggregation.py --check     # fails if either is out of date
python benchmarks/task_aggregation.py --markdown  # prints the leaderboard-style table only
```

<!-- task-aggregation -->
| Method | Push-T Spearman | Push-L Spearman | Push-T with posts Spearman | Normalised mean | Mean rank |
| --- | --- | --- | --- | --- | --- |
| Physics oracle | 1.00 | 0.94 | 0.92 | 1.00 [1.00, 1.00] | 1.50 [1.00, 2.00] |
| World Model v0, random + 20% expert data | 0.93 | 0.97 | 0.67 | 0.90 [0.65, 1.10] | 1.67 [1.50, 2.50] |
| World Model v0, random data | 0.85 | 0.94 | 0.53 | 0.81 [0.46, 1.01] | 2.83 [2.17, 3.00] |

Normalised: Spearman divided by the physics oracle's on the same task. Mean rank: 1 is best. 95% intervals from 2000 resamples of the policies within each task.
<!-- /task-aggregation -->

To add a method or a task, add its leaderboard rows to `benchmarks/task_aggregation.json`. Every method needs a row on every task, and the rows of one task must share one pool (the script refuses anything else).
