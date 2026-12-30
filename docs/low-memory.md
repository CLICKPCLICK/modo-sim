# Running on a laptop with 8 GB of memory

The quick track fits easily in 8 GB (issue #496). Peak memory of the main commands, measured with
`python scripts/measure_memory.py --with-kit` on a Linux machine with 2 CPU cores and 8 GB of memory
(Python 3.13, PyTorch 2.16 CPU, MuJoCo 4.2, 30 December 2026):

| Command | Peak memory | Time |
| --- | --- | --- |
| `modo-eval list` | 117 MB | 0 s |
| `modo-eval doctor --no-render` | 130 MB | 1 s |
| `modo-eval --world-model oracle --track quick --dry-run` | 397 MB | 2 s |
| `modo-eval --world-model oracle --track quick` | 586 MB | 86 s |
| `modo-eval --world-model kit --track quick` | 563 MB | 57 s |

The peak is that of the largest single process. `modo-eval` evaluates policies in 2 worker processes by default
(`--workers`), so the machine's total is roughly that many times the peak; pass `--workers 1` to keep it to one.
Numbers depend on the machine and the installed packages, so measure your own with the script.

## Loading datasets

`modo_sim.neural.ensemble_dynamics.load_transitions` (used to train the ensemble dynamics model and in few-shot
fine-tuning) used to collect every episode in a list and join the list at the end, which holds the data twice.
It now reads each episode's length from the file header first and fills arrays allocated once at full size.
The result is the same array, element for element (`tests/test_low_memory.py`). On 1,000 episodes of the public
`pusht_random` dataset (199,900 transitions, 18 MB of arrays) the extra memory while loading went from 40 MB to
20 MB.

## Tips

- Use `--workers 1` on a machine with little memory; it is slower but keeps one copy of the world model.
- `--gt-cache` keeps physics rollouts on disk, not in memory.
- Only the quick track was measured here. The leaderboard tracks run more start states and policies; measure them
  with the script before relying on a small machine.
