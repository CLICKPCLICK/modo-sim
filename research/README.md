# Research record

Everything behind Modo's numbers, kept apart from the package so the library stays small.

| Folder | What is in it |
| --- | --- |
| [`results/`](results/) | The raw output of every run, grouped by task: `push_t`, `push_l`, `posts`, `pick_place`, `external` (world models from other groups), `real` (public real-robot data), `render` (3D Gaussian Splatting) and `analysis` (across tracks). [`results/README.md`](results/README.md) explains each file; [`results/registry.json`](results/registry.json) lists them all with run, protocol and status. |
| [`notebooks/`](notebooks/) | Quickstarts, and in `runs/` the exact notebook of every Kaggle and Colab run, pinned to the commit it ran ([index](notebooks/README.md)). Run notebooks are records: they are not edited after the run. |
| [`paper/`](paper/) | The technical report (LaTeX source, figures, PDF). |
| [`scenes/`](scenes/) | Fitted 3D Gaussian Splatting scenes used by the renderer examples. |

Status of a result (`registry.json`): `current` (the protocol the docs and leaderboard use), `exploratory` (an early protocol kept for the record), `legacy` (superseded), `validation` (checks of the benchmark itself). Regenerate the registry with `python scripts/build_results_registry.py`; a test fails if it is out of date.
