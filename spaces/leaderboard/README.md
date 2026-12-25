---
title: Modo Fidelity Benchmark leaderboard
emoji: 🦾
colorFrom: blue
colorTo: gray
sdk: gradio
app_file: app.py
pinned: false
license: apache-2.0
---

# Modo leaderboard Space

An interactive view of [`benchmarks/LEADERBOARD.md`](https://github.com/CLICKPCLICK/modo-sim/blob/main/benchmarks/LEADERBOARD.md):
one tab per track, the same table (computed by `scripts/make_leaderboard.py` from the result files, so the numbers
match), and for any row the per-policy physics and world-model scores, the result files and the run notebooks.

The Space clones `modo-sim` at start-up. To run it locally from a checkout:

```bash
pip install gradio
MODO_SIM_ROOT=/path/to/modo-sim python spaces/leaderboard/app.py
```

To publish it, create a Gradio Space under the project's Hugging Face account and upload the files of this folder
(`app.py`, `leaderboard_data.py`, `requirements.txt`, `README.md`).
