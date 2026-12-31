# Colab labs

Five short notebooks for a first week with Modo, for students and for teachers who want ready material. Each runs on the free Colab CPU (no GPU needed), installs Modo from GitHub in its first cell, states its learning goals and ends with questions.

| Lab | What you do | Time on a CPU |
| --- | --- | --- |
| [1. Environments, the expert and a GIF](https://colab.research.google.com/github/CLICKPCLICK/modo-sim/blob/main/notebooks/modo_lab1_quickstart.ipynb) | Create a task, run random and scripted-expert policies, measure success over start states, save a GIF, try Push-L and posts | 6 minutes |
| [2. Score your own world model](https://colab.research.google.com/github/CLICKPCLICK/modo-sim/blob/main/notebooks/modo_lab2_score_a_world_model.ipynb) | Wrap a toy world model in the two-method API, check it, run the Fidelity Benchmark on 5 start states and read Spearman, MMRV and the gaps next to the physics oracle | 29 minutes |
| [3. Train a small policy and score it](https://colab.research.google.com/github/CLICKPCLICK/modo-sim/blob/main/notebooks/modo_lab3_train_and_score.ipynb) | Record 40 expert demonstrations, train behaviour cloning, test it on unseen start states, and place it in a benchmark pool (and see why even the physics oracle can misjudge a BC policy) | about 30 minutes |
| [4. Train a small world model and score it](https://colab.research.google.com/github/CLICKPCLICK/modo-sim/blob/main/notebooks/modo_lab4_train_a_world_model.ipynb) | Download 100 random-play episodes from Hugging Face, train a small World Model v0 on CPU, wrap it in the two-method API and check it, score it on 5 start states next to the physics oracle and read the result | about 20 minutes |
| [5. Write your own adapter](https://colab.research.google.com/github/CLICKPCLICK/modo-sim/blob/main/notebooks/modo_lab_write_an_adapter.ipynb) | Wrap a constant-velocity model that reads poses from the real frames (no privileged state), check it with `modo_sim.bench.check` and score it on the quick track with `modo-eval` | about 5 minutes |

The times were measured by running each notebook's code on a 2-core CPU, labs 2 and 3 at the same time, so alone they run faster; most of the time goes into the scripted planner inside the benchmark. Removing a noise level from `expert_eps` makes labs 2 and 3 quicker. The notebooks are stored without outputs. Lab 2's toy model reads the true states, so it sets `MODO_ALLOW_PRIVILEGED=1`; that is fine for learning, but such a model cannot be submitted to the leaderboard.

New terms are explained in the [glossary](glossary.md). The research notebooks behind the published results are in [`research/notebooks/`](https://github.com/CLICKPCLICK/modo-sim/tree/main/research/notebooks).
