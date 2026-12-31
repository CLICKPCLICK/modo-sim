# Frequently asked questions

Short answers for new users. Each links to the page with the details. New words are in the [glossary](glossary.md).

**What is Modo?**
A MuJoCo simulator of Push-T and related tasks behind the Gymnasium API, plus the Fidelity Benchmark, which asks whether a learned world model ranks robot policies the way physics does. See [Overview](overview.md).

**Do I need a GPU?**
No. The environments, the benchmark and the teaching notebooks run on a laptop CPU. A GPU only speeds up training larger world models. See [Running on a laptop](low-memory.md).

**How do I install it?**
`pip install modo-sim` gives the environments and the result tools with four dependencies (Gymnasium, MuJoCo, NumPy, Pillow). Benchmark runs and training need the `train` extra: `pip install "modo-sim[train]"`. See [Getting started](getting-started.md#optional-extras).

**How do I check that my installation works?**
Run `modo-eval doctor`. It checks the MuJoCo build, rendering and the optional packages and says what is missing. See [Getting started](getting-started.md).

**I get a rendering or OpenGL error on a server.**
Headless Linux needs an offscreen renderer: install `libegl1` and set `MUJOCO_GL=egl` (or `osmesa`). On Windows see [Windows](windows.md).

**Which tasks are there?**
Push-T, Push-L, Push-T with posts and several other pushing tasks, a 3-D pick-and-place task and experimental arm tasks. Every task has a picture and a definition on [Tasks](tasks.md); `modo-eval list` prints the benchmark tasks and their tracks.

**How do I score my own world model?**
Wrap it in the two-method API (`reset` and `step`), check it with `modo_sim.bench.check`, then run `modo-eval --world-model my_module:MyModel --track quick` for a smoke test or `--track mixed` for a leaderboard track. The [adapter notebook](colab.md) walks through it. See [Submit a model](benchmark/submit.md).

**What does my model receive, and what must it return?**
At the hand-over it receives the first `K` real camera frames and the actions between them (`K` is your model's `context`); after that, one action per step. It returns a 6-number pose per step: pusher x, y, block x, y and the cosine and sine of the block's yaw. Only the physics oracles may read true states. See [Fidelity Protocol 1.0](benchmark/protocol.md#one-episode-step-by-step).

**Why does the physics oracle not score perfectly?**
Inside any world model a state-based policy sees velocities estimated from consecutive poses, not the simulator's own, so even exact physics can change a few episodes. The oracle shows the best score the pipeline allows. See [Verdict ceiling](benchmark/metrics.md#verdict-ceiling-benchmarkschaos_mergepy).

**My model has a high Spearman but a low kappa. Is it good?**
It ranks policies well but often gets single episodes wrong. Use it to compare policies, not to judge whether one episode passes. See [Episode verdicts](benchmark/metrics.md#episode-verdicts-summaryverdicts).

**Why do results report a "core" pool?**
`random` and `hold` are ranked last by almost any model, which lifts Spearman for free. The core pool leaves them out. See [What to report first](benchmark/metrics.md#what-to-report-first).

**What are the locked test start states?**
A separate seed range used only for final checks. They open only with `--split test --log-test-use "<reason>"`, and every use is logged, so nobody tunes a model on them. Ordinary runs use the dev seeds. See [What is fixed](benchmark/protocol.md#what-is-fixed).

**Can I compare my numbers with a result made under another protocol version?**
No. Results are comparable only when both use the same protocol version; the current one is Protocol 1.0. See [Versions](benchmark/protocol.md#versions).

**How do I cite Modo?**
See [Cite](cite.md).

**Where can I ask a question or help?**
Open a GitHub issue or discussion. Small, described issues for first-time contributors are listed on [Contribute](community.md).
