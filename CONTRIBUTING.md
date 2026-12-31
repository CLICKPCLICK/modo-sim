# Contributing to Modo

<!-- --8<-- [start:body] -->

Thanks for your interest. Modo is a small project and new contributors are welcome, including students doing
their first open-source pull request. Everything runs on a laptop CPU, so you do not need a GPU to help.

By taking part you agree to follow the [code of conduct](https://github.com/CLICKPCLICK/modo-sim/blob/main/CODE_OF_CONDUCT.md).
Security problems are reported privately, not in issues: see the [security policy](https://github.com/CLICKPCLICK/modo-sim/blob/main/SECURITY.md).

## Ways to help

| You want to | Go to |
| --- | --- |
| Fix something small | Issues labelled [`good first issue`](https://github.com/CLICKPCLICK/modo-sim/labels/good%20first%20issue): each says which files to touch and how to check the result |
| Take on something bigger | Issues labelled [`help wanted`](https://github.com/CLICKPCLICK/modo-sim/labels/help%20wanted): a new policy family, a new task, a new benchmark track |
| Report a bug | A [bug report](https://github.com/CLICKPCLICK/modo-sim/issues/new?template=bug_report.yml) |
| Suggest a feature | A [feature request](https://github.com/CLICKPCLICK/modo-sim/issues/new?template=feature_request.yml) |
| Put a world model on the leaderboard | A [leaderboard submission](https://github.com/CLICKPCLICK/modo-sim/issues/new?template=leaderboard_submission.yml) issue, or the [submit form](https://clickpclick.github.io/modo-website/benchmark/submit/) |
| Ask a question or share an idea | [Discussions](https://github.com/CLICKPCLICK/modo-sim/discussions) |
| Improve the docs or the website | The pages are in `docs/` here; the site's configuration, styles and scripts are in [modo-website](https://github.com/CLICKPCLICK/modo-website) |

Comment on an issue before you start, so two people do not work on the same thing.

## Set up

```bash
git clone https://github.com/<your-username>/modo-sim.git   # your fork
cd modo-sim
python -m venv .venv && source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -e ".[dev,train]" ruff
pytest -q
```

On a headless Linux machine set `MUJOCO_GL=egl` before running the tests or anything that renders.
On Windows, see the [Windows page](https://clickpclick.github.io/modo-website/windows/).

**In a container.** The repository has a `Dockerfile` (Python 3.12, headless EGL rendering, the package with the `dev`, `train` and `bench` extras) and a `.devcontainer/` for VS Code and GitHub Codespaces ("Reopen in Container" or "Create codespace"). CI builds the image and runs the tests in it.

```bash
docker build -t modo-sim-dev .
docker run --rm modo-sim-dev                                            # the tests
docker run --rm -it -v "$PWD":/workspace modo-sim-dev bash              # a shell on your checkout
docker run --rm modo-sim-dev modo-eval --world-model oracle --seeds 3   # a short benchmark run
```

**Tests and rendering.** Some tests need an offscreen OpenGL renderer. On a machine without one they are reported as skipped with the reason (`pytest -rs` lists them), and every other test still runs; `tests/conftest.py` has the rule. CI runs the full suite on Linux (Python 3.10 to 3.12) and on Windows and macOS (Python 3.12). Set `MODO_REQUIRE_RENDER=1` to make missing rendering a failure.

## Make a change

1. Create a branch: `git checkout -b fix-short-description`.
2. Make one change. Keep the pull request small; two small pull requests are easier to review than one large one.
3. Add or update a test in `tests/` when you add a feature or fix a bug.
4. Check your work:

   ```bash
   ruff check .                      # style and common mistakes, the same check CI runs
   pytest -q -n auto -m "not slow"   # the quick local run: every test except the slow ones, in parallel
   pytest -q -n auto                 # the whole suite, as CI runs it
   ```

   The slow tests are the ones that took at least 5 s in CI. They are listed in `tests/slow_tests.txt`, which
   `scripts/slow_tests.py` rebuilds from a CI log or a JUnit report. They hold most of the suite's time, so the
   quick run takes a fraction of the full one. CI always runs everything, so coverage does not change. Run
   the whole suite before asking for review if you changed the benchmark, the physics or result files.
   `-n auto` needs `pytest-xdist`, which the `dev` extra installs; leave it out to run in one process.

   To run the quick checks on every commit instead, install the hooks once:

   ```bash
   pip install pre-commit && pre-commit install
   pre-commit run --all-files    # the whole tree, e.g. before the first push
   ```

   `.pre-commit-config.yaml` runs ruff, codespell, mypy and the doc-reference check
   (`scripts/check_doc_references.py`) with the same versions as CI, and refuses large files, merge-conflict markers,
   broken YAML, TOML or JSON and trailing whitespace. nbstripout clears cell outputs and execution counts in
   the teaching notebooks under `notebooks/`, so outputs never reach a pull request; the run-record notebooks under
   `research/notebooks/` keep their outputs. It never rewrites anything under `research/`. mypy and the
   doc-reference check use the Python environment you installed modo-sim into. The test suite is not a hook; run
   `pytest -q` yourself.

5. Push the branch and open a pull request. The template asks what you changed and how you checked it
   (a test, a command and its output, or a screenshot for plots and docs).

CI runs the linter and the tests on Python 3.10, 3.11 and 3.12 for every pull request.

## Map of the repository

Where things live, and where to start reading. Tests for a module are in `tests/` under a matching name
(`modo_sim/bench/metrics.py` -> `tests/test_metrics*.py`).

```text
modo_sim/            the installable package (pip install modo-sim)
  env/               Gymnasium tasks: base_env.py (Push-T and its variants), pick_place.py, arm_*.py; registration in __init__.py
  physics/           MuJoCo backend (mujoco_backend.py), MJCF scenes and meshes (assets/), optional MJX backend
  bench/             the Fidelity Benchmark: fidelity.py (protocol, run_benchmark), metrics.py (every metric, one place),
                     world_model_api.py (the two-method API), check.py, policies.py (policy pools), verdicts.py, seeds.py
  neural/            World Model v0 (world_model.py) and the other model families; velocity estimator
  policies/          Diffusion Policy and behaviour cloning loaders
  experts.py         the privileged scripted planner (PushTExpert)
  real/              real-robot helpers: camera, calibration, actuator model, real-data loaders
  render/            [EXPERIMENTAL] Gaussian-splatting rendering
  integrations/      LeRobot policy and environment wrappers
  cli.py             modo-eval; vector.py make_vec; data.py datasets; seeding.py one seeding rule
benchmarks/          scripts that produce results and figures (fidelity.py wraps modo_sim.bench, plot_*.py, analyses)
  external/          adapters for world models from other groups (DINO-WM, JEPA-WM, ...)
training/            training scripts: world models, Diffusion Policy, BC, PPO, dataset generation
examples/            short runnable examples and templates (task template, world-model templates, demo rollout)
notebooks/           teaching notebooks without outputs (the Colab labs)
tests/               pytest suite; conftest.py decides when rendering tests run
scripts/             maintenance and checks: results registry, doc references, file sizes, API reference, release, real2sim/
research/            the research record, never edited by hand
  results/           every result JSON (registry.json lists them) and analyses; validated by scripts/validate_results.py
  notebooks/         the Kaggle run notebooks behind the results, with their outputs
  paper/             the public paper sources and figures; scenes/ fitted 3-D scenes; notes/ dataset notes
docs/                the website (Markdown); docs/benchmark/ the benchmark pages; docs/assets/ images
action/              the GitHub Action that scores a world model in another repository's CI
cards/               Hugging Face dataset and model cards (checked by scripts/check_cards.py)
protocol/            protocols for real experiments (real_pusht/: the real Push-T episode protocol)
recipe/              the conda-forge recipe (rattler-build)
spaces/              the Hugging Face Space for the leaderboard
analysis_results/    small stored analyses: MuJoCo-version agreement, pick-and-place stage check
arm_results/         [EXPERIMENTAL] first local report of ModoArmPushT-v0
.github/             CI workflows, issue and PR templates; .devcontainer/ a ready development container
```

Good entry points: to change how a run is scored, start at `modo_sim/bench/fidelity.py`; to add a metric,
`modo_sim/bench/metrics.py`; to add a task, [the task tutorial](docs/tutorials/new-task.md); to score your
model, `modo_sim/bench/world_model_api.py` and `notebooks/`.

## Project rules

- **Numbers come from files.** New result numbers go in `research/results/` as JSON, and any number in the README or the
  docs must come from such a file. If a result came from a notebook run, add the notebook to `research/notebooks/runs/`
  and a line to `research/notebooks/README.md`.
- **Long runs resume.** A script that can run for more than a few minutes saves each finished unit and continues
  after a stop, using `modo_sim.bench.resume`; see [Long runs: stop and resume](https://github.com/CLICKPCLICK/modo-sim/blob/main/docs/long-runs.md).
- **Licence header.** New source files start with the same two lines as the existing ones, ending in
  `# SPDX-License-Identifier: Apache-2.0`.
- **Licence of contributions.** By contributing you agree that your contribution is released under the
  [Apache License 2.0](https://github.com/CLICKPCLICK/modo-sim/blob/main/LICENSE).
- **Credit.** Say where code, data or ideas came from (a paper, a repository, a dataset) in the pull request
  and in a comment or docstring where it is used.

## Large files

Keep the repository small and fast to clone. `scripts/check_file_sizes.py` (run by the tests, so CI fails on a
breach, and by the pre-commit hooks) sets these limits for tracked files:

| Kind | Limit per file |
| --- | --- |
| Result JSON under `research/results/` | 256 KB |
| Notebook (`.ipynb`), committed with outputs cleared | 64 KB |
| Image or video (`.png`, `.jpg`, `.gif`, `.webp`, `.svg`, `.mp4`, `.webm`) | 512 KB |
| Mesh (`.stl`, `.ply`, `.obj`) | 512 KB |
| Anything else | 1 MB |

- Clear notebook outputs before committing: `jupyter nbconvert --clear-output --inplace NOTEBOOK.ipynb`. A run's
  numbers belong in a result JSON, not in cell outputs.
- Large outputs (datasets, checkpoints, episode files, long videos, full per-step logs) go in a dataset or model
  repository, for example on the Hugging Face Hub. Commit only what a reader needs to find and check them: the
  repository and file name, the revision, and the file's SHA-256 (`sha256sum FILE`), in the result JSON or the
  README next to it.
- Shrink a figure before asking for an exception: a lower resolution, fewer GIF frames, WebP instead of PNG or GIF.
- The few files allowed to be larger are listed in `ALLOWED` in the script, each with a reason and the size it may
  not grow beyond. A new entry needs a reason in the pull request.

## Hugging Face cards

The cards of the Hugging Face datasets and models live in `cards/` and are copied to the Hub when they change.
`python scripts/check_cards.py` (CI runs it) keeps them consistent with the repository: each card's `license`
must be the project licence, a pinned `modo-sim==X.Y.Z` must be the current version, and every table of benchmark
numbers is generated from committed result files, between `<!-- card-table:NAME -->` and `<!-- /card-table -->`.
To add or change such a table, define it in `CARD_TABLES` in the script (its rows' result files, or a row of
`benchmarks/leaderboard_tables.json`) and run `python scripts/check_cards.py --write`; never type the numbers by hand.

## Licences of dependencies and assets

modo-sim is Apache-2.0, and everything it needs at run time must allow that. `python scripts/check_licences.py`
lists the licence of every installed runtime dependency (from the package metadata, transitively, for the core
and the installed extras) and of the bundled third-party assets, and fails on a copyleft or unrecognised licence.
CI runs it for the core install and for every extra.

- A new dependency with a permissive licence needs nothing more. One the script flags needs a decision in the pull
  request; if it is acceptable (for example a licence written in prose that the metadata does not name), add it to
  `REVIEWED` in the script with the reason.
- Third-party files shipped inside `modo_sim/` (meshes, robot models, textures) go in their own folder with the
  original `LICENSE` and a README naming the source and what was changed, and the folder goes in `BUNDLED` in the
  script. A licence file in a folder that is not listed fails the check.
- Datasets are not bundled; record their source and licence in DATA_PROVENANCE.md.

## Versions and stability

Modo is at 0.x, but people already publish numbers from it, so these parts change only on purpose:

- **Frozen:** the task definitions (`ModoPushT-v0`, `ModoPushL-v0`, `ModoPushTPosts-v0`), the start-state
  seeds of each benchmark track, the policies in `clickpclick/modo-fidelity-kit`, and how Spearman, MMRV and
  coverage are computed. A change to any of these gets a new name (for example `ModoPushT-v1` or a new track),
  and the old one stays available, so a published number can always be reproduced.
- **Stable:** the world-model interface (`modo_sim.bench.world_model_api`), the `modo-eval` command and the
  `fidelity.py` options. A breaking change is announced in the changelog one minor release ahead; the old
  form keeps working with a `DeprecationWarning` for at least one minor release before it is removed.
- **Public API:** the `__all__` of the modules listed in [docs/api.md](https://github.com/CLICKPCLICK/modo-sim/blob/main/docs/api.md), recorded in
  `docs/api-surface.json`. Additions need a changelog line; a change or removal is deprecated first with
  `modo_sim.deprecation`, as described there.
- **May change:** everything else (training scripts, plots, internal helpers).

From 0.8.0 the result files that `fidelity.py` and `modo-eval` write record the Modo version they ran with.
Each release is archived on Zenodo with its own DOI. Who reviews which area, and how a release is made: [GOVERNANCE.md](https://github.com/CLICKPCLICK/modo-sim/blob/main/GOVERNANCE.md).

## Getting help

Stuck on set-up or not sure where to start? Ask in [Discussions](https://github.com/CLICKPCLICK/modo-sim/discussions)
or open an issue with the `question` label.
<!-- --8<-- [end:body] -->
