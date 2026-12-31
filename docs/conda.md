# Installing with conda

modo-sim is not on conda-forge yet. The repository has a conda-forge recipe in `recipe/recipe.yaml` (issue #488),
in conda-forge's current v1 format, built with [rattler-build](https://rattler.build). CI builds and tests it on
Linux, Windows and macOS and never uploads anything. Submitting it to conda-forge is a manual step, described
below.

Once conda-forge has accepted it, installing will be:

```bash
conda create -n modo -c conda-forge python=3.12 modo-sim
conda activate modo
modo-eval list
modo-eval doctor
```

These commands do not work yet.

## Build the package locally

```bash
# rattler-build: https://rattler.build (one binary, or: conda install -c conda-forge rattler-build)
git clone https://github.com/CLICKPCLICK/modo-sim && cd modo-sim
rattler-build build -r recipe/recipe.yaml -c conda-forge --output-dir conda-out
conda install -c ./conda-out -c conda-forge modo-sim
modo-eval list
```

rattler-build runs the recipe's tests before it writes the package:

- imports of `modo_sim`, `modo_sim.env` and `modo_sim.bench.metrics` with the lowest (3.10) and the newest
  Python, followed by `pip check`;
- `modo-eval --version`, `modo-eval list`, `modo-calibrate --help` and one Push-T step with state observations
  on Python 3.10.

The tests set `MUJOCO_GL=disable`, because build containers have no OpenGL. On a headless Linux machine without
an EGL library, modo-sim 0.10.0 sets `MUJOCO_GL=egl` and `import modo_sim` then fails inside MuJoCo; set
`MUJOCO_GL=disable` (state observations) or install `libegl`. Later versions pick EGL only when an EGL library
is found.

The package has the core dependencies only (`gymnasium`, `mujoco`, `numpy`, `pillow`). The optional extras
(`train`, `bench`, `trifinger`, ...) are installed with pip into the same environment as usual. The `bench`
extra pins MuJoCo exactly, because leaderboard numbers are defined with that version (see the README);
`pip install "modo-sim[bench]"` replaces conda's MuJoCo with the pinned one.

## What CI checks

`.github/workflows/conda-recipe.yml` runs on every change to `recipe/`, `pyproject.toml` or the script below,
and weekly, so a new conda-forge dependency release that breaks the build is noticed:

- **build** on Linux, Windows and macOS: builds and tests `recipe/recipe.yaml` from the checkout with a pinned,
  hash-checked rattler-build.
- **staged-recipe**: downloads the published PyPI sdist of the recipe's version, writes the staged-recipes copy
  with `scripts/conda_forge_recipe.py`, lints it with conda-forge's linter (`conda-smithy recipe-lint
  --conda-forge`), then builds and tests it.

`recipe/variants.yaml` sets `python_min` for local builds; conda-forge sets it in its global pinning, so the
recipe itself does not. `tests/test_conda_recipe.py` checks that the recipe's version, run requirements and entry points match
`pyproject.toml`, and that the staged copy differs from it only in its source. `scripts/release.py` bumps the
recipe's version together with the others.

## Submitting to conda-forge

1. Write the staged-recipes copy for the published version. It replaces `source: path: ..` with the PyPI sdist
   and its SHA-256, checks the sdist's version and dependencies against the recipe, and drops entry points the
   published version does not have (0.10.0 has no `modo-calibrate`):

   ```bash
   pip download --no-deps --no-binary :all: modo-sim==0.10.0 -d sdist
   python scripts/conda_forge_recipe.py --out recipe.yaml --check-file sdist/modo_sim-0.10.0.tar.gz
   ```

2. Fork [conda-forge/staged-recipes](https://github.com/conda-forge/staged-recipes), make a branch, and put the
   file at `recipes/modo-sim/recipe.yaml`.
3. Open the pull request there and answer the reviewers. conda-forge's CI builds it on its own runners.
4. After it is merged, conda-forge creates `conda-forge/modo-sim-feedstock` and publishes the package. Its bot
   opens a pull request in the feedstock for every new PyPI release; the maintainer checks and merges it.

## After publication

Check from a clean environment on Linux, Windows and macOS, with Python 3.10 and the newest supported Python:
`conda create -n t -c conda-forge python=3.10 modo-sim`, then `modo-eval --version` (must equal the PyPI and
GitHub release), `modo-eval list` and one Push-T step. Rendering needs OpenGL as with pip (see
[Windows and macOS](windows.md)); state observations need none.
