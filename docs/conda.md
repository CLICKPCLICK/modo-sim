# Installing with conda

modo-sim is not on conda-forge yet. The repository has a recipe draft in `recipe/` (issue #488) that builds and
tests a conda package from a checkout; submitting it to conda-forge is a separate decision.

## Build the package locally

```bash
conda install -c conda-forge conda-build
git clone https://github.com/CLICKPCLICK/modo-sim && cd modo-sim
conda build recipe -c conda-forge --no-anaconda-upload --output-folder conda-out
conda install -c ./conda-out -c conda-forge modo-sim
modo-eval list
```

`conda build` runs the recipe's tests (imports, `modo-eval --version`, `modo-eval list` and one Push-T step)
before it writes the package. The package has the core dependencies only (`gymnasium`, `mujoco`, `numpy`,
`pillow`); the optional extras (`train`, `bench`, `trifinger`, ...) are installed with pip as usual.

## What CI checks

`.github/workflows/conda-recipe.yml` builds and tests the recipe on every change to `recipe/` or
`pyproject.toml`. It never uploads anything. `tests/test_conda_recipe.py` checks that the recipe's version and
run requirements match `pyproject.toml`, so the two cannot drift apart.

## Submitting to conda-forge later

Copy `recipe/` into a fork of `conda-forge/staged-recipes`, replace `source: path: ..` with the PyPI sdist
`url` and its `sha256`, and open the pull request there.
