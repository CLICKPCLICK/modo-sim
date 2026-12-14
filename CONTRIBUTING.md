# Contributing to Modo

<!-- --8<-- [start:body] -->

Thanks for your interest. Modo is a small project and new contributors are welcome, including students doing their first open-source pull request.

## Where to start

- Issues labelled [`good first issue`](https://github.com/CLICKPCLICK/modo-sim/labels/good%20first%20issue) are small and self-contained; each one says which files to touch and how to check the result.
- Issues labelled [`help wanted`](https://github.com/CLICKPCLICK/modo-sim/labels/help%20wanted) are larger (a new policy family, a new benchmark track).
- To submit a world model to the leaderboard, open a [leaderboard submission](https://github.com/CLICKPCLICK/modo-sim/issues/new?template=leaderboard_submission.yml) issue.

Comment on an issue before you start, so two people do not work on the same thing.

## Set up

```bash
git clone https://github.com/CLICKPCLICK/modo-sim.git
cd modo-sim
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev,train]"
pytest -q
```

Everything runs on a laptop CPU. On a headless machine set `MUJOCO_GL=egl` (Linux) before running anything that renders.

## Pull requests

- Keep one change per pull request, and say in the description how you checked it (a test, a command and its output, or a screenshot for plots and docs).
- Run `pytest -q` before you push. Add a test when you add a feature.
- New result numbers go in `results/` as JSON, and any number in the README must come from such a file.
- New source files carry a `# SPDX-License-Identifier: Apache-2.0` line like the existing ones; by contributing you agree that your code is released under the Apache-2.0 licence.

## Questions

Open an issue with the `question` label.
<!-- --8<-- [end:body] -->
