# Governance

Modo has one maintainer today: Priyanshu Yadav ([@CLICKPCLICK](https://github.com/CLICKPCLICK)). He reviews every
pull request, makes every release and holds the locked test start states. This file says how the work is split
into areas, how a release is made, and how that changes as more people help.

## Areas

| Area | What it covers | Main paths | Reviewer |
|---|---|---|---|
| Core and physics | the environments, scenes, MuJoCo backend, observations, datasets and training scripts | `modo_sim/env/`, `modo_sim/physics/`, `modo_sim/neural/`, `training/` | Priyanshu Yadav; open |
| Benchmark and results | the Fidelity Benchmark, protocols, metrics, splits, stored results, registry and leaderboard | `modo_sim/bench/`, `benchmarks/`, `research/results/`, `scripts/` | Priyanshu Yadav; open |
| Integrations | the GitHub Action, LeRobot, Hugging Face Hub, ONNX, MJX and adapters for outside world models | `modo_sim/integrations/`, `action/`, `modo_sim/bench/hub.py`, `modo_sim/physics/mjx_backend.py`, `scripts/export_onnx.py`, `.github/workflows/`, `spaces/` | Priyanshu Yadav; open |

"Open" means a second reviewer is wanted. A contributor with several merged pull requests in one area is invited
to review that area; reviewers are listed in this table with their GitHub handle. A change that touches the
benchmark's scores (Protocol 1.0, the metrics, the pinned MuJoCo build, the locked test split) also needs the
maintainer's review, whoever else has reviewed it.

**Experimental integrations stay optional.** The base install (`pip install modo-sim`) depends only on
Gymnasium, MuJoCo, NumPy and Pillow. Anything else goes into an extra in `pyproject.toml` (`train`, `bench`,
`mjx`, `onnx`, `dev`) or is imported only when its feature is used (LeRobot, outside world models), and an
experimental feature is marked `[EXPERIMENTAL]` in its help text and docs.

## Making a release

Only the maintainer can make a release today: it needs the repository's release permission, and publishing to
PyPI runs from a GitHub release through Trusted Publishing (`.github/workflows/publish.yml`), with no token in the
repository. Steps:

1. Start from `main` with every check of `.github/workflows/tests.yml` green, on Linux, macOS and Windows.
2. Set the new version in `pyproject.toml`, `modo_sim/__init__.py`, `CITATION.cff` and the citations in
   `README.md` and `docs/cite.md` (BibTeX, APA and plain text).
3. Move the **Unreleased** entries in `docs/changelog.md` under the new version with the date. Announce any
   breaking change one minor release ahead, as [CONTRIBUTING.md](CONTRIBUTING.md) says.
4. Regenerate the generated files and check they are current: `python scripts/build_results_registry.py --check`,
   `python scripts/make_leaderboard.py --check`, `python scripts/make_static_leaderboard.py --check`, and
   `python scripts/check_citation.py` (versions, title, licence and DOIs agree everywhere Modo is cited; CI runs it
   in the `citation` job).
5. Check that every stored result on the locked test start states has its line in
   `research/results/TEST_SEED_LOG.md` (the test suite checks this).
6. Open a pull request with these changes, merge it, then tag `vX.Y.Z` on the merge commit and publish a GitHub
   release with the changelog section as its notes.
7. After the release: check that the PyPI upload finished, that the container image was built
   (`.github/workflows/container.yml`; pushing is on only when the repository variable `PUBLISH_CONTAINER` is
   `true`) and that its digest is in the release notes, and that Zenodo archived the release with a DOI. Add that
   version DOI to `CITATION.cff` (`identifiers`), `docs/cite.md` and the README's Cite section; citations keep
   the concept DOI, which always resolves to the latest version.

When a second person has release permission, they are named here and either of the two can release. The
locked test start states are a separate question, tracked in issue #381.
