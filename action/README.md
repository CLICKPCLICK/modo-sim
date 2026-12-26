# Modo Fidelity Benchmark action

Score your world model on the Modo Fidelity Benchmark in your own repository's CI, in one YAML block:

```yaml
name: Modo
on: [pull_request]
jobs:
  modo:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: CLICKPCLICK/modo-sim/action@main   # pin a release tag or a commit for reproducible runs
        with:
          world-model: my_package.my_module:MyWorldModel
          install: .            # pip install your package first, so the class can be imported
          track: quick          # about 5 minutes on a GitHub runner
```

The action installs modo-sim (by default the code of the ref you pinned, so action and benchmark always match;
`modo-sim-version: 0.9.0` takes a PyPI release instead), runs `modo-eval`, uploads the result JSON as an artifact
and writes a job summary with Spearman, MMRV, the episode-verdict kappa and the physics-episode equivalent.

| Input | Default | Meaning |
| --- | --- | --- |
| `world-model` | (required) | `package.module:Class`, a `wm.pt` path, `hf://owner/repo/path/wm.pt[@revision]`, `oracle` or `frozen` |
| `track` | `quick` | a `modo-eval` track (`modo-eval list`) |
| `env-id` | track's task | e.g. `ModoPushL-v0` |
| `seeds` | track's default | number of start states |
| `extra-args` | | further `modo-eval` arguments, e.g. `--velocity controller` |
| `install` | | what to `pip install` first, e.g. `.` |
| `modo-sim-version` | the action's own ref | a PyPI version instead |
| `python-version` | `3.12` | |
| `working-directory` | `.` | where `modo-eval` runs |
| `result-name` | `modo-eval-result` | result file and artifact name |

Outputs: `result-path`, `spearman`, `mmrv`. Runs on Linux runners (headless EGL rendering).

The quick track is a smoke test, not a leaderboard track; for a leaderboard entry run `--track mixed` and submit
the result as described at https://clickpclick.github.io/modo-website/benchmark/submit/.

Security: `modo-eval` imports your model class and unpickles `.pt` checkpoints, so only run models you trust.
