# Recorded rollouts: scoring a model that cannot run here

Large video world models need a GPU, so they cannot be scored on a CPU directly. Instead, run the model on any
machine through `Recorder`, which records every imagined episode, then score the recording on a CPU with the
world-model spec `recorded:<folder>`.

## Record (where the model runs)

`Recorder` wraps any world model behind the [world-model API](index.md#score-your-own-world-model). Run the same
Fidelity job you want to score, with the recorder as the world model, then call `close()`:

```python
from modo_sim.bench.recorded import Recorder

rec = Recorder(my_model, "recording/", protocol="1.0", env_id="ModoPushT-v0", horizon=150)
# ... run the Fidelity harness with `rec` as the world model ...
rec.close()          # writes recording/manifest.json
```

## Score (anywhere, CPU only)

```bash
modo-eval --world-model recorded:recording/ --track mixed --seeds 30
```

## Format (`modo-recorded-rollouts/1`)

`manifest.json`:

| Key | Meaning |
| --- | --- |
| `format` | `modo-recorded-rollouts/1` |
| `model` | the recorded model's name |
| `protocol`, `env_id`, `horizon` | the run the recording was made for |
| `context` | number of context frames the model takes |
| `episodes` | list of `{context_key, file, sha256}` |

Each episode file is an `.npz` with `context_key` (SHA-256 of the context frames as uint8 and context actions as
float32, with their shapes), `actions` (T, 2) and `poses` (context + T, 6). One context can have several episodes,
because the harness runs the model on the policy's own actions and again on the physics actions.

## What is refused

Scoring stops with an error, instead of scoring something else, when:

- the protocol, task or horizon of the run differs from the manifest;
- a file's SHA-256 differs from the manifest (the recording was changed after it was made);
- no episode was recorded for a context the harness gives (another policy, start state, render or task);
- the harness steps with an action no recorded episode has at that step, or past the recorded horizon.

Limits: a recording scores exactly the run it was made for. A different seed range, pool or protocol needs a new
recording. The hashes show the files were not changed after recording; they do not show which model made them.
