# Public API and deprecation policy

modo-sim is at 0.x, but other code builds on it, so part of it is a stable public API. This page says which part,
how it may change, and how a change is announced.

## What is public

Every public name, with its signature and docstring, is listed in the generated
[API reference](reference/api.md) (`python scripts/make_api_reference.py` rebuilds it).

The public API is the `__all__` of these modules. Everything else (other modules, names starting with `_`,
training and analysis scripts) may change between releases without notice.

| Module | What it holds |
| --- | --- |
| `modo_sim` | the version, the environment and renderer classes, `make_vec` |
| `modo_sim.env` | the environment classes and `scene_path` |
| `modo_sim.vector` | `make_vec`, vectorised environments |
| `modo_sim.experts` | the scripted Push-T expert |
| `modo_sim.data` | episode collection and dataset manifests |
| `modo_sim.seeding` | seeded random generators ([Seeding](reproduce.md#seeding)) |
| `modo_sim.deprecation` | the helpers below |
| `modo_sim.bench.world_model_api` | the world-model interface, the reference models, `load_world_model` ([World models](world-model.md)) |
| `modo_sim.bench.metrics` | the benchmark metrics (Spearman, MMRV, pairwise agreement, ...) |

The command line (`modo-eval` and `python -m modo_sim.bench.fidelity` options), the result-file format
([Result file](benchmark/result-file.md)) and the task definitions follow the rules in
[CONTRIBUTING.md](https://github.com/CLICKPCLICK/modo-sim/blob/main/CONTRIBUTING.md#versions-and-stability).

`docs/api-surface.json` is a snapshot of the public API: every public name with its kind and call signature
(parameter names, kinds and defaults; for a class its constructor and public methods). `tests/test_public_api.py`
fails when the code and the snapshot differ, and the API workflow fails a pull request that changes the snapshot
without changing `docs/changelog.md`.

## How the public API changes

- **Adding** a name, an optional parameter or a method: allowed in any release. Update the snapshot
  (`python scripts/public_api.py --write`) and add a changelog line.
- **Changing or removing** a name or a parameter: deprecate first. The old form keeps working and raises a
  `DeprecationWarning` for at least one minor release (for example deprecated in 0.9, removed in 0.11 at the
  earliest), and the changelog says so in the release that deprecates it and in the release that removes it.
- **Frozen** parts (task definitions, benchmark seeds, metric definitions) never change in place: a change gets a
  new name, as CONTRIBUTING describes.

## Deprecating

```python
from modo_sim.deprecation import deprecated, moved_attributes, warn_deprecated

@deprecated(since="0.9.0", new="modo_sim.bench.metrics.mmrv", removal="0.11.0")
def old_mmrv(true, pred):                 # warns on every call, then runs as before
    ...

@deprecated(since="0.9.0", new="NewModel")
class OldModel: ...                       # warns when constructed

# a name that moved to another module:
__getattr__ = moved_attributes(__name__, {"OldName": "modo_sim.somewhere.NewName"}, since="0.9.0")

warn_deprecated("the 'fast' option", since="0.9.0", new="'batch'")   # anything else
```

Every warning names what is deprecated, since which release, what to use instead and, when known, the release
that removes it. Python shows `DeprecationWarning` by default only for code run directly from a script; to see
every use, run with `python -W error::DeprecationWarning` (or `pytest -W error::DeprecationWarning`).
