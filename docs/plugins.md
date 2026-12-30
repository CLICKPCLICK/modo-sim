# Plugins: your own world model or task, from your own package

An outside package can add a world model or an environment to Modo through Python entry points, without any
change to Modo (issue #481). Declare them in your package's `pyproject.toml`:

```toml
[project.entry-points."modo_sim.world_models"]
my-model = "my_package.models:MyWorldModel"   # a class (or zero-argument factory) with reset, step, context, name

[project.entry-points."modo_sim.envs"]
"MyPushTask-v0" = "my_package.envs:MyPushEnv" # a Gymnasium environment class
```

After `pip install my-package`:

```bash
modo-eval list                                         # shows both under "Plugins"
python -m modo_sim.bench.check --world-model plugin:my-model
modo-eval --world-model plugin:my-model --track quick  # a bare name (--world-model my-model) works too
```

```python
import gymnasium as gym
import modo_sim                        # registers every modo_sim.envs entry with Gymnasium
env = gym.make("MyPushTask-v0")
```

Rules:

- A plugin world model is loaded and checked exactly like `--world-model package.module:Class`: it must have
  `reset`, `step`, `context` and `name`, and it never receives true simulator states (`privileged=True` is
  refused). See [World model API](world-model.md).
- An environment id that is already registered (every built-in Modo task) is never replaced by a plugin.
- A plugin that fails to import is shown as `[cannot load: ...]` by `modo-eval list` and does not stop Modo.
- Plugin tasks are usable with Gymnasium and your own scripts; the Fidelity tracks of `modo-eval` stay the
  built-in tasks, because each track defines its policy pool and start states.

A complete example package is in `tests/fixtures/example_plugin/` (a world model `example-still` and a task
`ExamplePluginPushT-v0`); `tests/test_plugins.py` installs it and checks that both are found.
