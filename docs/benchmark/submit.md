# Submit a result

Scored your own world model with `modo-eval` or `benchmarks/fidelity.py`? Send the result here. It will be checked against the JSON output and added to the [leaderboard](leaderboard.md). You can also open a [leaderboard submission issue](https://github.com/CLICKPCLICK/modo-sim/issues/new?template=leaderboard_submission.yml) on GitHub.

**Before you submit:** `modo-eval --track mixed` checks your model and runs the track in one go (it prints a link to this page with your scores filled in). With the scripts instead, check your model with `python benchmarks/check_world_model.py --world-model ...` (it should print PASS), run the track you are submitting to with its default seeds and horizon (see [Score your own world model](index.md#score-your-own-world-model)) and put the output JSON somewhere public (a GitHub gist, your repository, or Hugging Face).

`modo-eval --strict` refuses to run unless MuJoCo is the benchmark's pinned build (4.2.0); outcomes differ between MuJoCo builds, so a run on another build is not a leaderboard number. Without `--strict` it warns and runs. Every modo-eval result records `summary.canonical` (pinned MuJoCo, Protocol 1.0, unshifted physics, default velocity channel), with `summary.canonical_reasons` when it is not.

**In your own CI:** the GitHub Action in [`action/`](https://github.com/CLICKPCLICK/modo-sim/tree/main/action) runs the quick track on every pull request of your repository and writes Spearman, MMRV, kappa and the physics-episode equivalent into the job summary:

```yaml
- uses: CLICKPCLICK/modo-sim/action@main   # pin a release tag or commit
  with:
    world-model: my_package.my_module:MyWorldModel
    install: .
```

**Fastest way:** drop the JSON that `modo-eval` or `benchmarks/fidelity.py --out` wrote into the box below. The world model name, track, Spearman and MMRV are filled in for you and checked against the track's seeds and horizon. Your answers are kept in this browser until you submit, so you can come back later.

**Conformance tests in your own CI:** copy [`examples/test_world_model_conformance.py`](https://github.com/CLICKPCLICK/modo-sim/blob/main/examples/test_world_model_conformance.py) into your repository's tests and run `MODO_WM_SPEC=my_package.my_module:MyWorldModel pytest test_world_model_conformance.py`. It runs the same checks as `python -m modo_sim.bench.check` and fails with the checker's message, so a broken adapter is found before a long benchmark run.

**JAX or Flax models:** the world-model API is plain NumPy in and out, so any framework works. [`examples/jax_world_model.py`](https://github.com/CLICKPCLICK/modo-sim/blob/main/examples/jax_world_model.py) is a complete Flax template (a jitted dynamics step, native `reset_batch` / `step_batch`, a training loop and saved parameters) that passes `python -m modo_sim.bench.check`. Run it from `examples/` with `--world-model jax_world_model:JaxWorldModel`.

<form action="https://send.pageclip.co/TqtYKQxfneMQpcnae4pwBrDZcfe81Ahu/leaderboard-submission" class="pageclip-form modo-form" method="post" data-autofill>
  <input type="hidden" name="form_type" value="leaderboard">
  <label>World model name <input type="text" name="model_name" required></label>
  <label>Track
    <select name="task">
      <option>ModoPushT-v0, GPU track (50 seeds)</option>
      <option>ModoPushT-v0, CPU track (20 seeds)</option>
      <option>ModoPushT-v0, mixed-family track (30 seeds)</option>
      <option>ModoPushL-v0, Push-L track (20 seeds)</option>
      <option>ModoPushL-v0, Push-L mixed-family track (30 seeds)</option>
      <option>ModoPushTPosts-v0 (no official track yet)</option>
    </select>
  </label>
  <label>Spearman <input type="text" name="spearman" placeholder="e.g. 0.91"></label>
  <label>MMRV <input type="text" name="mmrv" placeholder="e.g. 0.020"></label>
  <label>Link to code or weights <input type="url" name="code_url" placeholder="https://" required></label>
  <label>Link to the fidelity JSON output <input type="url" name="results_url" placeholder="https://"></label>
  <label>Your email (to contact you about the result) <input type="email" name="email" required></label>
  <label>Notes <textarea name="notes" rows="3"></textarea></label>
  <button type="submit" class="pageclip-form__submit md-button md-button--primary"><span>Submit result</span></button>
</form>

## State-based models (state-context track) [EXPERIMENTAL]

Model-based RL dynamics models (PETS and MBPO ensembles, TD-MPC2-style latent models on states) take states, not
images. The state-context tracks let them in: `reset` receives the true states of the context steps (11 numbers
each, the ModoPushT-v0 state) instead of having to read poses from frames. After the hand-over everything is as on
the image track: the model gets only delta actions and returns poses, and the policies, start states, metrics and
verdicts are the same.

```bash
cd examples
modo-eval --track quick-state --world-model state_model_template:ConstantVelocityModel   # the template
MODO_ENSEMBLE_CKPT=runs/ensemble/ensemble.pt \
    modo-eval --track mixed-state --world-model modo_sim.bench.state_models:EnsembleStateWM # Modo's PETS-style ensemble
MODO_SIMPLE_DYNAMICS_CKPT=runs/simple/knn_block.npz \
    modo-eval --track quick-state --world-model modo_sim.neural.simple_dynamics:SimpleDynamicsStateWM  # k-NN lower bound
```

Your model sets `state_context = True` and takes `states` in `reset(frames, actions, states)`; start from
[`examples/state_model_template.py`](https://github.com/CLICKPCLICK/modo-sim/blob/main/examples/state_model_template.py).
On a state track `modo-eval` loads it as `state:package.module:Class`, and the result's world-model name ends in
`+state_context`. `quick-state` and `mixed-state` are the `quick` and `mixed` pools; they are not leaderboard tracks,
and their results are not comparable with image-track results, because the model starts from the true state.

## Optional: report your model's own velocities

Policies inside imagination need velocities as well as poses. By default the benchmark estimates them from the poses your model returns (`--velocity diff`, or `sg`, `kalman`, `controller`). If your model predicts velocities itself, it can supply them, which is fairer to models that track motion well:

```python
class MyWorldModel(WorldModelAPI):
    predicts_velocity = True

    def velocity(self):            # after each step(): pusher vx, vy, block vx, vy (m/s), yaw rate (rad/s)
        return np.array([...], np.float32)

    def velocity_batch(self):      # only with a native reset_batch/step_batch: (B, 5), one row per episode
        return np.stack([...])
```

When `predicts_velocity` is `True`, the policies read these numbers instead of an estimate, whatever `--velocity` says. The result's summary then records `"velocity_source": "model"`, so a reviewer can see where the velocities came from. `python -m modo_sim.bench.check` checks that `velocity()` returns 5 finite numbers after every step, and that `velocity_batch()` agrees with it. Models without the attribute are scored exactly as before, and their result files do not get the field.

