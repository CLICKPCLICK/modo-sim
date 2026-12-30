# API reference

Generated from docstrings by `python scripts/make_api_reference.py`; do not edit by hand. It covers the public API described in [Public API](../api.md). Signatures leave out type annotations.

## `modo_sim`

### class `BaseRenderer()`

Abstract rendering interface decoupling physics state from visual backends.

#### `BaseRenderer.close(self)`

Release any renderer-owned GPU/OpenGL resources.

#### `BaseRenderer.render(self, poses, width=128, height=128, camera='top_cam')`

Render an ``(height, width, 3)`` uint8 RGB observation given scene poses.

#### `BaseRenderer.update_scene(self, poses)`

Hook called prior to rendering to synchronize dynamic rigid-body poses.

### class `GaussianSplatRenderer(scene_path=None, device='cpu', sh_degree=0, camera_intrinsics=None, backend=None, spacing=0.006)`

Rigid-body 3D Gaussian Splatting renderer bound to ``get_object_poses()``.

``poses`` maps ``"pusher"`` and ``"t_block"`` to ``position (3,)`` and ``quaternion (4,)``
(``[w, x, y, z]``). Bodies not in ``poses`` keep the static pose stored with the scene.

#### `GaussianSplatRenderer.bind_backend(self, backend)`

Attach the physics backend: camera parameters and, without a ``.ply``, a procedural scene.

#### `GaussianSplatRenderer.bind_body_gaussians(self, body_name, gaussian_indices)`

Register canonical Gaussian indices controlled by ``body_name``'s SE(3) pose.

#### `GaussianSplatRenderer.render(self, poses, width=128, height=128, camera='top_cam')`

Render an ``(height, width, 3)`` uint8 RGB observation given scene poses.

#### `GaussianSplatRenderer.update_scene(self, poses)`

Validate and cache latest rigid-body poses before splat rasterization.

#### `GaussianSplatRenderer.world_gaussians(self, poses)`

Means (N, 3) and covariances (N, 3, 3) in the world frame for these body poses.

### class `ModoEnv()`

Base Gymnasium interface for Modo neuro-physical simulation tasks.

### class `ModoPushTEnv(render_mode=None, render_backend='mujoco', obs_mode='rgb_state', width=128, height=128, camera_name='top_cam', n_substeps=10, success_coverage=0.95, action_mode='delta', goal_bonus=10.0, xml_path=None, renderer=None, renderer_kwargs=None, reset_mode='default', occluders=0, occluder_size=(0.1, 0.25), camera_shift=0.0, camera_yaw=0.0, mass_range=None, friction_range=None, action_repeat=1, action_delay=0, action_drop=0.0, actuator=None, gs_scene=None)`

CPU-runnable MuJoCo tabletop Push-T manipulation environment.

Observation space:
  - ``obs_mode="rgb_state"`` (default):
      ``Dict({"rgb": Box(0, 255, (128, 128, 3), uint8), "state": Box(-inf, inf, (11,), float32)})``
  - ``obs_mode="state"`` (headless state-only benchmarking):
      ``Dict({"state": Box(-inf, inf, (11,), float32)})``
  - ``obs_mode="rgb_gs"`` [EXPERIMENTAL], with ``gs_scene="scene.ply"``: as ``rgb_state``, but ``rgb`` is
      rendered from that fitted 3D Gaussian Splatting scene (``modo_sim.render.gs_renderer``, needs PyTorch).
      Default rendering is unchanged.

Action space:
  - ``Box(-1.0, 1.0, (2,), float32)``.
    ``action_mode="delta"`` (default): pusher target = current position + action * 0.02 m.
    ``action_mode="position"``: absolute pusher target, ``[-1, 1]`` spans the workspace.

``info`` always contains ``is_success``, ``coverage`` and ``iou`` (LeRobot-compatible).

Image options (off by default, the frames are then unchanged):
  - ``occluders=N``: N grey rectangles drawn over every ``rgb`` frame, each side a fraction ``occluder_size``
    (default 0.1 to 0.25) of the image. They are placed per episode from the reset seed and stay fixed for
    the episode. States and physics do not change.
  - ``camera_shift=d``, ``camera_yaw=deg``: per episode the camera moves up to ``d`` metres in the table plane
    and turns up to ``deg`` degrees about its axis, from the reset seed (``info["camera_offset"]``). States
    and physics do not change.

#### `ModoPushTEnv.close(self)`

After the user has finished using the environment, close contains the code necessary to "clean up" the environment.

This is critical for closing rendering windows, database or HTTP connections.
Calling ``close`` on an already closed environment has no effect and won't raise an error.

#### `ModoPushTEnv.get_object_poses(self)`

Return world-frame SE(3) poses for ``pusher`` and ``t_block``.

#### `ModoPushTEnv.render(self)`

Compute the render frames as specified by :attr:`render_mode` during the initialization of the environment.

The environment's :attr:`metadata` render modes (`env.metadata["render_modes"]`) should contain the possible
ways to implement the render modes. In addition, list versions for most render modes is achieved through
`gymnasium.make` which automatically applies a wrapper to collect rendered frames.

Note:
    As the :attr:`render_mode` is known during ``__init__``, the objects used to render the environment state
    should be initialised in ``__init__``.

By convention, if the :attr:`render_mode` is:

- None (default): no render is computed.
- "human": The environment is continuously rendered in the current display or terminal, usually for human consumption.
  This rendering should occur during :meth:`step` and :meth:`render` doesn't need to be called. Returns ``None``.
- "rgb_array": Return a single frame representing the current state of the environment.
  A frame is a ``np.ndarray`` with shape ``(x, y, 3)`` representing RGB values for an x-by-y pixel image.
- "ansi": Return a strings (``str``) or ``StringIO.StringIO`` containing a terminal-style text representation
  for each time step. The text can include newlines and ANSI escape sequences (e.g. for colors).
- "rgb_array_list" and "ansi_list": List based version of render modes are possible (except Human) through the
  wrapper, :py:class:`gymnasium.wrappers.RenderCollection` that is automatically applied during ``gymnasium.make(..., render_mode="rgb_array_list")``.
  The frames collected are popped after :meth:`render` is called or :meth:`reset`.

Note:
    Make sure that your class's :attr:`metadata` ``"render_modes"`` key includes the list of supported modes.

.. versionchanged:: 0.25.0

    The render function was changed to no longer accept parameters, rather these parameters should be specified
    in the environment initialised, i.e., ``gymnasium.make("CartPole-v1", render_mode="human")``

#### `ModoPushTEnv.reset(self, *, seed=None, options=None)`

Resets the environment to an initial internal state, returning an initial observation and info.

This method generates a new starting state often with some randomness to ensure that the agent explores the
state space and learns a generalised policy about the environment. This randomness can be controlled
with the ``seed`` parameter otherwise if the environment already has a random number generator and
:meth:`reset` is called with ``seed=None``, the RNG is not reset.

Therefore, :meth:`reset` should (in the typical use case) be called with a seed right after initialization and then never again.

For Custom environments, the first line of :meth:`reset` should be ``super().reset(seed=seed)`` which implements
the seeding correctly.

.. versionchanged:: v0.25

    The ``return_info`` parameter was removed and now info is expected to be returned.

Args:
    seed (optional int): The seed that is used to initialize the environment's PRNG (`np_random`) and
        the read-only attribute `np_random_seed`.
        If the environment does not already have a PRNG and ``seed=None`` (the default option) is passed,
        a seed will be chosen from some source of entropy (e.g. timestamp or /dev/urandom).
        However, if the environment already has a PRNG and ``seed=None`` is passed, the PRNG will *not* be reset
        and the env's :attr:`np_random_seed` will *not* be altered.
        If you pass an integer, the PRNG will be reset even if it already exists.
        Usually, you want to pass an integer *right after the environment has been initialized and then never again*.
        Please refer to the minimal example above to see this paradigm in action.
    options (optional dict): Additional information to specify how the environment is reset (optional,
        depending on the specific environment)

Returns:
    observation (ObsType): Observation of the initial state. This will be an element of :attr:`observation_space`
        (typically a numpy array) and is analogous to the observation returned by :meth:`step`.
    info (dictionary):  This dictionary contains auxiliary information complementing ``observation``. It should be analogous to
        the ``info`` returned by :meth:`step`.

Note:
    As with :meth:`step`, the returned observation and info must be new data rather than a
    buffer that a previous call already returned and that this call has mutated in place.

#### `ModoPushTEnv.step(self, action)`

Run one timestep of the environment's dynamics using the agent actions.

When the end of an episode is reached (``terminated or truncated``), it is necessary to call :meth:`reset` to
reset this environment's state for the next episode.

.. versionchanged:: 0.26

    The Step API was changed removing ``done`` in favor of ``terminated`` and ``truncated`` to make it clearer
    to users when the environment had terminated or truncated which is critical for reinforcement learning
    bootstrapping algorithms.

Args:
    action (ActType): an action provided by the agent to update the environment state.

Returns:
    observation (ObsType): An element of the environment's :attr:`observation_space` as the next observation due to the agent actions.
        An example is a numpy array containing the positions and velocities of the pole in CartPole.
    reward (SupportsFloat): The reward as a result of taking the action.
    terminated (bool): Whether the agent reaches the terminal state (as defined under the MDP of the task)
        which can be positive or negative. An example is reaching the goal state or moving into the lava from
        the Sutton and Barto Gridworld. If true, the user needs to call :meth:`reset`.
    truncated (bool): Whether the truncation condition outside the scope of the MDP is satisfied.
        Typically, this is a timelimit, but could also be used to indicate an agent physically going out of bounds.
        Can be used to end the episode prematurely before a terminal state is reached.
        If true, the user needs to call :meth:`reset`.
    info (dict): Contains auxiliary diagnostic information (helpful for debugging, learning, and logging).
        This might, for instance, contain: metrics that describe the agent's performance state, variables that are
        hidden from observations, or individual reward terms that are combined to produce the total reward.
        In OpenAI Gym <v26, it contains "TimeLimit.truncated" to distinguish truncation and termination,
        however this is deprecated in favour of returning terminated and truncated variables.
    done (bool): (Deprecated) A boolean value for if the episode has ended, in which case further :meth:`step` calls will
        return undefined results. This was removed in OpenAI Gym v26 in favor of terminated and truncated attributes.
        A done signal may be emitted for different reasons: Maybe the task underlying the environment was solved successfully,
        a certain timelimit was exceeded, or the physics simulation has entered an invalid state.

Note:
    Users commonly keep the data from every timestep, most obviously in a replay or rollout buffer, so each
    call must return new observation and info objects rather than modifying and returning the same buffer.
    :func:`gymnasium.utils.env_checker.check_env` checks this.

### class `MuJoCoRenderer(backend)`

CPU/OpenGL rasterization renderer backed by ``MujocoBackend``.

#### `MuJoCoRenderer.render(self, poses, width=128, height=128, camera='top_cam')`

Render an ``(height, width, 3)`` uint8 RGB observation given scene poses.

### class `MujocoBackend(xml_path=None, action_scale=0.02, workspace_limit=0.315, default_width=128, default_height=128)`

Deterministic MuJoCo simulation wrapper for tabletop Push-T manipulation.

Exposes a clean physics + pose contract (`get_object_poses`) so downstream
neural world models and 3D Gaussian Splatting (3DGS) renderers can bind
directly to rigid-body world poses without touching MuJoCo internals.

#### `MujocoBackend.apply_action(self, action, data=None, mode='delta')`

Set pusher position targets from a normalized planar action.

``mode="delta"``: target = current pusher position + ``action * action_scale``.
``mode="position"``: ``action`` is the absolute target, normalized so that
``[-1, 1]`` spans ``[-workspace_limit, workspace_limit]`` (Diffusion-Policy style).

``data`` defaults to the live simulation; planners pass a scratch ``MjData``
copy so imagined rollouts use exactly the same action semantics.

#### `MujocoBackend.close(self)`

Release offscreen OpenGL resources if allocated.

#### `MujocoBackend.coverage_from_pose(self, t_xy, t_yaw)`

``(coverage, iou)`` for a hypothetical T-block pose (used by planners).

#### `MujocoBackend.coverage_metrics(self)`

Return ``(coverage, iou)`` of the T-block footprint against the target T-zone.

``coverage`` is the fraction of the target area covered by the block (the
usual Push-T score); ``iou`` is intersection over union.

#### `MujocoBackend.delta_to_position(self, pusher_xy, delta_action)`

Convert delta actions (at pusher positions ``pusher_xy``) to normalized position actions.

Works on single actions ``(2,)`` or batches ``(N, 2)``; the result commands
exactly the same actuator target as the delta action did.

#### property `MujocoBackend.dt`

Single MuJoCo integrator timestep in seconds.

#### `MujocoBackend.get_object_poses(self)`

Return world-frame SE(3) poses for tracked dynamic bodies.

Returns:
    Mapping from body name (``"pusher"``, ``"t_block"``) to:
      - ``"position"``: ``np.ndarray`` of shape ``(3,)`` (XYZ in meters)
      - ``"quaternion"``: ``np.ndarray`` of shape ``(4,)`` (``[w, x, y, z]``)

#### `MujocoBackend.get_proprio_state(self)`

Return robot proprioceptive state ``[pusher_x, pusher_y, pusher_vx, pusher_vy]``.

#### `MujocoBackend.get_t_block_state(self)`

Return ``(xy_pos (2,), yaw, vel_xy_wz (3,))`` for the movable T-block.

#### `MujocoBackend.get_target_pose(self)`

Return target T-zone ``(xy_pos (2,), yaw)``.

#### `MujocoBackend.patch_friction_scale(self, data=None)`

Mean friction-patch factor under the block (1.0 off the patches and in scenes without patches).

#### `MujocoBackend.render_rgb(self, width=128, height=128, camera='top_cam')`

Render an ``(height, width, 3)`` uint8 RGB image from ``camera``.

#### `MujocoBackend.reset(self, seed=None)`

Reset simulation state deterministically from ``seed``.

``self.reset_mode`` (default ``"default"``) picks the start distribution. ``"wide"`` (opt-in, for
out-of-distribution start states, issue #149) keeps the same table area but draws the block at least
10 cm from the target and turned more than 90 degrees, and the pusher at least 18 cm from the block.
The default draws are unchanged.

#### `MujocoBackend.set_start_pose(self, t_x, t_y, t_yaw, pusher_x, pusher_y)`

Put the block and the pusher at a given start (at rest), as :meth:`reset` does for a drawn one.

#### `MujocoBackend.step(self, action, n_substeps=10, data=None, mode='delta')`

Advance physics by ``n_substeps`` using a normalized planar action.

#### `MujocoBackend.t_contains(self, points_block, margin=0.0)`

Boolean mask of block-frame points inside the T footprint (grown by ``margin``).

### `__version__`

Value: `'0.10.0'`

### `make_vec(num_envs=8, vectorization_mode='async', env_id='ModoPushT-v0', **env_kwargs)`

Create ``num_envs`` copies of a Modo environment behind one batched API.

Extra keyword arguments (``obs_mode``, ``success_coverage``, ``max_episode_steps``,
...) go to every copy. Finished copies reset themselves automatically.

## `modo_sim.env`

### `modo_sim.env.ModoEnv`

The same object as `modo_sim.ModoEnv`.

### class `ModoPickPlaceEnv(render_mode=None, obs_mode='state', width=128, height=128, camera_name='top_cam', n_substeps=40, xml_path=None, release_width=0.03)`

Lift the cube onto the green platform.

Action ``Box(-1, 1, (4,))``: hand target moves ``action[:3] * 1 cm``; ``action[3]`` sets the gripper,
-1 closed and +1 fully open. The platform is 3 cm tall, so pushing the cube does not solve the task.

Observation: ``{"state": (13,)}`` and, with ``obs_mode="rgb_state"``, ``{"rgb": (H, W, 3) uint8}``.
``info`` has ``is_success``, ``placed`` (cube resting on the platform), ``lifted``, ``cube_to_target`` and
``progress`` (continuous, 0 at the start and 1 when placed; the Fidelity Benchmark score).

#### `ModoPickPlaceEnv.close(self)`

After the user has finished using the environment, close contains the code necessary to "clean up" the environment.

This is critical for closing rendering windows, database or HTTP connections.
Calling ``close`` on an already closed environment has no effect and won't raise an error.

#### `ModoPickPlaceEnv.render(self)`

Compute the render frames as specified by :attr:`render_mode` during the initialization of the environment.

The environment's :attr:`metadata` render modes (`env.metadata["render_modes"]`) should contain the possible
ways to implement the render modes. In addition, list versions for most render modes is achieved through
`gymnasium.make` which automatically applies a wrapper to collect rendered frames.

Note:
    As the :attr:`render_mode` is known during ``__init__``, the objects used to render the environment state
    should be initialised in ``__init__``.

By convention, if the :attr:`render_mode` is:

- None (default): no render is computed.
- "human": The environment is continuously rendered in the current display or terminal, usually for human consumption.
  This rendering should occur during :meth:`step` and :meth:`render` doesn't need to be called. Returns ``None``.
- "rgb_array": Return a single frame representing the current state of the environment.
  A frame is a ``np.ndarray`` with shape ``(x, y, 3)`` representing RGB values for an x-by-y pixel image.
- "ansi": Return a strings (``str``) or ``StringIO.StringIO`` containing a terminal-style text representation
  for each time step. The text can include newlines and ANSI escape sequences (e.g. for colors).
- "rgb_array_list" and "ansi_list": List based version of render modes are possible (except Human) through the
  wrapper, :py:class:`gymnasium.wrappers.RenderCollection` that is automatically applied during ``gymnasium.make(..., render_mode="rgb_array_list")``.
  The frames collected are popped after :meth:`render` is called or :meth:`reset`.

Note:
    Make sure that your class's :attr:`metadata` ``"render_modes"`` key includes the list of supported modes.

.. versionchanged:: 0.25.0

    The render function was changed to no longer accept parameters, rather these parameters should be specified
    in the environment initialised, i.e., ``gymnasium.make("CartPole-v1", render_mode="human")``

#### `ModoPickPlaceEnv.reset(self, *, seed=None, options=None)`

Resets the environment to an initial internal state, returning an initial observation and info.

This method generates a new starting state often with some randomness to ensure that the agent explores the
state space and learns a generalised policy about the environment. This randomness can be controlled
with the ``seed`` parameter otherwise if the environment already has a random number generator and
:meth:`reset` is called with ``seed=None``, the RNG is not reset.

Therefore, :meth:`reset` should (in the typical use case) be called with a seed right after initialization and then never again.

For Custom environments, the first line of :meth:`reset` should be ``super().reset(seed=seed)`` which implements
the seeding correctly.

.. versionchanged:: v0.25

    The ``return_info`` parameter was removed and now info is expected to be returned.

Args:
    seed (optional int): The seed that is used to initialize the environment's PRNG (`np_random`) and
        the read-only attribute `np_random_seed`.
        If the environment does not already have a PRNG and ``seed=None`` (the default option) is passed,
        a seed will be chosen from some source of entropy (e.g. timestamp or /dev/urandom).
        However, if the environment already has a PRNG and ``seed=None`` is passed, the PRNG will *not* be reset
        and the env's :attr:`np_random_seed` will *not* be altered.
        If you pass an integer, the PRNG will be reset even if it already exists.
        Usually, you want to pass an integer *right after the environment has been initialized and then never again*.
        Please refer to the minimal example above to see this paradigm in action.
    options (optional dict): Additional information to specify how the environment is reset (optional,
        depending on the specific environment)

Returns:
    observation (ObsType): Observation of the initial state. This will be an element of :attr:`observation_space`
        (typically a numpy array) and is analogous to the observation returned by :meth:`step`.
    info (dictionary):  This dictionary contains auxiliary information complementing ``observation``. It should be analogous to
        the ``info`` returned by :meth:`step`.

Note:
    As with :meth:`step`, the returned observation and info must be new data rather than a
    buffer that a previous call already returned and that this call has mutated in place.

#### `ModoPickPlaceEnv.step(self, action)`

Run one timestep of the environment's dynamics using the agent actions.

When the end of an episode is reached (``terminated or truncated``), it is necessary to call :meth:`reset` to
reset this environment's state for the next episode.

.. versionchanged:: 0.26

    The Step API was changed removing ``done`` in favor of ``terminated`` and ``truncated`` to make it clearer
    to users when the environment had terminated or truncated which is critical for reinforcement learning
    bootstrapping algorithms.

Args:
    action (ActType): an action provided by the agent to update the environment state.

Returns:
    observation (ObsType): An element of the environment's :attr:`observation_space` as the next observation due to the agent actions.
        An example is a numpy array containing the positions and velocities of the pole in CartPole.
    reward (SupportsFloat): The reward as a result of taking the action.
    terminated (bool): Whether the agent reaches the terminal state (as defined under the MDP of the task)
        which can be positive or negative. An example is reaching the goal state or moving into the lava from
        the Sutton and Barto Gridworld. If true, the user needs to call :meth:`reset`.
    truncated (bool): Whether the truncation condition outside the scope of the MDP is satisfied.
        Typically, this is a timelimit, but could also be used to indicate an agent physically going out of bounds.
        Can be used to end the episode prematurely before a terminal state is reached.
        If true, the user needs to call :meth:`reset`.
    info (dict): Contains auxiliary diagnostic information (helpful for debugging, learning, and logging).
        This might, for instance, contain: metrics that describe the agent's performance state, variables that are
        hidden from observations, or individual reward terms that are combined to produce the total reward.
        In OpenAI Gym <v26, it contains "TimeLimit.truncated" to distinguish truncation and termination,
        however this is deprecated in favour of returning terminated and truncated variables.
    done (bool): (Deprecated) A boolean value for if the episode has ended, in which case further :meth:`step` calls will
        return undefined results. This was removed in OpenAI Gym v26 in favor of terminated and truncated attributes.
        A done signal may be emitted for different reasons: Maybe the task underlying the environment was solved successfully,
        a certain timelimit was exceeded, or the physics simulation has entered an invalid state.

Note:
    Users commonly keep the data from every timestep, most obviously in a replay or rollout buffer, so each
    call must return new observation and info objects rather than modifying and returning the same buffer.
    :func:`gymnasium.utils.env_checker.check_env` checks this.

### `modo_sim.env.ModoPushTEnv`

The same object as `modo_sim.ModoPushTEnv`.

### class `PickPlaceExpert(eps=0.0, seed=None)`

Scripted pick-and-place from the state: reach, descend, close, lift, carry, lower, release.

``eps`` replaces that fraction of actions with random ones, as for the Push-T planner family.

#### `PickPlaceExpert.reset(self)`

Start a new episode: go back to the first phase (reach above the cube).

### `scene_path(env_id)`

MJCF scene of a registered Modo task (``None`` means the default Push-T scene).

## `modo_sim.vector`

### `modo_sim.vector.make_vec`

The same object as `modo_sim.make_vec`.

## `modo_sim.experts`

### class `PushTExpert(backend, push_depths=(0.002, 0.005, 0.01, 0.025, 0.06, 0.12), fine_threshold=0.03, clearance=0.15, angle_weight=0.15, step_penalty=0.0004, n_substeps=10, workers=None)`

Privileged push-primitive planner that solves ModoPushT-v0.

Usage::

    env = gym.make("ModoPushT-v0", obs_mode="state")
    obs, info = env.reset(seed=0)
    expert = PushTExpert(env.unwrapped.backend)
    action = expert(obs)

#### `PushTExpert.reset(self)`

Forget any partly executed plan (call after ``env.reset``).

### `t_outline_contacts(boxes, spacing=0.05, inset=0.15)`

Contact points and outward normals on the outer outline of a union of boxes.

Points on a box side that fall inside another box (shared, interior edges) are
dropped, so only the exposed outline of the T is used.

## `modo_sim.data`

### class `EpisodeStats(seed, steps, success, final_coverage, contact_fraction, path)`

EpisodeStats(seed: 'int', steps: 'int', success: 'bool', final_coverage: 'float', contact_fraction: 'float', path: 'str')

### class `RandomInteractionPolicy(backend, rng, p_push=0.7, p_poke=0.2, goal_radius=0.1, hold_steps=(6, 20), noise=0.15, push_speed=0.35)`

Scripted random pushing that keeps the block in view and in contact.

The policy follows a queue of waypoints. When the queue is empty it draws one of:

* a **push** (probability ``p_push``): pick a random goal near the middle of the
  table, go behind the block (opposite the goal), then drive through the block
  towards the goal. This moves the block around while keeping it in view;
* a **poke** (probability ``p_poke``): a random point on or near the block;
* a **wander**: a random point anywhere in the workspace.

Pushes run at ``push_speed`` (a fraction of full speed) so the block is shoved
gently rather than knocked across the table. Actions steer towards the current
waypoint, with Gaussian noise added.

### `branch_starts(n_expert_steps, n_branches, rng)`

``n_branches`` distinct expert steps in [0, n_expert_steps) to branch from, sorted (all if fewer).

### `collect_episode(seed, policy='random', max_steps=200, out_dir=None, env_kwargs=None, env_id='ModoPushT-v0')`

Run one episode with ``policy`` ("random" or "expert") and optionally save it.

The episode is fully determined by ``seed``. ``contact_fraction`` is the share
of steps in which the block moved by more than 1 mm.

### `collect_expert_branches(seed, n_branches=10, branch_len=15, noise=0.3, expert_steps=300, out_dir=None, first_id=None, env_id='ModoPushT-v0')`

Short branches of perturbed expert actions, started from states the scripted expert visits.

1. The expert runs from ``reset(seed)`` for up to ``expert_steps`` steps (it stops when it succeeds).
2. ``n_branches`` distinct steps of that run are drawn (generator seeded with ``seed``).
3. For each, the episode is reset with ``seed`` and the expert's actions are replayed up to that step, so
   the branch starts from exactly the state the expert visited. Then, for ``branch_len`` steps, a freshly
   planning expert gives an action, Gaussian noise of standard deviation ``noise`` is added to it, and the
   result is clipped to [-1, 1].

Each branch is one episode in the usual format (``branch_len`` actions, ``branch_len + 1`` frames), saved as
``episode_path(out_dir, first_id + j)``; ``first_id`` defaults to ``seed * n_branches``. Everything is fixed
by ``seed`` and the settings.

### `episode_files(out_dir)`

Every episode file of a dataset folder (``chunk_*/episode_*.npz``), sorted.

### `episode_path(out_dir, seed)`

Where episode ``seed`` is stored: ``out_dir/chunk_XXX/episode_XXXXXX.npz``.

Episodes are grouped 1,000 per sub-folder because the Hugging Face Hub allows
at most 10,000 files per folder.

### `load_episode(path)`

Load one saved episode as a dict of arrays.

### `verify_manifest(out_dir)`

Problems found by checking every episode file against ``manifest.json`` (empty when all match).

A file listed but missing, a file whose size or hash differs, and an episode file not listed are each
reported. A folder without a manifest gives one problem. Datasets without a manifest still load as before:
nothing else reads it.

### `write_manifest(out_dir)`

Write ``manifest.json``: the SHA-256 and size of every episode file, keyed by its path in the folder.

## `modo_sim.seeding`

### `numpy_rng(seed, *stream)`

``np.random.default_rng(seed)``, or ``np.random.default_rng([seed, *stream])`` with stream labels.

Both forms are the generators the package already builds, so routing a call through here never changes
its numbers.

### `seed_everything(seed)`

Seed the global generators of Python's ``random``, NumPy's legacy API and PyTorch (if installed).

Code in this package does not draw from the first two; they are seeded for third-party libraries.
``torch.manual_seed(seed)`` gives the same PyTorch stream as calling it directly, so swapping one for the
other does not change a training run. Returns which libraries were seeded.

### `stream_seed(seed, *stream)`

A 63-bit integer seed for an independent sub-stream of ``seed`` (``stream`` are integer labels).

``stream_seed(seed)`` with no labels is ``seed`` itself, so existing seeds keep their meaning. With labels
the value comes from ``numpy.random.SeedSequence``, so ``stream_seed(7, 1)`` and ``stream_seed(7, 2)`` are
unrelated rather than neighbours.

### `torch_generator(seed, *stream, device='cpu')`

A ``torch.Generator`` seeded with :func:`stream_seed` ``(seed, *stream)``, for ``generator=`` arguments.

## `modo_sim.deprecation`

### `deprecated(*, since, new=None, removal=None)`

Decorator for a deprecated function or class: warns on every call (for a class, on construction).

### `deprecation_message(old, *, since, new=None, removal=None)`

The standard text of a deprecation warning: what is deprecated, since when, what to use, and when it goes.

### `moved_attributes(module, moved, *, since, removal=None)`

A module ``__getattr__`` that serves names which moved, with a warning: ``{"Old": "pkg.mod.New"}``.

### `warn_deprecated(old, *, since, new=None, removal=None, stacklevel=2)`

Raise the ``DeprecationWarning`` for ``old`` at the caller of the function that calls this.

## `modo_sim.bench.world_model_api`

### class `ArmPhysicsOracle(true_velocity=False)`

Physics oracle of ``ModoArmPushT-v0`` [EXPERIMENTAL]: the arm task's own simulator, inverse kinematics included.

The 11-D state does not hold the arm's joints, so when the first context frame is an episode's start (all
velocities zero, as after ``reset``) the oracle rebuilds the start exactly as ``ModoArmPushTEnv.reset`` does
(block and tool from that state, arm joints by the same inverse kinematics) and replays the context actions.
A later hand-over starts from the last context state with the arm placed by inverse kinematics at rest,
which is close but not exact.

#### `ArmPhysicsOracle.reset(self, frames, actions, states=None)`

See ``WorldModelAPI.reset``: context frames and actions -> context poses (K, 6).

#### `ArmPhysicsOracle.step(self, action)`

See ``WorldModelAPI.step``: one delta action (2,) -> next pose (6,).

### class `FrameModel(predictor)`

Scores a world model that predicts images instead of poses (Push-T only).

``predictor`` needs ``reset(frames, actions)`` (the same context as ``WorldModelAPI.reset``) and
``step(action) -> (128, 128, 3) uint8 frame``, plus ``context`` and ``name``. Every frame, real or
imagined, is read with the standard pose reader (``modo_sim.bench.pose_reader``), so all image models are
read the same way; the ``oracle-readout`` reference shows the reader's own error on true frames.

#### `FrameModel.reset(self, frames, actions, states=None)`

See ``WorldModelAPI.reset``: the context poses are read from the real context frames.

#### `FrameModel.step(self, action)`

See ``WorldModelAPI.step``: the predicted frame is read with the standard pose reader.

### class `FrozenWorld()`

Lower bound: the pusher follows its commands but the T-block never moves.

#### `FrozenWorld.reset(self, frames, actions, states=None)`

See ``WorldModelAPI.reset``: context frames and actions -> context poses (K, 6).

#### `FrozenWorld.step(self, action)`

See ``WorldModelAPI.step``: one delta action (2,) -> next pose (6,).

### class `ModoWorldModelV0(path, device='cpu')`

Adapter for checkpoints of ``modo_sim.neural.world_model.ModoWorldModel``.

#### `ModoWorldModelV0.reset(self, frames, actions, states=None)`

See ``WorldModelAPI.reset``: context frames and actions -> context poses (K, 6).

#### `ModoWorldModelV0.reset_batch(self, frames, actions, states=None)`

Batched ``reset``: frames (B, K, 128, 128, 3), actions (B, K-1, 2) -> poses (B, K, 6).

#### `ModoWorldModelV0.step(self, action)`

See ``WorldModelAPI.step``: one delta action (2,) -> next pose (6,).

#### `ModoWorldModelV0.step_batch(self, actions)`

Batched ``step``: actions (B, 2) -> poses (B, 6).

#### `ModoWorldModelV0.velocity(self)`

Predicted velocities (5,) at the newest step: pusher vx, vy, T vx, vy, yaw rate.

#### `ModoWorldModelV0.velocity_batch(self)`

Batched ``velocity``: (B, 5).

### class `NoisyVelocityOracle(xml_path=None, scale=1.0)`

Physics oracle whose policies see the true velocities plus white noise of finite-difference size.

Finite-difference velocities (what ``oracle`` gives the policies) err in two ways: by how much, and in a
pattern, since a difference over the last 20 ms lags the true velocity. This oracle keeps the size and
removes the pattern: after each step it reports the simulator's velocities plus independent Gaussian noise
whose standard deviation per component is the root mean square of the finite-difference error measured in
physics on training seeds (``modo_sim/bench/fd_velocity_error.json``, ``benchmarks/fd_velocity_error.py``).
``scale`` multiplies that size. The noise is drawn from a generator seeded by the episode's start state, so
a run is reproducible. Its verdicts, set against ``oracle`` and ``oracle-true-velocity``, show whether the
verdict loss with finite differences comes from the size of the velocity error or from its form.

#### `NoisyVelocityOracle.reset(self, frames, actions, states=None)`

See ``WorldModelAPI.reset``: context frames and actions -> context poses (K, 6).

#### `NoisyVelocityOracle.velocity(self)`

Pusher vx, vy, block vx, vy (m/s), yaw rate (rad/s): the simulator's, plus the matched noise.

### `POSE_IDX`

A `list`.

### class `PartVelocityOracle(xml_path=None, part='both')`

Physics oracle whose policies see true velocities for one part and finite differences for the other.

The velocity channel has two parts: the pusher's velocity and the block's (vx, vy and yaw rate). ``part``
says which get the simulator's own velocities: ``none`` (both finite differences, as ``oracle``), ``pusher``,
``block`` or ``both`` (as ``oracle-true-velocity``). The finite-difference part is computed exactly as the
benchmark does for ``oracle``, from the last two poses over one control step. All four settings run through
this one code path, so the 2 x 2 comparison of issue #374 differs in nothing but the velocities.

#### `PartVelocityOracle.reset(self, frames, actions, states=None)`

See ``WorldModelAPI.reset``: context frames and actions -> context poses (K, 6).

#### `PartVelocityOracle.step(self, action)`

See ``WorldModelAPI.step``: one delta action (2,) -> next pose (6,).

#### `PartVelocityOracle.velocity(self)`

Pusher vx, vy, block vx, vy (m/s), yaw rate (rad/s): true for ``part``, finite differences otherwise.

### class `PhysicsOracle(xml_path=None, true_velocity=False)`

Upper bound: MuJoCo itself, started from the true state of the last context frame.

It should agree with ground truth almost perfectly; any residual disagreement measures
the benchmark's own noise (actuator state not carried over, delta-action clipping).

#### `PhysicsOracle.full_state(self)`

The 11-D state (pusher x, y, vx, vy; T x, y, cos, sin, vx, vy, w) of the oracle's simulator.

#### `PhysicsOracle.reset(self, frames, actions, states=None)`

See ``WorldModelAPI.reset``: context frames and actions -> context poses (K, 6).

#### `PhysicsOracle.step(self, action)`

See ``WorldModelAPI.step``: one delta action (2,) -> next pose (6,).

### class `ReadoutOracle(xml_path=None)`

Physics oracle seen through the standard pose reader: MuJoCo frames, read like any image model's.

Its distance from the plain oracle is the error the reader adds, the floor for ``FrameModel`` scores.

#### `ReadoutOracle.reset(self, frames, actions, states=None)`

See ``WorldModelAPI.reset``: the simulator starts from the true state; poses are read from frames.

#### `ReadoutOracle.step(self, action)`

See ``WorldModelAPI.step``: one physics step, then the rendered frame is read.

### class `StateContext(inner)`

[EXPERIMENTAL] State-context track (issue #254): hands the true context states to a state-based model.

Model-based RL dynamics models (PETS and MBPO ensembles, latent models on states) work on states, not images.
A model for the state track sets ``state_context = True`` and reads ``states`` (K, 11) in ``reset``; frames are
passed too and may be ignored. Everything after the hand-over is as on the image track: the model only gets
delta actions and returns poses. ``load_world_model("state:package.module:Class")`` wraps such a model in this
class, which receives the context states (``privileged``) and adds ``+state_context`` to the model's name, so a
state-track result is never mistaken for an image-track one. These are not leaderboard tracks.

#### `StateContext.reset(self, frames, actions, states=None)`

Context frames, actions and the true context states (K, 11) -> context poses (K, 6).

#### `StateContext.step(self, action)`

See ``WorldModelAPI.step``.

#### `StateContext.velocity(self)`

The wrapped model's velocities, when it predicts them.

### class `WorldModelAPI()`

Base class. Subclass it, set ``name`` and ``context``, implement ``reset`` and ``step``.

#### `WorldModelAPI.full_state(self)`

The true 11-D state after the last ``step``; needed only when ``true_velocity`` is True (oracles).

#### `WorldModelAPI.full_state_batch(self)`

Batched ``full_state``: (B, 11), one row per episode of the fallback batch.

#### `WorldModelAPI.reset(self, frames, actions, states=None)`

Start an imagined episode from the first ``context`` real observations.

``frames``: (K, 128, 128, 3) uint8 overhead camera images, K = ``context``.
``actions``: (K-1, 2) delta actions executed between those frames, in [-1, 1] (1.0 = 2 cm).
``states``: (K, 11) true states, given only when ``privileged`` is True.
Returns the poses of the K context frames, (K, 6): pusher x, y, block x, y (metres) and the
cosine and sine of the block's yaw.

#### `WorldModelAPI.reset_batch(self, frames, actions, states=None)`

frames (B, K, 128, 128, 3), actions (B, K-1, 2), states (B, K, 11) or None -> poses (B, K, 6).

#### `WorldModelAPI.step(self, action)`

Imagine one 20 ms step for a delta action (2,) in [-1, 1]; return the next pose (6,) as in ``reset``.

#### `WorldModelAPI.step_batch(self, actions)`

actions (B, 2) -> poses (B, 6).

#### `WorldModelAPI.velocity(self)`

Predicted velocities (5,) after the last ``step``: pusher vx, vy, block vx, vy (m/s), yaw rate (rad/s).

#### `WorldModelAPI.velocity_batch(self)`

Batched ``velocity``: (B, 5), one row per episode of the fallback batch.

### `import_model_module(name)`

``importlib.import_module(name)``, also finding modules in the current working folder.

``python -m modo_sim.cli`` has the working folder on ``sys.path`` but the ``modo-eval`` console script does
not, so a ``package.module:Class`` next to the user (for example ``benchmarks.external...`` in a checkout)
would only import one way. The folder is appended (lowest priority) for this import only, and only if it is
not on the path already.

### `load_world_model(spec, device='cpu', env_id='ModoPushT-v0')`

``oracle`` | ``oracle-true-velocity`` | ``oracle-velocity:{none,pusher,block,both}`` |
``oracle-noisy-velocity[:SCALE]`` | ``oracle-readout`` | ``frozen`` | ``path/to/wm.pt`` |
``package.module:ClassName`` | ``frames:package.module:ClassName`` (an image-predicting model, read with the
standard pose reader; Push-T only).

``env_id`` only matters for the physics oracle, which simulates that task's scene. ``hf://owner/repo/path/wm.pt``
(optionally ``@revision``) downloads a checkpoint from the Hugging Face Hub and loads it like a local file.
``state:package.module:ClassName`` loads a state-based model for the [EXPERIMENTAL] state-context track
(``StateContext``). ``plugin:NAME`` (or a bare ``NAME``) loads a model that another installed package registers
under the ``modo_sim.world_models`` entry point (``modo_sim.plugins``). ``recorded:FOLDER`` replays rollouts
recorded elsewhere with ``modo_sim.bench.recorded.Recorder``, refusing any that do not match the run.

## `modo_sim.bench.metrics`

### `NEAR_TIE`

Value: `0.02`

### `SUCCESS_COVERAGE`

Value: `0.95`

### `TASK_SUCCESS_COVERAGE`

A `dict`.

### `TRIVIAL_POLICIES`

Value: `('random', 'hold')`

### `auroc(score, label)`

Area under the ROC curve for ``score`` separating ``label`` True from False, ties counted as half
(the Mann-Whitney statistic, as sklearn.metrics.roc_auc_score). NaN if either class is empty.

### `bias_lines(block)`

A short plain-language report of a ``policy_bias`` block.

### `core_metrics(rows, exclude=('random', 'hold'), tol=0.0)`

Ranking metrics on the policies that are not trivial anchors.

``rows`` are a result file's per-policy rows (``policy``, ``gt_final_coverage``, ``wm_final_coverage``).
Returns Spearman, Kendall tau-b, MMRV, pairwise agreement (pairs closer than ``tol`` left out) and the
number of policies kept. Metrics are NaN when fewer than three policies are left.

### `holm(pvalues)`

Holm-Bonferroni adjusted p-values (same order as given), each at most 1.

### `kendall_tau_b(x, y)`

Kendall's tau-b (tie-corrected, as scipy.stats.kendalltau). NaN if either side is constant.

With two untied policies, matching orders give +1 and opposite orders give -1.
Raises ValueError for unequal lengths or non-finite scores, including NaN.

### `mmrv(true, pred)`

Mean maximum rank violation (as in SIMPLER, Li et al. 2024).

Ties: two policies with equal true scores never form a violation (their gap is 0). Two policies whose
predicted scores are equal but whose true scores differ count as a violation for the truly worse one: the
model failed to separate them. This is why the frozen world, which scores every policy the same, gets a
large MMRV. The rule is unchanged since protocol v0.1, so stored MMRV values stay comparable.

For two policies, a correct order costs zero, a reversal costs the true score gap and a predicted
tie costs half that gap. Raises ValueError for non-finite scores, including NaN.

### `p_better(gt, pred_a, pred_b, n_boot=2000, seed=0, metric=None)`

Probability that model A ranks the policies more like the truth than model B does.

``gt``, ``pred_a`` and ``pred_b`` are (policies x start states) arrays of final coverage from the same
start states. Start states are resampled together for all three (a paired bootstrap); in each draw the
policies' mean scores are ranked and compared with ``metric`` (Spearman by default). Ties count half.
Returns ``p`` and the bootstrap mean of metric(A) - metric(B) with its 95% interval.

### `pairwise_agreement(true, pred, tol=0.0)`

Share of policy pairs that the prediction orders like the truth.

Pairs whose true scores differ by ``tol`` or less are treated as ties and left out, so near-tied policies
(which even physics cannot order reliably) do not count either way. NaN if no pair is left.
With two policies, the single eligible pair scores 1 for agreement and 0 for a reversal or predicted tie.
Raises ValueError for non-finite scores, including NaN, before filtering pairs.

### `pearson(x, y)`

Pearson correlation; NaN (without a NumPy warning) if either side is constant.

Constant means all values equal (max == min). ``std() == 0`` missed constants such as ``[0.4, 0.4, 0.4]``,
whose computed standard deviation is a rounding error above zero, and returned about 0 for them (issue #484).

### `pee_text(pee)`

A physics-episode equivalent for people to read: the point estimate always with its interval.

The point alone suggests more precision than the start states give (intervals are often censored at half the
start states), so the 95% interval and the share of resamples where the world model is reached at all are
appended whenever the result holds them.

### `percentile_ci(values, level=0.95)`

Percentile interval of bootstrap ``values``: ``[lo, hi]`` covering ``level``, NaNs ignored; None if no
finite value. The interval every benchmark script reports (issue #434).

### `physics_episode_equivalent(gt, wm, exclude_rows=None, n_rep=300, seed=0, metric=None, n_boot=0, boot_rep=50)`

How many physics episodes per policy the world model's ranking is worth.

``gt`` and ``wm`` are (policies x start states) arrays of final scores from the same start states.
In each repetition the start states are split in two random halves A and B. The truth is the policies'
mean physics score on A. The world model scores all of B (imagined episodes are cheap); ``physics-n``
scores ``n`` start states drawn from B, the same ones for every policy. The physics-episode equivalent
(PEE) is the smallest ``n`` whose average ``metric`` (Spearman by default) to the truth reaches the
world model's average. The truth is itself noisy, but it penalises both sides in the same way.

``exclude_rows`` drops rows (for example the trivial anchors) before the analysis. Returns ``pee`` (None
if the world model beats every ``n`` up to half the start states, see ``pee_lower_bound``), the world
model's average metric, the physics curve and its 2.5-97.5% band over repetitions. A world model whose
errors are bias, not noise, gets a small PEE however many imagined episodes it runs: averaging more
imagined episodes does not remove bias.

``n_boot > 0`` adds ``pee_ci95``: start states are resampled with replacement ``n_boot`` times and the PEE
is recomputed (``boot_rep`` repetitions each); the interval is the 2.5th to 97.5th percentile, with a
bound of None where it lies beyond half the start states (censored), and ``crossing_probability`` is the
share of resamples whose PEE is defined. It describes start-state sampling, not variation between
world-model training seeds. A resampled start state can land in both halves, which makes physics and the
world model look slightly better alike, so read the interval as approximate.

### `policy_bias(rows, n_boot=2000, alpha=0.05, seed=0, gt_key='gt_final_coverage_per_seed', wm_key='wm_final_coverage_per_seed')`

Which policies does a world model systematically over- or under-rate?

For each policy the per-start-state differences ``imagined - true`` are resampled over start states (the same
resample for every policy, ``n_boot`` times, seeded). The policy's bias is their mean; its two-sided p-value is
``min(1, 2 * min(share of resampled means <= 0, share >= 0))`` with a +1 correction; p-values are Holm-adjusted
over the policies, and a policy is significant when its adjusted p-value is below ``alpha``. Returns None when
the rows have no per-start-state scores.

### `pool_difficulty(gt, wm_means=None, tie=0.02, n_boot=500, seed=0)`

How hard a policy pool is to rank, from its (policies x start states) true scores ``gt``.

* ``true_spread_std`` and ``true_spread_range``: spread of the policies' mean true scores;
* ``near_tie_share``: share of policy pairs whose mean true scores differ by at most ``tie``;
* ``noisy_oracle_spearman``: mean Spearman between the pool's mean true scores and those of a bootstrap
  resample of its start states, i.e. the agreement reached by an evaluator whose only error is the per-episode
  noise of physics at this number of start states (1 for a pool of clearly separated policies, lower with
  near ties);
* with ``wm_means`` (a model's mean imagined scores, same order): ``spearman_relative_to_noisy_oracle``, the
  model's Spearman divided by ``noisy_oracle_spearman`` (None when that is not positive), a difficulty-adjusted
  ranking score comparable across pools.

### `pool_difficulty_of_rows(rows, exclude=('random', 'hold'))`

``pool_difficulty`` on the core pool of a result's rows (None without per-start-state scores or with fewer
than 3 core policies).

### `ppi_mean(gt_paired, wm_paired, wm_all, lam=None, cross_fit=False, n_boot=0, seed=0)`

Prediction-powered estimate of a policy's mean score (PPI++, Angelopoulos et al. 2023).

``gt_paired`` and ``wm_paired`` are physics and imagined scores on the same ``n`` start states;
``wm_all`` are imagined scores on all ``N`` start states (cheap). The estimate is
``lam * mean(wm_all) + mean(gt_paired - lam * wm_paired)``: unbiased for the physics mean for any fixed
``lam``, and with lower variance than ``mean(gt_paired)`` when episode scores of the two agree. ``lam``
defaults to the variance-optimal value fitted on the pairs, clipped to [0, 1] (0 = physics only).

Returns the estimate, ``lam``, and the variance ratio implied by the pairs (physics-only variance over
the estimate's; above 1 means the world model saves physics episodes). On Modo's Push-T files the
per-episode correlation of physics and imagined coverage is only about 0.2 to 0.5, so the saving is small.

The unbiasedness above holds for a fixed ``lam``; a ``lam`` fitted on the same pairs it is applied to is
not covered by that argument. ``cross_fit=True`` fits ``lam`` on one half of the pairs and applies it to
the other half, then swaps the halves and averages, so each half's estimate uses a ``lam`` chosen without
its own data. ``n_boot > 0`` adds ``ci95``: a percentile interval from resampling the pairs (and the
imagined-only scores) and repeating the whole procedure, the fit of ``lam`` included. The default
(``cross_fit=False``, no interval) reproduces stored numbers.

### `simpler_metrics(rows, env_id=None, exclude=())`

Ranking fidelity in the units of real-vs-sim evaluation papers (SIMPLER, Li et al. 2024): every metric on
per-policy success rates (final coverage at least the task's threshold), physics against the world model.

Returns ``spearman``, ``kendall_tau_b``, ``pearson``, ``mmrv`` and ``success_rate_mae`` with the policies and
both sets of success rates. ``rows`` are the ``policies`` of a Fidelity result; ``exclude`` drops policies by
name (for example ``TRIVIAL_POLICIES``).

### `spearman(x, y)`

Spearman rank correlation with tied values given average ranks; NaN if either side is constant.

With two untied policies, matching orders give +1 and opposite orders give -1.
Raises ValueError for unequal lengths or non-finite scores, including NaN.

### `success_coverage(env_id)`

Final-coverage threshold of a pass on ``env_id`` (0.95 unless the task has its own).

### `success_rate_mae(true, pred)`

Mean absolute error between true and predicted per-policy success rates (or any per-policy scores).
