# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Seeds (issue #449): one documented seed source, no global random state, and bit-for-bit reruns on CPU."""

from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys

import numpy as np
import pytest

from modo_sim.seeding import numpy_rng, seed_everything, stream_seed, torch_generator

ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------- helpers


def test_numpy_rng_is_the_stream_the_package_already_uses():
    assert np.array_equal(numpy_rng(5).random(8), np.random.default_rng(5).random(8))
    assert np.array_equal(numpy_rng(5, 7_000_017).random(8), np.random.default_rng([5, 7_000_017]).random(8))
    assert not np.array_equal(numpy_rng(5, 1).random(8), numpy_rng(5, 2).random(8))


def test_stream_seed():
    assert stream_seed(123) == 123   # no labels: the seed keeps its meaning
    s = {stream_seed(123, k) for k in range(100)}
    assert len(s) == 100 and all(0 <= x < 2**63 for x in s)
    assert stream_seed(123, 4) == stream_seed(123, 4) and stream_seed(123, 4) != stream_seed(124, 4)
    for bad in (-1, 1.5, True, "3"):
        with pytest.raises(ValueError):
            stream_seed(bad)  # type: ignore[arg-type]


def test_torch_generator_and_seed_everything():
    torch = pytest.importorskip("torch")
    assert torch.equal(torch.rand(4, generator=torch_generator(9)), torch.rand(4, generator=torch_generator(9)))
    assert not torch.equal(torch.rand(4, generator=torch_generator(9, 1)),
                           torch.rand(4, generator=torch_generator(9, 2)))

    seeded = seed_everything(11)
    a = (random.random(), np.random.random(), torch.rand(3))
    torch.manual_seed(11)
    direct = torch.rand(3)
    seed_everything(11)
    b = (random.random(), np.random.random(), torch.rand(3))
    assert seeded == {"random": True, "numpy": True, "torch": True}
    assert a[0] == b[0] and a[1] == b[1] and torch.equal(a[2], b[2])
    assert torch.equal(a[2], direct)   # the same PyTorch stream as torch.manual_seed: trainers that switched keep it


# ---------------------------------------------------------------- source rule

LEGACY_NUMPY = {"seed", "rand", "randn", "randint", "random", "random_sample", "ranf", "sample", "uniform", "normal",
                "choice", "shuffle", "permutation", "binomial", "poisson", "exponential", "beta", "gamma",
                "standard_normal", "lognormal", "multivariate_normal", "RandomState", "get_state", "set_state"}
TORCH_DRAWS = {"rand", "randn", "randint", "randperm", "normal", "multinomial", "bernoulli", "rand_like",
               "randn_like", "randint_like"}
# file -> reason; every entry is a deliberate use of global state
ALLOWED = {
    "modo_sim/seeding.py": "seed_everything seeds the global generators on purpose",
    "modo_sim/neural/diffusion_decoder.py": "training noise from PyTorch's global generator, seeded by the trainer",
    "modo_sim/neural/rssm.py": "reparameterised training sample from PyTorch's global generator, seeded by train()",
    "scripts/real2sim/dynamics/sim2real_arm.py": "default_rng() whose state is replaced by a stored one at once",
}


def _dotted(node) -> str:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return ""


def _violations(path: Path, package: bool) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    stdlib_random = any(isinstance(n, ast.Import) and any(a.name == "random" and a.asname is None for a in n.names)
                        for n in ast.walk(tree))
    found = []
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and n.module == "numpy.random" \
                and any(a.name in LEGACY_NUMPY for a in n.names):
            found.append(f"{n.lineno}: from numpy.random import a legacy function")
        if not isinstance(n, ast.Call):
            continue
        name = _dotted(n.func)
        p = name.split(".")
        if len(p) == 3 and p[0] in ("np", "numpy") and p[1] == "random" and p[2] in LEGACY_NUMPY:
            found.append(f"{n.lineno}: {name} uses NumPy's global generator")
        elif p[-1] == "default_rng" and not n.args and not n.keywords:
            found.append(f"{n.lineno}: default_rng() without a seed")
        elif stdlib_random and len(p) == 2 and p[0] == "random":
            found.append(f"{n.lineno}: {name} uses Python's global generator")
        elif package and len(p) == 2 and p[0] == "torch" and p[1] in TORCH_DRAWS \
                and not any(k.arg == "generator" for k in n.keywords):
            found.append(f"{n.lineno}: {name} without generator=")
    return found


def test_no_global_random_state_in_the_source_tree():
    problems = []
    for folder in ("modo_sim", "training", "benchmarks", "scripts"):
        for f in sorted((ROOT / folder).rglob("*.py")):
            rel = f.relative_to(ROOT).as_posix()
            if rel in ALLOWED:
                continue
            problems += [f"{rel}:{v}" for v in _violations(f, package=folder == "modo_sim")]
    assert not problems, ("Draw random numbers from a seeded generator (modo_sim.seeding, docs/reproduce.md "
                          "'Seeding'):\n" + "\n".join(problems))


def test_allowed_files_still_need_their_exception():
    """An allow-list entry that no longer matches anything should be removed."""
    for rel in ALLOWED:
        assert _violations(ROOT / rel, package=rel.startswith("modo_sim/")), f"{rel} no longer needs ALLOWED"


def test_the_scan_catches_each_pattern(tmp_path):
    f = tmp_path / "bad.py"
    f.write_text("import random\nimport numpy as np\nimport torch\nfrom numpy.random import choice\n"
                 "np.random.seed(0)\nx = np.random.rand(3)\nr = np.random.default_rng()\ny = random.random()\n"
                 "z = torch.randn(2)\nok = np.random.default_rng(1)\nok2 = torch.randn(2, generator=g)\n")
    assert len(_violations(f, package=True)) == 6


# ---------------------------------------------------------------- bit-for-bit reruns on CPU


def _needs_renderer() -> None:
    from conftest import rendering_available   # tests/conftest.py: a subprocess's render error is not seen there

    ok, why = rendering_available()
    if not ok:
        pytest.skip(f"no offscreen OpenGL renderer ({why})")


def _run(args: list[str], cwd: Path, hash_seed: str) -> None:
    env = {**os.environ, "PYTHONHASHSEED": hash_seed, "HF_HUB_OFFLINE": "1", "OMP_NUM_THREADS": "1"}
    r = subprocess.run([sys.executable, *args], cwd=cwd, env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]


def _tree_hashes(folder: Path) -> dict[str, str]:
    return {p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob("*")) if p.is_file()}


def test_dataset_generation_reruns_bit_for_bit(tmp_path):
    """Two runs with a different worker count and hash seed write byte-identical episodes and metadata."""
    _needs_renderer()   # the episodes store rgb frames
    script = str(ROOT / "training" / "generate_dataset.py")
    for name, workers, hs in (("a", "1", "0"), ("b", "2", "1")):
        _run([script, "--episodes", "3", "--max-steps", "15", "--workers", workers, "--out", name], tmp_path, hs)
    a, b = _tree_hashes(tmp_path / "a"), _tree_hashes(tmp_path / "b")
    assert a and a == b


def test_fidelity_run_reruns_bit_for_bit(tmp_path):
    """The benchmark (oracle world model, scripted and reference policies) gives the same result file with one or
    two worker processes; only the recorded command line differs."""
    out = {}
    for name, workers, hs in (("a", "1", "0"), ("b", "2", "3")):
        (tmp_path / name).mkdir()
        _run(["-m", "modo_sim.bench.fidelity", "--world-model", "oracle", "--expert-eps", "0.5", "--seeds", "2",
              "--horizon", "10", "--bootstrap", "20", "--workers", workers, "--out", "r.json"], tmp_path / name, hs)
        d = json.loads((tmp_path / name / "r.json").read_text())
        d["summary"].pop("command")
        out[name] = json.dumps(d, sort_keys=True)
    assert out["a"] == out["b"]


def test_world_model_training_reruns_bit_for_bit(tmp_path):
    torch = pytest.importorskip("torch")
    _needs_renderer()
    _run([str(ROOT / "training" / "generate_dataset.py"), "--episodes", "3", "--max-steps", "15", "--workers", "1",
          "--out", "data"], tmp_path, "0")
    args = ["--data", "data", "--episodes", "2", "--val-episodes", "1", "--ae-steps", "3", "--dyn-steps", "3",
            "--batch", "4", "--horizon", "5", "--eval-windows", "4", "--width", "8", "--dyn-width", "16",
            "--dyn-blocks", "1", "--log-every", "1", "--device", "cpu"]
    for name, hs in (("wm_a", "0"), ("wm_b", "5")):
        _run([str(ROOT / "training" / "train_world_model.py"), *args, "--out", name], tmp_path, hs)
    a = torch.load(tmp_path / "wm_a" / "wm.pt", map_location="cpu", weights_only=False)
    b = torch.load(tmp_path / "wm_b" / "wm.pt", map_location="cpu", weights_only=False)
    assert a["state_dict"].keys() == b["state_dict"].keys()
    assert all(torch.equal(a["state_dict"][k], b["state_dict"][k]) for k in a["state_dict"])
    ea, eb = (json.loads((tmp_path / n / "wm_eval.json").read_text()) for n in ("wm_a", "wm_b"))
    assert {k for k in ea if ea[k] != eb[k]} <= {"minutes"}   # wall time is the only difference


def test_environment_rollout_reruns_bit_for_bit():
    import gymnasium as gym

    import modo_sim  # noqa: F401

    def rollout():
        env = gym.make("ModoPushT-v0", obs_mode="rgb_state")
        env.action_space.seed(3)
        obs, _ = env.reset(seed=42)
        frames, states = [obs["rgb"]], [obs["state"]]
        for _ in range(10):
            obs, *_ = env.step(env.action_space.sample())
            frames.append(obs["rgb"])
            states.append(obs["state"])
        env.close()
        return np.stack(frames), np.stack(states)

    (fa, sa), (fb, sb) = rollout(), rollout()
    assert np.array_equal(fa, fb) and np.array_equal(sa, sb)
