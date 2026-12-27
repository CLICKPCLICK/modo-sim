# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Push-T behaviour-cloning pool and the ``bc`` track of modo-eval (issue #120)."""
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from modo_sim.bench import pusht_bc_pool as pool  # noqa: E402

TINY = {"sizes": (1, 2), "noises": (0.0, 0.5), "max_steps": 8, "epochs": 3, "batch": 16}


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("pool")
    return out, pool.build_pool(out, verbose=False, **TINY)


def test_tiny_pool_builds_and_is_cached(built):
    out, paths = built
    assert [p.stem for p in paths] == pool.policy_names(TINY["sizes"], TINY["noises"])
    assert len(paths) == 4 and all(p.exists() for p in paths)
    man = json.loads((paths[0].parent / "manifest.json").read_text())
    assert man["env_id"] == "ModoPushT-v0" and set(man["checkpoints"]) == {p.name for p in paths}
    mtimes = [p.stat().st_mtime_ns for p in paths]
    assert pool.build_pool(out, verbose=False, **TINY) == paths            # cache hit: nothing rebuilt
    assert [p.stat().st_mtime_ns for p in paths] == mtimes


def test_resume_after_a_stop_gives_the_same_checkpoints(built, tmp_path):
    _, paths = built
    out = tmp_path / "resume"
    folder = out / paths[0].parent.name
    # a run stopped after one episode at noise 0: only that file is on disk
    pool.collect_demos(0.0, 1, 0, TINY["max_steps"], folder / "demos_noise0", log=lambda m: None)
    again = pool.build_pool(out, verbose=False, **TINY)
    for a, b in zip(paths, again):
        sa, sb = torch.load(a)["state_dict"], torch.load(b)["state_dict"]
        assert all(torch.equal(sa[k], sb[k]) for k in sa)


def test_noise_changes_the_data():
    clean = pool.collect_demos(0.0, 1, 0, 8, None, log=lambda m: None)[0]
    noisy = pool.collect_demos(0.5, 1, 0, 8, None, log=lambda m: None)[0]
    assert not np.array_equal(clean["actions"], noisy["actions"])


def test_each_policy_is_deterministic_and_batch_matches_single(built):
    from modo_sim.bench.fidelity import run_benchmark
    from modo_sim.bench.policies import make_policy

    _, paths = built
    pol = make_policy(("bc", str(paths[-1])))
    s = np.zeros(11, np.float32)
    s[6] = 1.0
    pol.reset(200000)
    a = pol([s])
    pol.reset(200000)
    np.testing.assert_array_equal(a, pol([s]))
    kw = dict(bc_policies=paths[:2], references=False, seeds=2, horizon=6, bootstrap=0)
    x, y = run_benchmark("oracle", batch=False, **kw), run_benchmark("oracle", batch=True, **kw)
    for p, q in zip(x["policies"], y["policies"]):
        assert p["gt_final_coverage_per_seed"] == q["gt_final_coverage_per_seed"]
        assert p["wm_final_coverage_per_seed"] == q["wm_final_coverage_per_seed"]


def test_bc_track_in_modo_eval(capsys):
    from modo_sim import cli

    with pytest.raises(SystemExit):
        cli.main(["--help"])
    assert ",bc}" in capsys.readouterr().out.replace(" ", "")
    assert cli.main(["--world-model", "oracle", "--track", "bc", "--dry-run", "--skip-check"]) == 0
    out = capsys.readouterr().out
    assert "10 policies x 30 start states" in out and "bc_pusht_n160_noise0.3" in out


def test_bc_track_downloads_only_the_kit_model():
    """Run 93b crashed here: kit_files() looked the bc track up in TRACKS only."""
    from modo_sim.cli import kit_files

    assert kit_files("bc", need_world_model=True) == ["config.json", "world_model/wm.pt"]
    assert kit_files("bc", need_world_model=False) == ["config.json"]
