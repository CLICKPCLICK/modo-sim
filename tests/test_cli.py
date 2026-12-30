# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""modo-eval: track presets, the plain-language verdict and the pre-filled submit link."""

import json
from urllib.parse import parse_qs, urlparse

import numpy as np
import pytest

from modo_sim import cli


def _result(pairs):
    rows = [{"policy": n, "gt_final_coverage": g, "wm_final_coverage": w} for n, g, w in pairs]
    return {"summary": {"world_model": "my_wm", "spearman": 0.5, "mmrv": 0.1, "mean_abs_gap": 0.2,
                        "n_policies": len(rows), "seeds": 5}, "policies": rows}


def test_tracks_match_the_leaderboard():
    assert cli.TRACKS["mixed"]["seeds"] == 30 and cli.TRACKS["mixed"]["expert_eps"] == (0.0, 0.25, 0.5)
    assert cli.TRACKS["gpu"]["steps"] == tuple(range(10000, 100001, 10000)) and cli.TRACKS["gpu"]["seeds"] == 50
    assert cli.kit_files("quick", False)[-1] == "config.json"
    assert "world_model/wm.pt" in cli.kit_files("quick", True)


def test_verdict_names_swapped_pairs_and_the_worst_error():
    lines = cli.verdict(_result([("good", 0.9, 0.5), ("bad", 0.3, 0.6), ("hold", 0.1, 0.1)]))
    assert any("good  vs  bad" in line for line in lines)
    assert any("Largest scoring error: good, under-rated by 0.40" in line for line in lines)


def test_verdict_when_the_order_is_right():
    lines = cli.verdict(_result([("a", 0.9, 0.8), ("b", 0.3, 0.2)]))
    assert any("Same order as physics" in line for line in lines)


def test_submit_link_is_prefilled():
    q = parse_qs(urlparse(cli.submit_link(_result([("a", 0.9, 0.8)]))).query)
    assert q["model_name"] == ["my_wm"] and q["spearman"] == ["0.500"] and q["mmrv"] == ["0.100"]


def test_help_lists_tracks(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    assert "mixed" in capsys.readouterr().out


def test_version_prints_modo_mujoco_and_python_versions(capsys):
    import platform

    import mujoco

    from modo_sim import __version__

    with pytest.raises(SystemExit) as exc:
        cli.main(["--version"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert __version__ in out
    assert mujoco.__version__ in out
    assert platform.python_version() in out


@pytest.mark.parametrize("verbose", [True, False])
def test_run_benchmark_function_returns_summary_and_rows(tmp_path, capsys, verbose):
    from modo_sim.bench.fidelity import run_benchmark

    res = run_benchmark("oracle", seeds=2, horizon=20, bootstrap=0, gt_cache=tmp_path, verbose=verbose)
    assert ("GT cov" in capsys.readouterr().out) == verbose
    assert {r["policy"] for r in res["policies"]} == {"random", "hold"}
    assert res["summary"]["n_policies"] == 2 and "spearman" in res["summary"]


def test_spearman_gives_ties_their_average_rank():
    from modo_sim.bench.fidelity import spearman

    # with average ranks, [1, 2, 2, 3] vs [1, 2, 3, 4] is 0.9487; the old argsort ranks gave exactly 1.0
    assert abs(spearman([1, 2, 2, 3], [1, 2, 3, 4]) - 0.9486832980505138) < 1e-9
    assert spearman([1, 2, 3], [3, 2, 1]) == -1.0
    assert np.isnan(spearman([1, 1, 1], [1, 2, 3]))


class _Cheater:
    name, context, privileged = "cheater", 2, True

    def reset(self, frames, actions, states=None):
        return states

    def step(self, action):
        return None


def test_external_models_cannot_be_privileged(monkeypatch):
    from modo_sim.bench.world_model_api import load_world_model

    monkeypatch.delenv("MODO_ALLOW_PRIVILEGED", raising=False)
    with pytest.raises(PermissionError):
        load_world_model("tests.test_cli:_Cheater")
    monkeypatch.setenv("MODO_ALLOW_PRIVILEGED", "1")
    assert load_world_model("tests.test_cli:_Cheater").privileged is True


class _NoStep:
    name, context = "no_step", 2

    def reset(self, frames, actions, states=None):
        return None


def test_load_world_model_rejects_bad_specs() -> None:
    from modo_sim.bench.world_model_api import load_world_model

    with pytest.raises(ValueError, match="step"):
        load_world_model("tests.test_cli:_NoStep")
    with pytest.raises(ValueError, match="Unknown task"):
        load_world_model("oracle", env_id="ModoPushQ-v0")


def test_frozen_world_uses_simulator_action_scale() -> None:
    from modo_sim.bench.world_model_api import POSE_IDX, load_world_model
    from modo_sim.physics.mujoco_backend import ACTION_SCALE, WORKSPACE_LIMIT

    wm = load_world_model("frozen")
    states = np.zeros((2, max(POSE_IDX) + 1), np.float32)
    states[1, 0] = WORKSPACE_LIMIT - 0.01
    wm.reset(None, None, states)
    pose = wm.step(np.array([1.0, 1.0], np.float32))
    assert pose[0] == pytest.approx(WORKSPACE_LIMIT) and pose[1] == pytest.approx(ACTION_SCALE)


def test_planner_tracks_for_push_l_and_posts():
    pusht = cli.tracks_for("ModoPushT-v0")   # the Push-T tracks plus the BC pool track (#120)
    assert set(pusht) == set(cli.TRACKS) | {"bc"} and all(pusht[k] is v for k, v in cli.TRACKS.items())
    for env_id in ("ModoPushL-v0", "ModoPushTPosts-v0"):
        tracks = cli.tracks_for(env_id)
        assert set(tracks) == {"quick", "mixed"} and all(not t["steps"] for t in tracks.values())
    assert cli.PLANNER_TRACKS["mixed"]["expert_eps"] == (0.0, 0.25, 0.5, 0.75)
    with pytest.raises(ValueError):
        cli.tracks_for("ModoPickPlace-v1")


def test_env_id_rejects_unavailable_track_and_push_t_kit_model(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--world-model", "oracle", "--env-id", "ModoPushL-v0", "--track", "gpu"])
    assert "not available" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli.main(["--world-model", "kit", "--env-id", "ModoPushTPosts-v0"])
    assert "Push-T only" in capsys.readouterr().err


def test_heldout_track_adds_the_held_out_family():
    t = cli.TRACKS["heldout"]
    assert t["steps"] == cli.TRACKS["mixed"]["steps"] and t["expert_eps"] == cli.TRACKS["mixed"]["expert_eps"]
    assert t["cem_eps"] == (0.0, 0.5) and t["chase_eps"] == (0.0,) and t["seeds"] == 30


def test_new_tasks_have_planner_tracks() -> None:
    from modo_sim.cli import ENV_IDS, PLANNER_TRACKS, tracks_for

    for env_id in ("ModoPushU-v0", "ModoPushTContact-v0"):
        assert env_id in ENV_IDS
        tracks = tracks_for(env_id)
        assert all(tracks[k] is v for k, v in PLANNER_TRACKS.items())  # Push-U adds its own "pushu" track
    assert tracks_for("ModoPushTContact-v0") is PLANNER_TRACKS
    goal = tracks_for("ModoPushTGoal-v0")   # the planner tracks plus the goal-conditioned BC track (#121)
    assert "ModoPushTGoal-v0" in ENV_IDS and set(goal) == set(PLANNER_TRACKS) | {"goal"}


def test_verdict_reports_the_physics_episode_equivalent():
    res = _result([("a", 0.9, 0.8), ("b", 0.5, 0.6), ("c", 0.3, 0.2), ("hold", 0.1, 0.1)])
    res["summary"]["core"] = {"n_policies": 3, "excluded": ["hold"], "spearman": 1.0, "mmrv": 0.0,
                              "physics_episode_equivalent": {"pee": 12, "pee_lower_bound": 40}}
    assert any("worth about 12 physics episodes" in line for line in cli.verdict(res))
    res["summary"]["core"]["physics_episode_equivalent"] = {"pee": None, "pee_lower_bound": 40}
    assert any("more than 40 physics episodes" in line for line in cli.verdict(res))


def test_physics_episode_equivalent_of_rows():
    from modo_sim.bench.fidelity import physics_episode_equivalent_of_rows

    rng = np.random.default_rng(0)
    rows = []
    for i, name in enumerate(["p0", "p1", "p2", "p3", "random", "hold"]):
        g = np.clip(0.2 + 0.12 * i + 0.1 * rng.standard_normal(20), 0, 1)
        rows.append({"policy": name, "gt_final_coverage_per_seed": list(g), "wm_final_coverage_per_seed": list(g + 0.01)})
    pee = physics_episode_equivalent_of_rows(rows, n_rep=30)
    assert pee is not None and pee["pee_lower_bound"] == 10
    assert physics_episode_equivalent_of_rows(rows[:2] + rows[4:]) is None  # two core policies only


def test_verdict_reports_the_core_pool_with_its_interval():
    res = _result([("a", 0.9, 0.8), ("b", 0.5, 0.6), ("c", 0.3, 0.2), ("hold", 0.1, 0.1)])
    res["summary"]["core"] = {"n_policies": 3, "excluded": ["hold"], "spearman": 1.0, "mmrv": 0.0,
                              "ci95": {"spearman": [0.5, 1.0]}}
    lines = cli.verdict(res)
    assert lines[0] == "Core pool (3 policies, without hold): Spearman 1.00 [0.50, 1.00], MMRV 0.000"
    assert lines[1].startswith("All 4 policies: Spearman")   # the core pool comes first (audit P1-01)
    del res["summary"]["core"]["ci95"]
    assert "Core pool (3 policies, without hold): Spearman 1.00, MMRV 0.000" in cli.verdict(res)


def test_pick_place_in_modo_eval(tmp_path, capsys):
    """``--env-id ModoPickPlace-v1`` runs pick-and-place fidelity; its JSON equals the script's (issue #152)."""
    from modo_sim.bench import pick_place_fidelity as ppf

    with pytest.raises(SystemExit):
        cli.main(["--help"])
    assert "ModoPickPlace-v1" in capsys.readouterr().out
    out = tmp_path / "pp.json"
    assert cli.main(["--world-model", "oracle", "--env-id", "ModoPickPlace-v1", "--seeds", "1", "--out",
                     str(out)]) == 0
    text = capsys.readouterr().out
    assert "Furthest stage reached" in text and "success  Spearman" in text
    got = json.loads(out.read_text())
    want = json.loads(json.dumps(ppf.run("oracle", 1, cli.PICK_PLACE_HORIZON, ppf.FIRST_SEED, "cpu",
                                         log=lambda m: None)))
    for r in (got, want):
        r["summary"].pop("seconds")
        r["summary"].pop("command")
    assert got == want


def test_pick_place_rejects_pushing_options():
    for extra in (["--world-model", "kit"], ["--world-model", "oracle", "--shift", "slippery"],
                  ["--world-model", "oracle", "--protocol", "v0.2"]):
        with pytest.raises(SystemExit):
            cli.main(["--env-id", "ModoPickPlace-v1", *extra])


def test_clear_message_without_torch(monkeypatch, capsys):
    """A clean install without the training extras gets a pip hint, not a traceback (found by the docs smoke test)."""
    import importlib.util

    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if name == "torch" else real(name, *a))
    assert cli.main(["--world-model", "oracle", "--track", "quick", "--dry-run"]) == 2
    assert 'pip install "modo-sim[train]"' in capsys.readouterr().err


@pytest.mark.parametrize("flags", [[], ["--quiet"], ["--summary-only"], ["--quiet", "--summary-only"]])
def test_eval_output_modes(flags, monkeypatch, tmp_path, capsys):
    from modo_sim.bench import check, fidelity

    def benchmark(model, *, verbose=True, **kwargs):
        if verbose:
            print("policy progress")
        return _result([("a", 0.9, 0.8), ("b", 0.3, 0.2)])

    monkeypatch.setattr(fidelity, "run_benchmark", benchmark)
    monkeypatch.setattr(check, "check", lambda *a, **kw: {"ok": True})
    out = tmp_path / "result.json"
    assert cli.main(["--world-model", "oracle", "--env-id", "ModoPushL-v0", "--out", str(out), *flags]) == 0
    text = capsys.readouterr().out
    saved = json.loads(out.read_text())
    assert len(saved["policies"]) == 2
    if "--summary-only" in flags:
        assert json.loads(text) == saved["summary"]
        assert saved["summary"]["track"] == "quick"
    else:
        assert "All 2 policies" in text
        for message in ("modo-eval:", "Checking the world model", "policy progress"):
            assert (message in text) == (not flags)


def test_pick_place_summary_only(monkeypatch, tmp_path, capsys):
    from modo_sim.bench import pick_place_fidelity as ppf

    def run(*args, log=print):
        log("pick-and-place progress")
        return {"summary": {"success": {"spearman": float("nan")}}, "policies": []}

    monkeypatch.setattr(ppf, "run", run)
    out = tmp_path / "pp.json"
    assert cli.main(["--world-model", "oracle", "--env-id", cli.PICK_PLACE, "--summary-only",
                     "--out", str(out)]) == 0
    assert json.loads(capsys.readouterr().out) == {"success": {"spearman": None}}
    assert np.isnan(json.loads(out.read_text())["summary"]["success"]["spearman"])


def test_summary_only_keeps_api_failures_off_stdout(monkeypatch, capsys):
    from modo_sim.bench import check

    monkeypatch.setattr(check, "check", lambda *a, **kw: {"ok": False, "errors": ["bad model"]})
    assert cli.main(["--world-model", "oracle", "--env-id", "ModoPushL-v0", "--summary-only"]) == 1
    captured = capsys.readouterr()
    assert not captured.out and "bad model" in captured.err


def test_summary_only_rejects_dry_run(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["--world-model", "oracle", "--dry-run", "--summary-only"])
    assert exc.value.code == 2
    assert "--summary-only requires a benchmark result" in capsys.readouterr().err
