# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""The real-episode record format (issue #395): round trip, integrity checks and the two converters."""
import json

import numpy as np
import pytest

from modo_sim.bench import real_results as rr
from modo_sim.real import records as rec


def _episode(k: int, steps: int = 6) -> rec.RealEpisode:
    rng = np.random.default_rng(k)
    return rec.RealEpisode(
        episode_id=f"fixture/{k}", source="fixture", robot="so-100", task="push-t", licence="Apache-2.0",
        citation="synthetic fixture", policy_id=f"pol{k % 2}", start_state_id=f"pose{k}",
        start_state={"t_pose": [0.1 * k, 0.0, 0.3], "pusher_xy": [0.0, 0.05]},
        actions=rng.normal(size=(steps, 2)).astype(np.float32),
        observations={"t_pose": rng.normal(size=(steps + 1, 3)), "image": rng.integers(0, 255, (steps + 1, 4, 4, 3), np.uint8)},
        success=k == 1, final_pose=[0.2, 0.1, 1.0], score=0.5 + 0.2 * k, rate_hz=10.0,
        metadata={"video": f"v{k}.mp4", "operator": "fixture"})


def _same(a: rec.RealEpisode, b: rec.RealEpisode) -> None:
    assert a.meta() == b.meta()
    np.testing.assert_array_equal(a.actions, b.actions)
    assert a.actions.dtype == b.actions.dtype
    assert a.observations.keys() == b.observations.keys()
    for k in a.observations:
        np.testing.assert_array_equal(a.observations[k], b.observations[k])
        assert a.observations[k].dtype == b.observations[k].dtype


def test_round_trip_three_episodes(tmp_path):
    eps = [_episode(k) for k in range(3)]
    index_path = rec.write_episodes(tmp_path / "rs", eps, converter="fixture")
    index = json.loads(index_path.read_text())
    assert index["schema_version"] == rec.SCHEMA_VERSION and index["format"] == rec.FORMAT
    assert index["converter"] == "fixture" and len(index["episodes"]) == 3
    assert all(len(e["sha256"]) == 64 for e in index["episodes"])
    back = rec.read_episodes(tmp_path / "rs")
    assert [e.episode_id for e in back] == [e.episode_id for e in eps]
    for a, b in zip(eps, back):
        _same(a, b)


def test_outcome_only_episode_round_trips(tmp_path):
    ep = rec.RealEpisode("p/s", "src", "ur5", "push-t", "CC BY 4.0", "c", policy_id="p", start_state_id="s", score=0.9)
    rec.write_episodes(tmp_path, [ep])
    (back,) = rec.read_episodes(tmp_path)
    assert back.steps == 0 and back.actions.shape == (0, 0) and back.observations == {}
    _same(ep, back)


def test_changed_file_is_refused(tmp_path):
    rec.write_episodes(tmp_path, [_episode(k) for k in range(3)])
    index = rec.read_index(tmp_path)
    f = tmp_path / index["episodes"][1]["file"]
    other = tmp_path / index["episodes"][2]["file"]
    f.write_bytes(other.read_bytes())               # a swapped file
    with pytest.raises(ValueError, match="SHA-256"):
        rec.read_episodes(tmp_path)
    assert len(rec.read_episodes(tmp_path, verify=False)) == 3


def test_index_checks(tmp_path):
    rec.write_episodes(tmp_path, [_episode(0)])
    with pytest.raises(FileExistsError):
        rec.write_episodes(tmp_path, [_episode(1)])
    p = tmp_path / rec.INDEX_NAME
    index = json.loads(p.read_text())
    p.write_text(json.dumps({**index, "schema_version": 99}))
    with pytest.raises(ValueError, match="schema_version"):
        rec.read_episodes(tmp_path)
    index["episodes"][0]["file"] = "../elsewhere.npz"
    p.write_text(json.dumps(index))
    with pytest.raises(ValueError, match="outside"):
        rec.read_episodes(tmp_path)


def test_ids_and_shapes_are_checked(tmp_path):
    with pytest.raises(ValueError, match="unique"):
        rec.write_episodes(tmp_path, [_episode(0), _episode(0)])
    with pytest.raises(ValueError, match="2-D"):
        rec.RealEpisode("x", "s", "r", "t", "l", "c", actions=np.zeros(3))
    # ids that differ only in characters a file name cannot hold still get separate files
    a, b = _episode(0), _episode(1)
    a.episode_id, b.episode_id = "a/b", "a:b"
    rec.write_episodes(tmp_path / "x", [a, b])
    files = [e["file"] for e in rec.read_index(tmp_path / "x")["episodes"]]
    assert len(set(files)) == 2


# ------------------------------------------------------------------------------------------------ track file
def _track_fixture():
    """A track file of three episodes (5, 4 and 6 frames), laid out as export_track.py writes it."""
    rng = np.random.default_rng(3)
    lens = [5, 4, 6]
    n = sum(lens)
    T = np.column_stack([rng.normal(0.5, 0.05, n), rng.normal(0, 0.05, n), rng.uniform(-3, 3, n),
                         rng.uniform(0.9, 1, n), rng.integers(100, 900, n)]).astype(np.float32)
    S = rng.normal(0.5, 0.05, (n, 2)).astype(np.float32)
    ep = np.concatenate([np.full(m, e, np.int32) for e, m in enumerate(lens)])
    vf = rng.uniform(0.5, 1, n).astype(np.float32)
    fit = {"mu": 0.3}
    return {"T": T, "S": S, "ep": ep, "vis_frac": vf, "scale": np.float64(1.2), "rod_r": np.float64(0.01),
            "fit_params": np.array(json.dumps(fit)), "k_H10": np.array([1, 7], np.int32)}, lens


def test_track_converter_reproduces_the_track_arrays(tmp_path):
    z, lens = _track_fixture()
    np.savez_compressed(tmp_path / "real_pusht_track.npz", **z)
    eps = rec.from_track(tmp_path / "real_pusht_track.npz")
    assert [e.metadata["frames"] for e in eps] == lens
    assert [e.steps for e in eps] == [m - 1 for m in lens]
    for e in eps:
        np.testing.assert_allclose(e.start_state["t_pose"], e.observations["t_track"][0, :3])
        np.testing.assert_allclose(e.final_pose, e.observations["t_track"][-1, :3])
        np.testing.assert_allclose(e.observations["pusher_xy"][0] + e.actions.sum(0), e.observations["pusher_xy"][-1],
                                   atol=1e-6)
        assert e.score is None and e.success is None
        assert e.metadata["scale"] == 1.2 and e.metadata["fit_params"] == {"mu": 0.3}
        assert e.licence == rec.COLUMBIA_LICENCE and e.source == rec.COLUMBIA_PUSHT
    rec.write_episodes(tmp_path / "rs", eps)
    back = rec.to_track_arrays(rec.read_episodes(tmp_path / "rs"))
    for key in ("T", "S", "ep", "vis_frac"):
        np.testing.assert_array_equal(back[key], z[key])


def test_track_converter_scores_with_a_given_coverage():
    z, _ = _track_fixture()
    eps = rec.from_track(z, score_fn=lambda pose: 1.0 if pose[0] > 0.5 else 0.5, success_threshold=0.95)
    for e in eps:
        expected = 1.0 if e.final_pose[0] > 0.5 else 0.5
        assert e.score == expected and e.success == (expected >= 0.95)


def test_track_converter_refuses_split_episodes():
    z, _ = _track_fixture()
    z["ep"] = z["ep"].copy()
    z["ep"][[0, 6]] = z["ep"][[6, 0]]
    with pytest.raises(ValueError, match="contiguous"):
        rec.from_track(z)


# ------------------------------------------------------------------------------------------------ result rows
def _real_result():
    rng = np.random.default_rng(5)
    poses = ["p0", "p1", "p2"]
    outcomes, episodes = {}, {}
    for name, m in zip(["dp_a", "dp_b", "expert", "random"], [0.6, 0.8, 0.97, 0.1]):
        g = np.clip(m + rng.normal(0, 0.05, 3), 0, 1)
        outcomes[name] = (g.tolist(), np.clip(g + 0.03, 0, 1).tolist())
        episodes[name] = [{"start_pose_id": p, "video": f"v/{name}_{p}.mp4", "tracker": "aruco-v1", "date": "2026-12-27"}
                          for p in poses]
    return rr.build(outcomes, episodes, poses, world_model="wm_test", robot="so-100", dataset="fixture-study")


def test_result_converter_reproduces_real_outcomes(tmp_path):
    doc = _real_result()
    eps = rec.from_real_result(doc, licence="Apache-2.0", citation="fixture")
    assert len(eps) == 4 * 3
    assert {e.robot for e in eps} == {"so-100"} and {e.source for e in eps} == {"fixture-study"}
    rec.write_episodes(tmp_path, eps)
    scores, prov, ids = rec.to_real_outcomes(rec.read_episodes(tmp_path), doc["summary"]["start_pose_ids"])
    assert ids == doc["summary"]["start_pose_ids"]
    for row in doc["policies"]:
        assert scores[row["policy"]] == row["gt_final_coverage_per_seed"]
        assert prov[row["policy"]] == row["episodes"]
        assert float(np.mean(scores[row["policy"]])) == row["gt_final_coverage"]
    for e in eps:
        assert e.success == (e.score >= 0.95)
    # rebuilding the result from the records with the same world-model numbers gives the same real-side summary
    wm = {r["policy"]: r["wm_final_coverage_per_seed"] for r in doc["policies"]}
    again = rr.build({p: (scores[p], wm[p]) for p in scores}, prov, ids, world_model="wm_test", robot="so-100",
                     dataset="fixture-study")
    assert again["summary"] == doc["summary"]


def test_result_converter_refuses_invalid_documents():
    doc = _real_result()
    doc["summary"]["ground_truth"] = "mujoco"
    with pytest.raises(ValueError, match="invalid"):
        rec.from_real_result(doc)


def test_to_real_outcomes_needs_every_start_pose():
    eps = rec.from_real_result(_real_result())
    with pytest.raises(ValueError, match="start poses"):
        rec.to_real_outcomes(eps[1:])
