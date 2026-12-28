# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Real-data quality checks (issue #490): one corrupted fixture per check."""
import json

import numpy as np
import pytest

from modo_sim.real import RealEpisode
from modo_sim.real import quality as rq


def _episode(n=30, rate=10.0, timestamps=True, speed=0.05, eid="ep/0"):
    """A clean episode: the T slides at ``speed`` m/s and turns slowly, sampled at ``rate`` Hz."""
    t = np.arange(n) / rate
    pose = np.column_stack([0.1 + speed * t, 0.02 * t, 0.3 * t, np.full(n, 0.99), np.full(n, 800.0)])
    obs = {"t_track": pose, "pusher_xy": np.column_stack([t * 0.06, t * 0.01])}
    if timestamps:
        obs["timestamp"] = t.copy()
    return RealEpisode(eid, "fixture", "ur5", "push-t", "CC BY 4.0", "fixture", actions=np.zeros((n - 1, 2)),
                       observations=obs, rate_hz=rate)


def _checks(rep):
    return {i.check for i in rep.issues}


def test_clean_episode_passes():
    for ts in (True, False):
        rep = rq.check_episode(_episode(timestamps=ts), pose="t_track")
        assert rep.ok and rep.reasons() == []


def test_nan():
    e = _episode()
    e.observations["t_track"][7, 1] = np.nan
    e.actions[3, 0] = np.inf
    rep = rq.check_episode(e, pose="t_track")
    assert _checks(rep) == {"nan"}
    assert {i.step for i in rep.issues} == {3, 7}


def test_timestamps_not_increasing():
    e = _episode()
    e.observations["timestamp"][10] = e.observations["timestamp"][9]
    rep = rq.check_episode(e, pose="t_track")
    assert "timestamp_order" in _checks(rep) and rep.issues[0].step == 10


def test_missing_frames_from_timestamps_and_frame_index():
    e = _episode()
    e.observations["timestamp"][15:] += 0.3            # three frames missing at 10 Hz
    rep = rq.check_episode(e)
    gap = [i for i in rep.issues if i.check == "missing_frames"]
    assert len(gap) == 1 and gap[0].step == 15 and "about 3 missing" in gap[0].detail
    f = _episode(timestamps=False)
    f.observations["frame_index"] = np.r_[np.arange(10), np.arange(12, 32)]
    rep = rq.check_episode(f)
    assert [i.check for i in rep.issues] == ["missing_frames"] and rep.issues[0].step == 10


def test_uneven_timestamps():
    e = _episode()
    rng = np.random.default_rng(0)
    e.observations["timestamp"] = np.cumsum(np.r_[0, 0.1 + rng.uniform(-0.04, 0.04, 29)])
    rep = rq.check_episode(e)
    assert _checks(rep) == {"uneven_timestamps"}
    assert rq.check_episode(e, limits=rq.Limits(jitter=0.5)).ok


def test_pose_jump_in_position_and_yaw():
    e = _episode()
    e.observations["t_track"][12, 0] += 0.2            # 20 cm in one 0.1 s step: 2 m/s
    rep = rq.check_episode(e, pose="t_track")
    assert _checks(rep) == {"pose_jump"} and rep.issues[0].step == 12
    y = _episode()
    y.observations["t_track"][20, 2] += 2.0            # 2 rad in 0.1 s
    rep = rq.check_episode(y, pose="t_track")
    assert _checks(rep) == {"pose_jump"} and "rad/s" in rep.issues[0].detail
    # a yaw that wraps from +pi to -pi is not a jump
    w = _episode()
    w.observations["t_track"][:, 2] = np.where(np.arange(30) < 15, np.pi - 0.01, -np.pi + 0.01)
    assert rq.check_episode(w, pose="t_track").ok


def test_invalid_frames_are_skipped_in_jumps_and_counted_as_dropout():
    e = _episode()
    e.observations["t_track"][12, 0] += 0.5            # a tracker failure on a frame marked invalid
    valid = np.ones(30, bool)
    valid[12] = False
    assert rq.check_episode(e, pose="t_track", valid=valid).ok
    valid[5:15] = False                                 # a third of the frames lost
    rep = rq.check_episode(e, pose="t_track", valid=valid)
    assert _checks(rep) == {"tracking_dropout"} and "33%" in rep.issues[0].detail
    with pytest.raises(ValueError, match="valid has"):
        rq.check_episode(e, pose="t_track", valid=np.ones(10, bool))


def test_report_split_and_summary_are_json():
    eps = [_episode(eid=f"ep/{k}") for k in range(4)]
    eps[1].observations["t_track"][5, 0] += 0.3
    eps[3].observations["timestamp"][20:] += 0.5
    reports = rq.check_episodes(eps, pose="t_track")
    keep, excluded = rq.split_flagged(eps, reports)
    assert [e.episode_id for e in keep] == ["ep/0", "ep/2"]
    assert set(excluded) == {"ep/1", "ep/3"} and excluded["ep/1"][0].startswith("pose_jump")
    s = rq.summary(reports)
    assert s["flagged"] == 2 and s["episodes_per_check"] == {"missing_frames": 1, "pose_jump": 1}
    json.dumps(s)
    json.dumps([r.to_json() for r in reports])


def test_track_confidence_rule():
    T = np.array([[0, 0, 0, 0.99, 1], [0, 0, 0, 0.90, 1], [0, 0, 0, 0.99, 1]])
    assert rq.track_confidence(T, np.array([0.9, 0.9, 0.5])).tolist() == [True, False, False]
