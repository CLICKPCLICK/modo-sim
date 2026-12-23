from modo_sim.bench.boundary import boundary_agreement, boundary_pairs, pooled_boundary


def test_pairs_and_agreement():
    gt = [0.9, 0.85, 0.4, 0.1]
    assert boundary_pairs(gt) == [(1, 2), (2, 3)]
    r = boundary_agreement(gt, [0.8, 0.8, 0.7, 0.75])
    assert r["n_pairs"] == 2
    assert r["order_accuracy"] == 0.5          # -0.1 agrees in sign, +0.05 does not
    assert abs(r["gap_error"] - (0.35 + 0.35) / 2) < 1e-12
    assert r["understated"] == 1.0


def test_no_pairs_is_none():
    r = boundary_agreement([0.5, 0.6], [0.1, 0.9])
    assert r["n_pairs"] == 0 and r["order_accuracy"] is None


def test_pooled():
    r = pooled_boundary({"a": ([1.0, 0.0], [1.0, 0.0]), "b": ([0.0, 0.5], [0.0, 0.2])})
    assert r["n_pairs"] == 2 and r["order_accuracy"] == 1.0 and r["understated"] == 0.5
