# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Does disagreement between world models trained on *different data* flag wrong policy scores?

    python benchmarks/cross_data_agreement.py

Seeds trained on the same data share blind spots, so their spread barely tracks scoring errors (paper,
"Can a world model tell when it is wrong?"). Models trained on different data mixes (random play vs 20%
expert episodes) may not share them. For every policy, the signal is the gap between the mean imagined score
of the random-data models and of the mixed-data models; no ground truth is used to compute it. It is compared
with each model family's true scoring error |imagined - physics|. Reads only existing result files.
"""
import json
from pathlib import Path


import numpy as np


def find_result(root, name: str) -> Path:
    """A result file by name anywhere under ``root`` (results are grouped by track in subfolders)."""
    hits = sorted(Path(root).rglob(name))
    if not hits:
        raise FileNotFoundError(f"{name} not found under {root}")
    return hits[0]

R = Path(__file__).resolve().parents[1] / 'research' / 'results'


from modo_sim.bench.fidelity import auroc as _auroc  # noqa: E402
from modo_sim.bench.fidelity import spearman  # noqa: E402,F401


def auroc(score, label):
    v = _auroc(score, label)
    return None if np.isnan(v) else v


def scores(d):
    return {p['policy']: (p['gt_final_coverage'], p['wm_final_coverage']) for p in d['policies']}


def track(name, random_runs, mixed_runs, thr=0.05):
    rnd, mix = [scores(d) for d in random_runs], [scores(d) for d in mixed_runs]
    pols = sorted(set.intersection(*[set(s) for s in rnd + mix]))
    gt = np.array([rnd[0][p][0] for p in pols])
    im_r = np.array([[s[p][1] for p in pols] for s in rnd])
    im_m = np.array([[s[p][1] for p in pols] for s in mix])
    signal = np.abs(im_r.mean(0) - im_m.mean(0))                    # cross-data disagreement (no ground truth)
    out = {'n_policies': len(pols), 'policies': pols, 'signal_cross_data': signal.round(4).tolist()}
    for fam, im in (('random', im_r), ('mixed', im_m)):
        err = np.abs(im - gt).mean(0)
        out[f'error_{fam}'] = err.round(4).tolist()
        out[f'spearman_signal_vs_error_{fam}'] = round(spearman(signal, err), 3)
        out[f'auroc_signal_error_gt_{thr}_{fam}'] = auroc(signal, err > thr)
    within = np.concatenate([im_r.std(0)[None], im_m.std(0)[None]]).mean(0) if len(rnd) > 1 and len(mix) > 1 else None
    if within is not None:
        err_all = np.abs(np.concatenate([im_r, im_m]) - gt).mean(0)
        out['spearman_within_family_seed_spread_vs_error'] = round(spearman(within, err_all), 3)
        out['spearman_cross_data_signal_vs_error'] = round(spearman(signal, err_all), 3)
    print(name, {k: v for k, v in out.items() if k.startswith(('spearman', 'auroc'))})
    return out


def main():
    j = lambda f: json.loads(find_result(R, f).read_text())  # noqa: E731
    res = {}
    res['pusht_mixed_families'] = track(
        'Push-T mixed families', [j(f'fidelity_datamix_wm_random_s{i}.json') for i in range(3)],
        [j(f'fidelity_datamix_wm_expert20_s{i}.json') for i in range(2)])
    p4950 = j('fidelity_posts_80seeds_kaggle_run49_50.json')
    p5556 = j('fidelity_posts_wm_random_80seeds_kaggle_run55_56.json')
    res['posts_80_start_states'] = track(
        'Posts, 80 start states', [p5556['posts_random_s0'], p5556['posts_random_s1']],
        [p4950['posts_mix20_s0'], p4950['posts_mix20_s1']])
    out = {'description': __doc__.strip().splitlines()[0], 'tracks': res}
    (R / 'analysis' / 'cross_data_agreement.json').write_text(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
