# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Figure: T error after 1 s and 3 s on held-out real Push-T episodes (research/results/real/real_pusht_dynamics.json)."""
import json, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
r = json.load(open('research/results/real/real_pusht_dynamics.json'))['step_b_world_model_test_moving']
M = [('still', 'T never moves', '#257de0'), ('wm_kit', 'World Model v0', '#f47230'),
     ('mujoco_default_r2.2', 'Modo physics, default', '#00b894'), ('mujoco_fitted', 'Modo physics, fitted', '#f2a600')]
fig, axes = plt.subplots(1, 2, figsize=(8, 3.4))
for ax, (key, label) in zip(axes, [('pos_cm_median', 'Position error (cm)'), ('yaw_deg_median', 'Yaw error (deg)')]):
    w = 0.19
    for j, (k, name, c) in enumerate(M):
        vals = [r[h][k][key] for h in ('1s', '3s')]
        bars = ax.bar([i + (j - 1.5) * w for i in range(2)], vals, w - 0.02, color=c, label=name)
        for b, v in zip(bars, vals): ax.text(b.get_x() + b.get_width() / 2, v + 0.08, f'{v:.1f}', ha='center', va='bottom', fontsize=7, color='#191919')
    ax.set_xticks([0, 1]); ax.set_xticklabels(['after 1 s', 'after 3 s']); ax.set_ylabel(label, color='#191919')
    ax.spines[['top', 'right']].set_visible(False); ax.grid(axis='y', color='#e6e6e6', lw=0.6); ax.set_axisbelow(True)
    ax.tick_params(colors='#666666')
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=7.5, loc='lower center', ncol=4)
fig.suptitle(f'Real Push-T, held-out episodes, median over {r["1s"]["n_segments"]} (1 s) and {r["3s"]["n_segments"]} (3 s) moving segments', fontsize=8.5, color='#666666')
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig('research/paper/figures/fig_real_pusht_dynamics.pdf'); fig.savefig('docs/assets/real_pusht_dynamics.png', dpi=160)
