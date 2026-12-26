# Uses of the locked test start states (from 900000)

| Date (UTC) | Run | Reason | Commit |
| --- | --- | --- | --- |
| 2026-12-26 | Analysis, no new rollouts (`analysis/ensemble_wm_big_mix20_s012_mixed_80seeds_p10_test.json`) | Seed ensemble of the logged test runs 88b-88d: imagined scores averaged per start state; uses no test start states beyond those runs | 8965bd2 |
| 2026-12-25 | Kaggle run 89g (`push_t/fidelity_wm_big_s0_mixed_80seeds_p10_test_kaggle_run89g.json`) | TMLR: random-data world model on the locked test start states, against the 20%-expert models of runs 88b-88d (run 89g) | 2688c51 |
| 2026-12-25 | Kaggle run 89b (`push_t/fidelity_oracle_mixed_80seeds_p10_test_kaggle_run89b.json`) | TMLR: physics-oracle ceiling on the locked test start states of runs 88b-88d (run 89b) | 2a597c4 |
| 2026-12-25 | Kaggle run 88d (`push_t/fidelity_wm_big_mix20_s2_mixed_80seeds_p10_test_kaggle_run88d.json`) | TMLR: confirm the headline ranking result on locked test start states (run 88d) | ca666eb |
| 2026-12-25 | Kaggle run 88c (`push_t/fidelity_wm_big_mix20_s1_mixed_80seeds_p10_test_kaggle_run88c.json`) | TMLR: confirm the headline ranking result on locked test start states (run 88c) | ca666eb |
| 2026-12-25 | Kaggle run 88b (`push_t/fidelity_wm_big_mix20_s0_mixed_80seeds_p10_test_kaggle_run88b.json`) | TMLR: confirm the headline ranking result on locked test start states (run 88b) | ca666eb |
