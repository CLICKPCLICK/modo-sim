# Roadmap

| Phase | When | What | Gate |
| --- | --- | --- | --- |
| 0 | Dec 2026 | MuJoCo Push-T, pose contract, stubs | Done |
| 1 | Dec 2026 | Done: public repo, expert, PPO and BC baselines, vectorised envs, dataset generator, 10k random + 1k expert episodes on Hugging Face, Zenodo DOI | Anyone can install, train and download data (passed) |
| 1.5 | Dec 2026 to Feb 2027 | Done: 3DGS render backend bound to the pose contract, `.ply` I/O, splats learned from multi-view 2D images (`scripts/fit_gs_scene.py`). Real T from public robot videos (`scripts/real2sim/`). Real Push-T dynamics check: on held-out real episodes Modo's physics predicts the T 1 s ahead to 1.1 cm (default) and 0.45 cm (fitted), World Model v0 to 3.0 cm (`scripts/real2sim/dynamics/`). Next: finer calibration, view-dependent colour, real table and pusher | 3DGS replays a MuJoCo rollout without drift (passed, procedural and learned splats) |
| 2 | Dec 2026 to 2027 | Started: World Model v0 (latent dynamics + state probe). Done: GPU-scale training, diffusion decoder (no gain, see above), second task (Push-L), third task (Push-T with posts), expert-data dose response. Gate passed (Kaggle run 36): a policy trained on imagined demos reaches 81% success in MuJoCo vs 86% from real demos. Next: world models for the posts task, more policy families, a planner that acts without physics | A policy trained inside it works in MuJoCo |
| 3 | Dec 2026 to 2027 | Started: Fidelity Benchmark v0 (Spearman 0.92 on 12 policies). Done: technical report, public leaderboard and policy kit, second task (Push-L), scripted-expert policy family, Push-L at GPU scale. Next: Fidelity Benchmark on the posts task | World-model scores predict MuJoCo scores |
