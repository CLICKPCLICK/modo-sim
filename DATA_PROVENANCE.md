# Data and model provenance

Every outside dataset, pretrained model and outside code base that Modo's scripts download or load, with its
licence as stated by the source, what Modo stores or redistributes, and the files that use it. Modo's own
code, scenes and datasets are Apache-2.0 (`LICENSE`, `NOTICE`, the cards in `cards/`).

A licence written here is the one the source states, with the place it was read. "Not checked" means it was
not confirmed at the source; check it before you redistribute anything derived from that source.
`tests/test_provenance.py` fails if a script starts using an outside source that is not in this table.

## Real robot data

| Source | Licence (where read) | What it is | What Modo stores or redistributes | Used by |
| --- | --- | --- | --- | --- |
| `armnet/armnetbench_v01_lerobot_so101` and `armnet/armnetbench_v01_lerobot_bimanual_so101` (Hugging Face) | Apache-2.0 (dataset cards at revisions `1db69c82b589c7172ee31a6b8f7ef58d1fc2c663` and `c4841758bd3fd8a7144105930c16c9aa2b4e6920`) | ArmnetBench v0.1, real SO-101 trials with human labels (Selvaraj, Uttini and Kuosmanen, arXiv:2607.24481) | No source data. Tests generate synthetic episodes | `modo_sim/real/armnetbench.py` |
| `lerobot/columbia_cairlab_pusht_real` (Hugging Face; the Diffusion Policy real Push-T data, Columbia, UR5, as in Open X-Embodiment `columbia_cairlab_pusht_real`) | CC BY 4.0 for the Open X-Embodiment copy (dataset card of `jxu124/OpenX-Embodiment`); the `lerobot/` copy's own card states MIT (Hugging Face API `cardData.license`, revision `66482aa15878b5362c98620f7f60ee23ef1d5a2c`, read 26 December 2026). The two copies state different licences: follow the stricter, CC BY 4.0 (attribution), for anything derived | 136 real planar-pushing episodes (122 train, 14 test) with camera images and end-effector positions | No raw frames or episodes. Derived numbers only: tracked block poses inside result JSONs (`research/results/real/`), figures (`docs/assets/real_pusht_dynamics.png`, `research/results/real/real_t_rerender.png`) and Gaussian splats of the real T (`research/scenes/push_t_real_t.ply`). Attribution: Chi et al., Diffusion Policy (RSS 2023), and the Open X-Embodiment collaboration | `scripts/real2sim/fetch_real_pusht.py`, `scripts/real2sim/dynamics/`, `scripts/real2sim/replay_episodes.py` |
| `swarajgosavi/kikobot_pusht_real_v2` (Hugging Face) | Apache-2.0 (dataset card, checked December 2026) | 10 real Push-T episodes with an SO-100 arm at 30 Hz | Nothing redistributed; read at run time | `scripts/real2sim/load_kikobot_pusht.py`, `research/notebooks/runs/kaggle_real_pusht_kikobot_cpu.ipynb` |
| TriFinger RL Datasets (MPI-IS; Edmond, doi:10.17617/3.DXZ7TL; Gürtler et al., ICLR 2023). The loading package `trifinger_rl_datasets` is BSD 3-Clause (its PyPI metadata, version 1.0.3) and is not used by Modo | CC BY 4.0 (DataCite record of doi:10.17617/3.DXZ7TL, `rightsList`, read 27 December 2026) | Real and simulated TriFinger cube-push episodes (eight push datasets without images: expert, weak-n-expert, half-expert, mixed; 50 Hz, 750 steps per episode) | Nothing redistributed; a local download is read at run time | `modo_sim/real/trifinger.py` |
| Training checkpoints for the TriFinger Cube Push and Lift tasks (Gürtler; Edmond, doi:10.17617/3.JA8ZW4), the expert policies of Gürtler et al., ICLR 2023 | CC BY 4.0 (DataCite record of doi:10.17617/3.JA8ZW4, `rightsList`, read 27 December 2026) | TorchScript policies trained in Isaac Gym: flat 97-D push observation to 9 joint torques, saved at different points of training | Nothing redistributed; local copies are loaded at run time | `modo_sim/real/trifinger_policy.py` |
| `rr-learning/trifinger-rl-example` (GitHub, MPI-IS), the example package of the TriFinger offline RL challenge with its bundled expert push policy | BSD 3-Clause (`LICENSE` and `setup.cfg`, commit `e4841da99127a19e319bd06b71d2becd52067e38`, read 28 December 2026) | Python package: policy wrappers and the bundled TorchScript expert policies for the PyBullet simulator | Nothing redistributed; cloned and installed at run time on Kaggle | `research/notebooks/runs/kaggle_run99a_trifinger_explore_cpu.ipynb` |
| Own recordings (Modo Bench home setup) | Apache-2.0 (made for Modo) | Home Push-T recordings | Derived numbers in `research/results/real/home_pusht_*.json` | `scripts/real2sim/home/` |

## Pretrained models and outside code

| Source | Licence (where read) | Revision | What Modo stores or redistributes | Used by |
| --- | --- | --- | --- | --- |
| `facebookresearch/dinov2` (code and DINOv2 ViT weights via Torch Hub) | Apache-2.0 (repository `LICENSE`) | commit `7764ea0f912e53c92e82eb78a2a1631e92725fc8` (pinned in `benchmarks/external/dinowm_modo.py`; or a local checkout via `MODO_DINOV2_REPO`, recorded in the checkpoint config) | Nothing; downloaded at run time | `benchmarks/external/dinowm_modo.py` |
| `facebookresearch/jepa-wms` (code) and `facebook/jepa-wms` (weights; also `dl.fbaipublicfiles.com`) | Weights: CC BY-NC 4.0, non-commercial (`facebook/jepa-wms` model card); code: CC BY-NC 4.0, non-commercial (repository README, licence section, with `THIRD-PARTY-LICENSES.md` for its components; read from a copy of the repository page dated October 2026, so confirm at the revision you clone). Modo neither copies this code nor redistributes the weights | the user's clone (`MODO_JEPA_WMS_REPO`) | Nothing; result numbers only | `benchmarks/external/jepa_wms_modo.py`, `benchmarks/external/jepa_wms_pusht.py` |
| `lucas-maes/le-wm` (LeWorldModel code) | MIT (repository licence file, as shown on the `lucas-maes/le-wm` repository page in a copy dated October 2026; also the `quentinll/lewm-pusht` model card) | the user's clone (`--repo`) | Nothing; Modo trains its own LeWM on Modo data | `benchmarks/external/lewm_modo.py` |
| `nicklashansen/tdmpc2` (TD-MPC2 code: encoder, SimNorm dynamics layers, latent consistency loss) | MIT (repository `LICENSE`) | commit `332f19e4aba4bffe2dc736f45ea7f7bdc585903a` (pinned in `benchmarks/external/tdmpc2_modo.py`; cloned at run time) | Nothing; no TD-MPC2 code is copied, Modo trains its own model on Modo data | `benchmarks/external/tdmpc2_modo.py` |
| `facebookresearch/vjepa2` (V-JEPA 2-AC code) and `dl.fbaipublicfiles.com/vjepa2/vjepa2-ac-vitg.pt` (weights) | Code: MIT for most of the repository, three files Apache-2.0 (repository README); weights: no separate statement, released through that repository (the V-JEPA 2 encoder cards on Hugging Face state Apache-2.0); checked December 2026 | the user's clone (`MODO_VJEPA2_REPO`); its commit is recorded in the fine-tuned bundle | Nothing; downloaded at run time | `benchmarks/external/vjepa2ac_modo.py` |
| SO-ARM100 MJCF from MuJoCo Menagerie (`google-deepmind/mujoco_menagerie`, `trs_so_arm100`; arm by The Robot Studio, `TheRobotStudio/SO-ARM100`) | Apache-2.0 (`LICENSE` copied unchanged into `modo_sim/physics/assets/so_arm100/`) | Menagerie commit `0b8773ab17a2472e819ac366cd9f73d4df352435` | `so_arm100.xml` and visual meshes, unchanged; `arm_push_t.xml` is a modified version (scaled, see that folder's README) | `modo_sim/physics/assets/so_arm100/`, `scripts/make_arm_scene.py` |
| `huggingface/lerobot` (library, optional `lerobot` dependency) | Apache-2.0 (repository `LICENSE`) | the installed version | Nothing; Modo publishes its own environment and datasets in LeRobot format | `modo_sim/integrations/lerobot/`, `research/notebooks/publish/kaggle_publish_envhub.ipynb` |
| LeRobot policies given by the user (`("lerobot", repo_id_or_folder)`) | The licence of the checkpoint the user names | the revision the user names | Nothing | `modo_sim/bench/lerobot_policy.py`, `examples/evaluate_lerobot_policy.py` |

## Modo's own artefacts on Hugging Face and Zenodo

`clickpclick/modo-fidelity-kit`, `clickpclick/modo-pusht`, `clickpclick/modo-pushl`, `clickpclick/modo-pusht-posts`,
`clickpclick/modo-posts-world-models`, `clickpclick/modo-pusht-diffusion` and the Zenodo record
(DOI 10.5281/zenodo.24980992): made from Modo's simulator and code, Apache-2.0 (cards in `cards/`). The
LeRobot pixel dataset `clickpclick/modo-pusht-expert-lerobot-pixels` and the Diffusion Policy trained on it
are Modo renders, not real robot data.
