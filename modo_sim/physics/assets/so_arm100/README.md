# SO-ARM100 model files (third-party)

These files are the MJCF description of the **Standard Open Arm-100 (SO-ARM100)** by
[The Robot Studio](https://www.therobotstudio.com/) ([SO-ARM100 repository](https://github.com/TheRobotStudio/SO-ARM100)),
as packaged in [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/trs_so_arm100)
(`trs_so_arm100`, Menagerie commit `0b8773ab17a2472e819ac366cd9f73d4df352435`).

- Licence: Apache License 2.0, see `LICENSE` in this folder (copied unchanged from Menagerie).
- Included: `so_arm100.xml` (unchanged) and the visual meshes in `assets/` (unchanged). The collision meshes
  and the preview image are not included.
- Modified use: `scripts/make_arm_scene.py` reads `so_arm100.xml` and writes `../arm_push_t.xml`, which places the
  arm next to the Push-T table with all lengths scaled by 1.75, visual-only links, gravity compensation, stiffer
  position servos and a pusher cylinder at the end of the fixed jaw. That generated scene is a modified version
  of the Menagerie model.
