# Real episodes next to Modo

Each image puts a frame of the real Push-T dataset of Diffusion Policy (Columbia, `lerobot/columbia_cairlab_pusht_real`,
CC BY 4.0) next to Modo's render of the same state: the T pose tracked from that frame and the recorded pusher
position, mapped into Modo's frame by the same scale and centre as the real-data replay. They show that Modo's
Push-T scene matches a real setup in shape, size and layout. The real camera looks from the front at an angle and
Modo's from straight above, so the views are rotated and foreshortened differently; the green T in Modo's render
is its goal, not part of the real scene.

The images and their alt text are written by `scripts/real2sim/gallery.py` from the outputs of
`scripts/real2sim/dynamics/run_all.sh` steps 1 to 5:

```bash
MUJOCO_GL=egl python scripts/real2sim/gallery.py --frames 961 6134 12519 19884 \
    --out docs/assets/real_gallery --doc docs/benchmark/real-gallery.md
```

<!-- real-gallery -->
![Left: frame 961 of episode 3 of the real Push-T dataset (Columbia, Diffusion Policy), a red T-shaped block on a table with a robot pusher. Right: Modo's overhead render of the same state, the T at x +0.057 m, y -0.034 m, yaw +129 degrees and the pusher at x +0.158 m, y +0.053 m; the green T is Modo's goal. The real camera looks at the table from the front at an angle, Modo's from straight above, so the two views are rotated and foreshortened differently.](../assets/real_gallery/frame_00961.png)

*Frame 961, episode 3.*

![Left: frame 6134 of episode 30 of the real Push-T dataset (Columbia, Diffusion Policy), a red T-shaped block on a table with a robot pusher. Right: Modo's overhead render of the same state, the T at x -0.019 m, y -0.140 m, yaw +119 degrees and the pusher at x +0.004 m, y -0.077 m; the green T is Modo's goal. The real camera looks at the table from the front at an angle, Modo's from straight above, so the two views are rotated and foreshortened differently.](../assets/real_gallery/frame_06134.png)

*Frame 6134, episode 30.*

![Left: frame 12519 of episode 60 of the real Push-T dataset (Columbia, Diffusion Policy), a red T-shaped block on a table with a robot pusher. Right: Modo's overhead render of the same state, the T at x +0.026 m, y -0.141 m, yaw +132 degrees and the pusher at x +0.076 m, y -0.239 m; the green T is Modo's goal. The real camera looks at the table from the front at an angle, Modo's from straight above, so the two views are rotated and foreshortened differently.](../assets/real_gallery/frame_12519.png)

*Frame 12519, episode 60.*

![Left: frame 19884 of episode 95 of the real Push-T dataset (Columbia, Diffusion Policy), a red T-shaped block on a table with a robot pusher. Right: Modo's overhead render of the same state, the T at x -0.016 m, y -0.099 m, yaw +116 degrees and the pusher at x -0.023 m, y -0.063 m; the green T is Modo's goal. The real camera looks at the table from the front at an angle, Modo's from straight above, so the two views are rotated and foreshortened differently.](../assets/real_gallery/frame_19884.png)

*Frame 19884, episode 95.*

<!-- /real-gallery -->
