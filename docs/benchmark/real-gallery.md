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
![A real Push-T frame appears beside Modo's overhead render of the same state.](../assets/real_gallery/frame_00961.png)

*Frame 961, episode 3.*

![A real Push-T frame appears beside Modo's overhead render of the same state.](../assets/real_gallery/frame_06134.png)

*Frame 6134, episode 30.*

![A real Push-T frame appears beside Modo's overhead render of the same state.](../assets/real_gallery/frame_12519.png)

*Frame 12519, episode 60.*

![A real Push-T frame appears beside Modo's overhead render of the same state.](../assets/real_gallery/frame_19884.png)

*Frame 19884, episode 95.*

<!-- /real-gallery -->
