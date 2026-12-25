# Public real-robot Push-T datasets (checked 25 Dec 2026)

Candidates for real-data checks without our own robot (Option B). Facts are from each dataset's
`meta/info.json` on Hugging Face; licences must be checked on each dataset card before any use.

| Dataset | Robot | Episodes | Frames | fps | Cameras | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| `lerobot/columbia_cairlab_pusht_real` | UR5 (Diffusion Policy paper) | 136 | 27,808 | 10 | top 240x320, wrist | Used by Modo's real-data check (`scripts/real2sim/`) |
| `swarajgosavi/kikobot_pusht_real_v2` | SO-100 | 10 | 4,835 | 30 | laptop and phone 480x640 | Same arm family as `ModoArmPushT-v0`; small; joint-space actions (6-D) |
| `manro99/pusht_xarm`, `manro99/pusht_5cam` | xArm (name) | not in info.json | - | 10 | five cameras (5cam) | Older LeRobot format; needs inspection |
| `fangqi/pusht_real` | unknown | unknown | - | - | - | One 6 GB zip, no dataset card: skip unless a licence and description appear |

Next: read the licences; for `kikobot_pusht_real_v2`, check whether the T block's pose can be tracked in the
phone view (Modo's tracker needs a top-down view and a known board).
