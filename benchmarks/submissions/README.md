# Leaderboard submissions

Add your result here through a pull request: the JSON that `modo-eval --track mixed` (or `--track gpu`) writes,
renamed to `<your_model>.json`. The pull request runs `scripts/check_submission.py`, which checks that the file
scores exactly the track's policies and start states (dev start states from 200000) with Protocol 1.0, horizon
150 and MuJoCo 4.2.0 (`pip install "modo-sim[bench]"`), and writes your scores to the job summary. In the pull
request, link the code or weights of your world model. Reference models (physics oracle, frozen world) are not
submissions.
