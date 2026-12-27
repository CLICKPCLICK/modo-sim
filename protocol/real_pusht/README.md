# Real Push-T Protocol

`protocol.json` fixes what a lab runs on a real Push-T rig so that its results can be checked and compared with Modo's: ten policies (five Diffusion Policy checkpoints with their SHA-256, the scripted planner at three noise levels, random and hold), twenty start poses with their seeds, 150 steps at 50 Hz per episode, and the success rule (final coverage at least 0.95). `episodes_template.csv` has the columns of the episode log.

How to run it, measure it and send the log: [docs/benchmark/real-protocol.md](../../docs/benchmark/real-protocol.md).

Do not edit `protocol.json` by hand; it is written by `python -m modo_sim.real.protocol make --out protocol/real_pusht/protocol.json`, and a test checks that it matches the code.
