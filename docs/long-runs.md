# Long runs: stop and resume

Free notebooks stop: Kaggle ends a session after 12 hours, Colab sooner. Every script that can run for a long time
saves each finished piece of work as it goes, so a stopped run continues where it stopped instead of starting
again. `modo_sim.bench.resume` is the one place to import the helpers from.

## For users

Scripts built on the SQLite checkpoint (`benchmarks/fidelity.py`, `benchmarks/chaos_map.py`,
`benchmarks/fqe_baseline.py`) keep `<out>.partial.sqlite3` next to the output:

```bash
python benchmarks/fidelity.py --world-model wm.pt --out run.json --max-minutes 660   # stops cleanly, exit code 3
python benchmarks/fidelity.py --world-model wm.pt --out run.json --resume            # continues
```

Without `--resume` a run refuses to overwrite an existing partial file. A resume with other settings or inputs
(a changed model file, another seed count, edited benchmark code) is refused instead of mixing results.

Scripts built on part files (`benchmarks/exploitability.py`, `benchmarks/exploitation_curve.py`) save one JSON
file per finished unit under `<out>/.../episodes/` and continue automatically when run again with the same
`--out`. To carry a stopped Kaggle run into a new session, attach the output folder as an input, copy it to the
same `--out` path and run the same command.

## For script authors

Pick a store:

| | `Checkpoint` | `PartStore` |
|---|---|---|
| Storage | one SQLite file, `<out>.partial.sqlite3` | a folder of `<key>.json` files and a `.manifest` |
| Worker processes may write | yes | one process per folder |
| Values | bytes, JSON, NumPy arrays | JSON |
| Good for | many small units, parallel pools | readable units you may copy between sessions |

Both follow the same rules:

1. **Settings decide reuse.** Pass everything that changes a unit's result: parameters, `file_identity(path)` of
   every input file, and `code_identity()` where outputs depend on benchmark code. Opening saved work with other
   settings raises `ValueError`.
2. **A unit is saved whole or not at all.** Writes are atomic; a stop during a write leaves the old state.
3. **Stop between units.** With a deadline (`deadline_from(args.max_minutes)`), saving a unit raises
   `StoppedEarly` once the time is up; catch it in `main`, print how to resume and exit with code 3.
4. **Write the output last, atomically.** `write_json` (or `Checkpoint.finish`) writes the final file; remove the
   partial state only after that succeeds.

A minimal `PartStore` script:

```python
from modo_sim.bench.resume import PartStore, StoppedEarly, deadline_from, file_identity, write_json

store = PartStore(out / "parts", {"model": file_identity(model_path), "seeds": seeds, "horizon": horizon},
                  deadline=deadline_from(args.max_minutes), log=print)
try:
    rows = [store.get_or_run(f"s{seed}", lambda seed=seed: run_one(seed)) for seed in seed_list]
except StoppedEarly:
    print(f"stopped: {len(store.keys())} units saved; run the same command again to continue")
    raise SystemExit(3)
write_json(out / "result.json", summarise(rows))
```

A minimal `Checkpoint` script follows `benchmarks/chaos_map.py`: `add_resume_options(parser)`,
`Checkpoint.start(out, settings, args.resume, deadline)`, `get_json` / `put_json` per unit, and
`checkpoint.finish(out, result)`.

Test the resume, not only the run: stop a small run part-way (raise from the unit function, or give a deadline of
`0.0`), resume it, and compare the output with an uninterrupted run, as `tests/test_resume.py` does.
