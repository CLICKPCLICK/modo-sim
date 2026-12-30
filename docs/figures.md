# Figures and their sources

Figures in the docs and the paper are drawn by scripts from committed results only. `docs/figures.json` records,
for every figure under `docs/assets/` and `research/paper/figures/`, how it was made (issue #485):

| Kind | Meaning | What the registry records |
| --- | --- | --- |
| `data` | a plot of measured numbers | the script, the committed input files (paths or patterns under `research/results/`) and the command that redraws it |
| `render` | an animation of one episode | the script; it carries no measured numbers |
| `illustration` | a banner, a diagram or a gallery frame | a note saying why no data script draws it |
| `gap` | a data figure whose script or inputs are not recorded yet | the open issue that will fix it |

Two checks use it:

```bash
python scripts/check_figures.py                # every figure has an entry; scripts and inputs exist
python scripts/check_figures.py --regenerate   # redraw each data figure in a temporary folder and compare pixels
```

`tests/test_figures.py` runs the first check in CI, so a new figure without an entry fails the tests. The
`Figures` workflow runs `--regenerate` on pull requests that touch figures, plotting scripts or results. It is
advisory, because a different Matplotlib version or font can change pixels without changing the data.

## Adding a figure

1. Draw it with a script that reads only files under `research/results/` (or simulates from fixed seeds).
2. Add an entry to `docs/figures.json` with `kind`, `script`, `inputs` and `command` (`{out}` is the output file,
   `{tmp}` a temporary folder; `copy` lists files the script needs in that folder).
3. Run `python scripts/check_figures.py --regenerate` and check that your figure is redrawn identically.

At the time of writing, 12 figures are redrawn identically from their scripts. Three are open gaps tracked in
issue #585: `fidelity_scatter.png` (the six input files were not recorded) and the two README versions of
`rank-vs-verdict` (the plotting script is not in the repository).
