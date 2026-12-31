"""One colour-blind-safe palette for every ``benchmarks/plot_*.py`` script (issue #179).

The categorical colours are the Okabe-Ito set (Okabe and Ito, "Color Universal Design", 2008), which stays
distinguishable under the common colour-vision deficiencies. Neutral greys are for text, grids and references.

Copyright 2026 Priyanshu Yadav. Apache-2.0.
"""

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"        # Okabe-Ito "bluish green"
VERMILION = "#D55E00"
SKY = "#56B4E9"
PURPLE = "#CC79A7"       # Okabe-Ito "reddish purple"
YELLOW = "#F0E442"
GREY = "#999999"

INK, QUIET, GRID = "#191919", "#666666", "#e6e6e6"

CATEGORICAL = (BLUE, ORANGE, GREEN, VERMILION, SKY, PURPLE, YELLOW)


def use() -> None:
    """Make the categorical colours matplotlib's default colour cycle, for lines drawn without a colour."""
    try:   # matplotlib is optional: scripts that import it lazily still load without it
        import matplotlib as mpl
        from cycler import cycler
    except ImportError:
        return

    mpl.rcParams["axes.prop_cycle"] = cycler(color=list(CATEGORICAL))
