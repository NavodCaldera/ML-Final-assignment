"""One matplotlib style for every figure (report, slides, notebooks).

Follows the course labs' conventions: no top/right spines, a light grid, and a left-aligned title that states the
finding. Colours come from a colour-blind-checked palette (blue / orange / aqua pass the all-pairs CVD check);
orange and aqua have low contrast on white, so charts that use them always carry a legend or direct labels.
"""

from __future__ import annotations

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
SEASON_COLORS = {"Maha": BLUE, "Yala": ORANGE}
NEUTRAL = "#c2c2c2"  # de-emphasised marks
INK, INK_SECONDARY, GRID = "#191919", "#666666", "#e7e7e7"
RED = "#ec4647"

# Diverging map for correlations: blue (negative) -> grey (zero) -> red (positive).
DIVERGING = LinearSegmentedColormap.from_list("blue_grey_red", ["#1b64be", "#efefef", RED])
# Sequential single-hue map (light = low, dark = high).
SEQUENTIAL = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#519ced", "#0e3d7e"])


def apply_style() -> None:
    """Set matplotlib defaults once at the start of a script or notebook."""
    mpl.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 160,
            "savefig.bbox": "tight",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelcolor": INK_SECONDARY,
            "axes.edgecolor": NEUTRAL,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.axisbelow": True,
            "axes.prop_cycle": mpl.cycler(color=[BLUE, ORANGE, AQUA]),
            "xtick.color": INK_SECONDARY,
            "ytick.color": INK_SECONDARY,
            "text.color": INK,
            "legend.frameon": False,
            "lines.linewidth": 2.0,
        }
    )
