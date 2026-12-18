"""Fig. 4g. Example touches and the most probable state at each touch.

We updated the example traces after refitting the five-state GLM-HMM
in Fig. 4i to the corrected touch sequences. We scored each animal's
complete sequence with one neutral interval between sessions before
selecting the 100 touches shown in each example.

The model uses tasks 1, 4 and 5. The displayed windows count classified
touches on tasks 4 and 5 only. They cover touches 773–872 for WT 269,
432–531 for SH 112 and 652–751 for GT 110. Numbering starts at 1.

In example_snippets.mat, the wt_center, sh_center and gt_center arrays
store 1 for center touches (1 - |y| > 0.25) and 0 for edge touches.
The wt_state, sh_state and gt_state arrays give the most probable state
at the same touches, ranked from 1 to 5 by increasing median center bias
across groups. Four extra touches at each end lie outside the plot.

Panels p1–p3 show the touch rasters and p4–p6 show the corresponding
state traces in WT, SH and GT order. No statistical test is applied.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import ticker

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gtstyle import *  # noqa: E402,F403

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "..", "data", "fig4", "fig4_g_touch_distributions")

WINDOWS = {"wt": (773, 872), "sh": (432, 531), "gt": (652, 751)}
MARGIN = 4                     # touches stored on each side of the window
N_STATES = 5                   # GLM-HMM states, labeled 1..N_STATES


def _state_line_panel(state, window, STY, color):
    """MAP-state step line for one example animal, over the raster window."""
    K = N_STATES
    first, last = window
    x = np.arange(first - MARGIN, last + MARGIN + 1)
    fig, ax = plt.subplots(figsize=(1.020, 0.610), facecolor="w")
    ax.step(x, state, where="post", color=color, lw=STY.lw.fit)
    ax.set_xlim(first, last)                       # same window as the raster
    ax.set_ylim(0.5, K + 0.5)
    # Three y ticks (first, middle, last state), matching the tick density of
    # the other sub-panels; the panel is too short for K integer labels.
    yt = sorted({1, (K + 1) // 2, K})
    _finish_axes(fig, ax, STY, xticks=[first + 19, first + 59, last], yticks=yt)
    return fig


def _finish_axes(fig, ax, STY, xticks=None, yticks=None, xnbins=None, ynbins=None):
    """Set the tick locations and the subplot margins for one sub-panel.

    Each sub-panel is 1.02 x 0.61 in and is exported at exactly that page
    size, so matplotlib's default margins leave too little room for a 7 pt
    tick label. The margins set here reserve space for the tick labels; data,
    axis limits, colors and marker sizes are unaffected.
    """
    fig.subplots_adjust(left=0.34, right=0.88, bottom=0.36, top=0.86)
    if xticks is not None:
        ax.set_xticks(xticks)
    elif xnbins is not None:
        ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=xnbins, steps=[1, 2, 5, 10]))
    if yticks is not None:
        ax.set_yticks(yticks)
    elif ynbins is not None:
        ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=ynbins, steps=[1, 2, 5, 10]))
    gt_axes(ax, STY, matlab_ticks=False)


def main(data_dir=DATA, out_dir=HERE):
    STY = gt_init()
    E = load_struct(os.path.join(data_dir, "example_snippets.mat"))

    figs = []

    # p1-p3: center/outer raster over each example's touch window.
    for name, color in (("wt", STY.cmean[0]), ("sh", STY.cmean[1]), ("gt", STY.cmean[2])):
        first, last = WINDOWS[name]
        shown = np.asarray(E[f"{name}_center"], dtype=float).ravel()
        fig, ax = plt.subplots(figsize=(1.020, 0.610), facecolor="w")
        ax.scatter(np.arange(first - MARGIN, last + MARGIN + 1), shown, s=STY.mk.pt,
                   c=[color], marker="s", edgecolors="none")
        ax.set_xlim(first, last)
        ax.set_ylim(-0.5, 1.5)
        _finish_axes(fig, ax, STY, xticks=[first + 19, first + 59, last], yticks=[0, 1])
        gt_figStyle(fig, STY)
        figs.append((f"raster_{name}", fig))

    # p4-p6: GLM-HMM MAP-state step line, aligned under each raster.
    for name, color in (("wt", STY.cmean[0]), ("sh", STY.cmean[1]), ("gt", STY.cmean[2])):
        fig = _state_line_panel(np.asarray(E[f"{name}_state"], dtype=float).ravel(),
                                WINDOWS[name], STY, color)
        gt_figStyle(fig, STY)
        figs.append((f"stateline_{name}", fig))

    for i, (stem, fig) in enumerate(figs, start=1):
        gt_saveFig(fig, f"fig4_g_touch_distributions_p{i}_{stem}", out_dir,
                   eps_from_pdf=(i <= 3))

    return [f for _, f in figs]


if __name__ == "__main__":
    main()
