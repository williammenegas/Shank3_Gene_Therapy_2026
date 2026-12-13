"""
fig4_g_touch_distributions.py

Figure 4, panel g: touch-by-touch sequences for one example animal per group
(WT, SH, GT).

Data. example_snippets.mat, in this panel's data folder, holds the three example
animals, rows 269 (WT), 112 (SH) and 110 (GT), the same animals shown in panel
e, over the plotted window of 100 touches (WINDOWS: touches 901-1000 for WT,
581-680 for SH and 889-988 for GT, counted over all five session types joined
end to end) plus MARGIN = 4 touches on each side, which the axis limits cut:
  wt_center, sh_center, gt_center   1 for a touch in the tablet center
                                     (1 - y_touches > 0.3), 0 for an outer touch
  wt_state, sh_state, gt_state       the most probable state of the GLM-HMM of
                                     panel i (fig4_i_glmhmm.py) at each touch,
                                     relabeled 1..K in ascending order of pooled
                                     center bias, so a higher line means a more
                                     center-biased state and the labeling is
                                     comparable across the three examples

The script writes six sub-panels, in rows of three (WT, SH, GT):

  p1-p3  Raster of the touches over the window: a center touch is drawn at 1 and
         an outer touch at 0. The first and last touch of the window are drawn
         at 0 for display.
  p4-p6  The state per touch over the same window, as a step line.

The panel is descriptive; no statistical test is applied. The state line is
a decode of the fitted model, not a test.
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

WINDOWS = {"wt": (901, 1000), "sh": (581, 680), "gt": (889, 988)}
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
        shown = np.asarray(E[f"{name}_center"], dtype=float).ravel().copy()
        # Display convention: the first and last touch of the window are drawn at 0.
        shown[MARGIN] = 0
        shown[MARGIN + last - first] = 0
        fig, ax = plt.subplots(figsize=(1.020, 0.610), facecolor="w")
        ax.scatter(np.arange(first - MARGIN, last + MARGIN + 1), shown, s=STY.mk.pt,
                   c=[color], marker="s", edgecolors="none")
        ax.set_xlim(first, last)
        ax.set_ylim(-0.5, 1.5)
        _finish_axes(fig, ax, STY, xticks=[first + 19, first + 59, last], yticks=[-0.5, 0.5, 1.5])
        gt_figStyle(fig, STY)
        figs.append((f"raster_{name}", fig))

    # p4-p6: GLM-HMM MAP-state step line, aligned under each raster.
    for name, color in (("wt", STY.cmean[0]), ("sh", STY.cmean[1]), ("gt", STY.cmean[2])):
        fig = _state_line_panel(np.asarray(E[f"{name}_state"], dtype=float).ravel(),
                                WINDOWS[name], STY, color)
        gt_figStyle(fig, STY)
        figs.append((f"stateline_{name}", fig))

    for i, (stem, fig) in enumerate(figs, start=1):
        gt_saveFig(fig, f"fig4_g_touch_distributions_p{i}_{stem}", out_dir)

    return [f for _, f in figs]


if __name__ == "__main__":
    main()
