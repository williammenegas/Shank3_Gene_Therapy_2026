"""Extended Data Figure 7, panel e: touch-by-touch sequences for one example
animal per group.

Data: `example_snippets.mat`, in this panel's data folder, holds one example
animal per group (rows 242 for WT, 106 for SH and 103 for GT, 1-based) over the
plotted window of 100 touches (WINDOWS: touches 1001-1100 for WT and GT and
736-835 for SH, counted over session types 2 and 3 joined end to end) plus
MARGIN = 4 touches on each side, which the axis limits cut. The SH window
shows the same touches as before v18; it moved because two duplicated type-2
sessions earlier in that animal's sequence were removed:
  `wt_center`, `sh_center`, `gt_center`   1 for a touch in the tablet center
                                           (1 - y_touches > 0.3), 0 for an
                                           outer touch
  `wt_state`, `sh_state`, `gt_state`       the most probable state of the
                                           GLM-HMM of panel g
                                           (`edfig7_g_glmhmm`, fitted on the
                                           same session types 2 and 3) at each
                                           touch, relabeled 1..K in ascending
                                           order of pooled center bias

The script produces the figures in this order.

  p1-p3    Raster of the touches over the window: a center touch is drawn at 1
           and an outer touch at 0. The first and last touch of the window are
           drawn at 0 so the raster reads clearly.
  p4-p6    The state per touch over the same window, as a step line, one per
           group.

The panel is descriptive; no statistical test is applied.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gtstyle import *  # noqa: E402,F403

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "..", "data", "edfig7", "edfig7_e_touch_distributions")

WINDOWS = {"wt": (1001, 1100), "sh": (736, 835), "gt": (1001, 1100)}
MARGIN = 4                         # touches stored on each side of the window
N_STATES = 5                       # GLM-HMM states, labeled 1..N_STATES


def _state_line_panel(state, window, STY, color):
    """Step line of the MAP state for one example, aligned to the raster window."""
    K = N_STATES
    lo, hi = window
    x = np.arange(lo - MARGIN, hi + MARGIN + 1)
    fig, ax = plt.subplots(figsize=(1.020, 0.610), facecolor="w")
    ax.step(x, state, where="post", color=color, lw=STY.lw.fit)
    ax.set_xlim(lo, hi)
    ax.set_ylim(0.5, K + 0.5)
    ax.set_xticks([lo + 20, lo + 60, hi])
    ax.set_yticks(sorted({1, (K + 1) // 2, K}))
    # matlab_ticks=False keeps the sparse ticks set above; the default
    # re-derives ticks via MaxNLocator and would restore all five y labels.
    gt_axes(ax, STY, matlab_ticks=False)
    return fig


def main(data_dir=DATA, out_dir=HERE):
    STY = gt_init()
    E = load_struct(os.path.join(data_dir, "example_snippets.mat"))

    figs = []

    # ---- p1-p3: center/outer raster over each example's window -------------
    for name, color in (("wt", STY.cmean[0]), ("sh", STY.cmean[1]), ("gt", STY.cmean[2])):
        lo, hi = WINDOWS[name]
        shown = np.asarray(E[f"{name}_center"], dtype=float).ravel().copy()
        # the first and last touch of the window are drawn at 0, so the example window reads clearly
        shown[MARGIN] = 0
        shown[MARGIN + hi - lo] = 0
        fig, ax = plt.subplots(figsize=(1.020, 0.610), facecolor="w")
        ax.scatter(np.arange(lo - MARGIN, hi + MARGIN + 1), shown, s=STY.mk.pt,
                   c=[color], marker="s", edgecolors="none")
        ax.set_xlim(lo, hi)
        ax.set_ylim(-0.5, 1.5)
        gt_axes(ax, STY)
        gt_figStyle(fig, STY)
        figs.append((f"raster_{name}", fig))

    # ---- p4-p6: GLM-HMM MAP-state step line, aligned under each raster -----
    for name, color in (("wt", STY.cmean[0]), ("sh", STY.cmean[1]), ("gt", STY.cmean[2])):
        fig = _state_line_panel(np.asarray(E[f"{name}_state"], dtype=float).ravel(), WINDOWS[name], STY, color)
        gt_figStyle(fig, STY)
        figs.append((f"stateline_{name}", fig))

    for i, (stem, fig) in enumerate(figs, start=1):
        gt_saveFig(fig, f"edfig7_e_touch_distributions_p{i}_{stem}", out_dir)

    return [f for _, f in figs]


if __name__ == "__main__":
    main()
