"""ED Fig. 7e. Example touches and the most probable state at each touch.

We updated the example traces after refitting the five-state GLM-HMM
in ED Fig. 7g to the corrected touch sequences. We scored each animal's
complete sequence with one neutral interval between sessions before
selecting the 100 touches shown in each example.

The windows count classified touches on tasks 2 and 3. They cover touches
966–1065 for WT 242, 737–836 for SH 106 and 978–1077 for GT 103. Numbering
starts at 1.

In example_snippets.mat, the wt_center, sh_center and gt_center arrays
store 1 for center touches (1 - |y| > 0.20) and 0 for edge touches.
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

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gtstyle import *  # noqa: E402,F403

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "..", "data", "edfig7", "edfig7_e_touch_distributions")

WINDOWS = {"wt": (966, 1065), "sh": (737, 836), "gt": (978, 1077)}
MARGIN = 4                         # touches stored on each side of the window
N_STATES = 5                       # GLM-HMM states, labeled 1..N_STATES


def _state_line_panel(state, window, STY, color):
    """Step line of the MAP state for one example, aligned to the raster window."""
    K = N_STATES
    lo, hi = window
    x = np.arange(lo - MARGIN, hi + MARGIN + 1)
    fig, ax = plt.subplots(figsize=(1.020, 0.610), facecolor="w")
    fig.subplots_adjust(left=0.19, right=0.865, bottom=0.36, top=0.86)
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
        shown = np.asarray(E[f"{name}_center"], dtype=float).ravel()
        fig, ax = plt.subplots(figsize=(1.020, 0.610), facecolor="w")
        fig.subplots_adjust(left=0.19, right=0.865, bottom=0.36, top=0.86)
        ax.scatter(np.arange(lo - MARGIN, hi + MARGIN + 1), shown, s=STY.mk.pt,
                   c=[color], marker="s", edgecolors="none")
        ax.set_xlim(lo, hi)
        ax.set_ylim(-0.5, 1.5)
        ax.set_xticks([lo + 20, lo + 60, hi])          # the state line's ticks, so the rows align
        gt_axes(ax, STY, matlab_ticks=False)
        gt_figStyle(fig, STY)
        figs.append((f"raster_{name}", fig))

    # ---- p4-p6: GLM-HMM MAP-state step line, aligned under each raster -----
    for name, color in (("wt", STY.cmean[0]), ("sh", STY.cmean[1]), ("gt", STY.cmean[2])):
        fig = _state_line_panel(np.asarray(E[f"{name}_state"], dtype=float).ravel(), WINDOWS[name], STY, color)
        gt_figStyle(fig, STY)
        figs.append((f"stateline_{name}", fig))

    for i, (stem, fig) in enumerate(figs, start=1):
        gt_saveFig(fig, f"edfig7_e_touch_distributions_p{i}_{stem}", out_dir,
                   eps_from_pdf=(i <= 3))

    return [f for _, f in figs]


if __name__ == "__main__":
    main()
