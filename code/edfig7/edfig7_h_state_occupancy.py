"""ED Fig. 7h. Combined usage of the four more center-biased states.

We recalculated state occupancy after refitting the GLM-HMM in ED Fig. 7g
to the corrected touch sequences, with one neutral interval between
sessions. For each animal, we averaged the state probabilities within
each session and gave equal weight to sessions with at least 10
classified touches.

State 3 (zero-based index, labeled s4) had the lowest median center
bias. state3_control.mat stores its occupancy as a percentage in
r1_control, r2_control and r3_control
for WT, SH and GT, respectively. We plotted (100 - stored percentage) / 100
on a 0–1 scale. This gives the combined usage of states 0, 1, 2 and 4.

The boxes show the median and quartiles. Whiskers extend to the most
extreme values within 0.75 times the interquartile range of each box edge.
Each point represents one animal. Horizontal jitter varies between runs.

The three-group comparison uses one-way ANOVA with Tukey-Kramer tests
or, if Levene's test rejects equal variances, Welch ANOVA with Games-Howell
tests. Pairwise brackets are shown only for a significant omnibus test.
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gtstyle import *  # noqa: E402,F403

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "..", "data", "edfig7", "edfig7_h_state_occupancy")


def main(data_dir=DATA, out_dir=HERE):
    STY = gt_init()
    rng = np.random.default_rng()

    S = load_struct(os.path.join(data_dir, "state3_control.mat"))
    r1 = (100 - np.asarray(S.r1_control, dtype=float).ravel()) / 100.0
    r2 = (100 - np.asarray(S.r2_control, dtype=float).ravel()) / 100.0
    r3 = (100 - np.asarray(S.r3_control, dtype=float).ravel()) / 100.0

    fig, ax = gt_boxscatter_figure(STY, fig_w=1.821, fig_h=2.000)
    gt_colorboxplot(ax, [r1, r2, r3], STY, whisker=0.75, rng=rng)
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(["WT", "SH", "GT"])
    ax.set_xlim(0.5, 3.5)
    ax.set_ylim(0, 1)
    # Reserve space above the unit interval for the omnibus test label.
    ax.set_position([0.40, 0.13, 0.56, 0.76])
    gt_boxsig(ax, STY, y_frac=1.02)
    ax.set_ylabel("Center-biased state usage rate", fontname=STY.font.name, fontsize=STY.font.lab)
    gt_axes(ax, STY)
    gt_color_xticklabels(ax, STY)
    gt_figStyle(fig, STY)
    gt_saveFig(fig, "edfig7_h_state_occupancy", out_dir)

    print(f"n = {np.sum(~np.isnan(r1))}/{np.sum(~np.isnan(r2))}/{np.sum(~np.isnan(r3))}, "
          f"means = {np.nanmean(r1):.2f}/{np.nanmean(r2):.2f}/{np.nanmean(r3):.2f}")

    return fig


if __name__ == "__main__":
    main()
