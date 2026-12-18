"""Fig. 4j. Combined usage of the four more center-biased states.

We recalculated state occupancy after refitting the GLM-HMM in Fig. 4i
to the corrected touch sequences, with one neutral interval between
sessions. For each animal, we averaged the state probabilities within
each session and gave equal weight to sessions with at least 10
classified touches.

State 3 (zero-based index, labeled s4) had the lowest median center
bias. state3.mat stores its occupancy as a percentage in r1, r2 and r3
for WT, SH and GT, respectively. We plotted 100 minus this percentage
on a 0–100 scale. This gives the combined usage of states 0, 1, 2 and 4.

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
DATA = os.path.join(HERE, "..", "..", "data", "fig4", "fig4_j_state_occupancy")


def main(data_dir=DATA, out_dir=HERE):
    STY = gt_init()
    rng = np.random.default_rng()

    S = load_struct(os.path.join(data_dir, "state3.mat"))
    r1 = 100.0 - np.asarray(S.r1, dtype=float).ravel()
    r2 = 100.0 - np.asarray(S.r2, dtype=float).ravel()
    r3 = 100.0 - np.asarray(S.r3, dtype=float).ravel()

    fig, ax = gt_boxscatter_figure(STY)
    gt_colorboxplot(ax, [r1, r2, r3], STY, rng=rng)
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(["WT", "SH", "GT"])
    ax.set_xlim(0.5, 3.5)
    ax.set_ylim(0.0, 100.0)
    # Keep both bracket rows clear of the high-occupancy observations.
    ax.set_position([0.40, 0.13, 0.56, 0.70])
    gt_boxsig(ax, STY, y_frac=1.035, step_frac=0.085)
    ax.set_ylabel("Center-biased state usage rate", fontname=STY.font.name, fontsize=STY.font.lab)
    gt_axes(ax, STY)
    gt_color_xticklabels(ax, STY)
    gt_figStyle(fig, STY)
    gt_saveFig(fig, "fig4_j_state_occupancy", out_dir)

    print(f"n = {np.sum(~np.isnan(r1))}/{np.sum(~np.isnan(r2))}/{np.sum(~np.isnan(r3))}, "
          f"means = {np.nanmean(r1):.4f}/{np.nanmean(r2):.4f}/{np.nanmean(r3):.4f}")

    return fig


if __name__ == "__main__":
    main()
