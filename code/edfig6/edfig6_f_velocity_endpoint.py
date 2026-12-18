"""Extended Data Figure 6, panel f: relative-velocity endpoint, WT/SH/GT.

Data: `vel_quantified_data.mat`, variables `wt_f1_mat`, `sh_f1_mat` and
`gt_f1_mat`, per-animal vectors of 1000 slots. The plotted value is
100 × (1 − f1), where f1 is the absolute difference between the
partners’ relative-velocity shares.
Relative-velocity similarity was measured at the dyad level. Each eligible
WT dyad contributes one observation, indexed by the lower animal ID.
Mixed pairs contribute the SH or GT partner, including SH 117 in the
separate social test.

The day-six head tracks cover up to six hours at 60 frames per second.
Each of the 35 recordings uses its own n_frames (795,660 to 1,296,000).
Only two reach six hours. The velocity calculation uses tracked frames
within these lengths and preserves gaps in tracking.

Because of a prior failed pair trial, we excluded WT animal 294 and
its partner, animal 295, from the acute relative-velocity comparison
in ED Fig. 6f, leaving 17 WT pairs. We included the pre-pairing
attention data from animal 295 because we collected those data during
the single-housing stage of the experiment.

Plot: box and density-jittered scatter, one group per x position (WT, SH, GT),
figure size 1.821 x 2.000 in. Boxes show the median and quartiles, and
whiskers extend to the most extreme value within 0.75 x IQR of the box edge.
The y axis is fixed to [40, 100] percent.

Statistics: the three-group comparison drawn by gt_boxsig, i.e. a one-way
ANOVA (Welch's ANOVA when Levene's test rejects equal variance) with
Tukey-Kramer (or Games-Howell) post-hoc contrasts. Pairwise brackets appear
only when the omnibus test is significant; otherwise the panel is annotated
'ANOVA n/s'. The script prints counts and group means at run time.

The scatter jitter is unseeded, so the horizontal offsets of individual points
differ between runs.
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gtstyle import *  # noqa: E402,F403
from _f6common import WT_PAIRS, dyad_values

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "..", "data", "edfig6", "edfig6_f_velocity_endpoint")


def main(data_dir=DATA, out_dir=HERE):
    STY = gt_init()
    rng = np.random.default_rng()

    S = load_struct(os.path.join(data_dir, "vel_quantified_data.mat"))
    groups = dyad_values(S.wt_f1_mat, S.sh_f1_mat, S.gt_f1_mat,
                         WT_PAIRS, exclude={(294, 295)})
    r1, r2, r3 = (100.0 * (1.0 - f1) for f1 in groups)

    fig, ax = gt_boxscatter_figure(STY, fig_w=1.821, fig_h=2.000)
    gt_colorboxplot(ax, [r1, r2, r3], STY, whisker=0.75, rng=rng)
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(["WT", "SH", "GT"])
    ax.set_xlim(0.5, 3.5)
    ax.set_ylim(40, 100)
    gt_boxsig(ax, STY)          # three-group comparison, drawn after set_ylim
    ax.set_ylabel("Inter-animal similarity (%)", fontname=STY.font.name, fontsize=STY.font.lab)
    gt_axes(ax, STY)
    gt_color_xticklabels(ax, STY)
    gt_figStyle(fig, STY)
    gt_saveFig(fig, "edfig6_f_velocity_endpoint", out_dir)

    counts = [np.isfinite(x).sum() for x in (r1, r2, r3)]
    print(f"n = {counts[0]}/{counts[1]}/{counts[2]}, "
          f"means = {np.nanmean(r1):.4f}/{np.nanmean(r2):.4f}/{np.nanmean(r3):.4f}")

    return fig


if __name__ == "__main__":
    main()
