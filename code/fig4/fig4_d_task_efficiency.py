"""Fig. 4d. Mean efficiency on the moving-box and working-memory tasks.

We recalculated efficiency after correcting the session-loading errors
described in Fig. 4c. Partially completed trials contribute to the counts.
For each animal and task, we combined sessions with at least five touches.
Efficiency is 1 - sum(count_a) / sum(count_b). The counts refer to trials
with a touch in the last and first columns, respectively, in Zenodo's
fig4/1_efficiency/efficiency_per_session.csv.

The files t_efficiency_type4_data.mat and t_efficiency_type5_data.mat
store eff_wt, eff_sh and eff_gt as 1,000-slot vectors indexed by animal ID.
We subtracted each task's WT mean and averaged the available centered
values for each animal. Both tasks have equal weight. An animal with
only one task contributes its value for that task.

The y-axis limits of -0.4 to 0.4 clip the point for WT 203. The full
value contributes to the box plot and the statistical analysis.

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
DATA = os.path.join(HERE, "..", "..", "data", "fig4", "fig4_d_task_efficiency")


def main(data_dir=DATA, out_dir=HERE):
    """Draw the task 4+5 reward-rate box plot.

    One value lies outside the y limits [-0.4, 0.4]: WT 203, 0.4076. Its marker
    is clipped when plotted, but the value is included in the statistical
    analysis and the box-plot construction.
    """
    STY = gt_init()
    rng = np.random.default_rng()

    S4 = load_struct(os.path.join(data_dir, "t_efficiency_type4_data.mat"))
    S5 = load_struct(os.path.join(data_dir, "t_efficiency_type5_data.mat"))

    def centered(S):
        wt = np.asarray(S.eff_wt, dtype=float).ravel()
        sh = np.asarray(S.eff_sh, dtype=float).ravel()
        gt = np.asarray(S.eff_gt, dtype=float).ravel()
        wt_mean = np.nanmean(wt)
        return wt - wt_mean, sh - wt_mean, gt - wt_mean

    wt4, sh4, gt4 = centered(S4)
    wt5, sh5, gt5 = centered(S5)

    with np.errstate(invalid="ignore"):
        r1 = np.nanmean(np.column_stack([wt4, wt5]), axis=1)
        r2 = np.nanmean(np.column_stack([sh4, sh5]), axis=1)
        r3 = np.nanmean(np.column_stack([gt4, gt5]), axis=1)

    fig, ax = gt_boxscatter_figure(STY)
    gt_colorboxplot(ax, [r1, r2, r3], STY, rng=rng)
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(["WT", "SH", "GT"])
    ax.set_xlim(0.5, 3.5)
    ax.set_ylim(-0.4, 0.4)
    gt_boxsig(ax, STY)          # house 3-group test, drawn after ylim
    ax.set_ylabel("Reward rate (task 4+5)", fontname=STY.font.name, fontsize=STY.font.lab)
    gt_axes(ax, STY)
    gt_color_xticklabels(ax, STY)
    gt_figStyle(fig, STY)
    gt_saveFig(fig, "fig4_d_task_efficiency", out_dir)

    print(f"n = {np.sum(~np.isnan(r1))}/{np.sum(~np.isnan(r2))}/{np.sum(~np.isnan(r3))}, "
          f"means = {np.nanmean(r1):.4f}/{np.nanmean(r2):.4f}/{np.nanmean(r3):.4f}")

    return fig


if __name__ == "__main__":
    main()
