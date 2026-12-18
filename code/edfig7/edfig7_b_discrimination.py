"""ED Fig. 7b. Mean rewarded touches per free-reward session.

Every valid touch in the free-reward task earned a reward. Blocks were a
way of storing touches and had no role in the task design. We eliminated
a concatenation bug that could cause the first recorded row of touches
in a session to be appended twice consecutively during the first loop
iteration containing touch data. We counted each touch once, including
all touches in a partially completed final block.

We counted 18,055 rewarded touches across 160 sessions. We averaged the
counts from the 158 sessions with at least five touches, giving each
eligible session equal weight within each animal and group.

total_reward_type1_data.mat stores the means in num_trials_wt,
num_trials_sh and num_trials_gt. Each vector has 1,000 slots indexed by
animal ID, with NaN for missing values. The y-axis runs from 0 to 400
rewarded touches per session.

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
DATA = os.path.join(HERE, "..", "..", "data", "edfig7", "edfig7_b_discrimination")


def main(data_dir=DATA, out_dir=HERE):
    """Draw the number-of-trials box plot."""
    STY = gt_init()
    rng = np.random.default_rng()

    S = load_struct(os.path.join(data_dir, "total_reward_type1_data.mat"))
    r1 = np.asarray(S.num_trials_wt, dtype=float).ravel()
    r2 = np.asarray(S.num_trials_sh, dtype=float).ravel()
    r3 = np.asarray(S.num_trials_gt, dtype=float).ravel()

    fig, ax = gt_boxscatter_figure(STY, fig_w=1.821, fig_h=2.000)
    gt_colorboxplot(ax, [r1, r2, r3], STY, whisker=0.75, rng=rng)
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(["WT", "SH", "GT"])
    ax.set_xlim(0.5, 3.5)
    ax.set_ylim(0, 400)
    gt_boxsig(ax, STY)          # three-group comparison, drawn after set_ylim
    ax.set_ylabel("Mean rewarded touches\nper session", fontname=STY.font.name, fontsize=STY.font.lab)
    fig.subplots_adjust(left=0.37)
    gt_axes(ax, STY)
    gt_color_xticklabels(ax, STY)
    gt_figStyle(fig, STY)
    gt_saveFig(fig, "edfig7_b_discrimination", out_dir)

    print(f"n = {np.sum(~np.isnan(r1))}/{np.sum(~np.isnan(r2))}/{np.sum(~np.isnan(r3))}, "
          f"means = {np.nanmean(r1):.2f}/{np.nanmean(r2):.2f}/{np.nanmean(r3):.2f}")

    return fig


if __name__ == "__main__":
    main()
