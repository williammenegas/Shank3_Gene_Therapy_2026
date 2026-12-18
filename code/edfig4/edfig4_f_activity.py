"""Extended Data Figure 4, panel f: home-cage activity, WT/SH/GT.

Data: `Figure_S4f_data.mat`, variables `wt1`/`wt2`, `sh1`/`sh2` and
`gt1`/`gt2`, per-animal vectors padded to 1000 slots with NaN. The plotted
quantity is the share of movements away from the partner. Each minute
contributes equally. Sum states 23 and 24 for x1 (away) and 29 and 34
for x2 (toward). Plot x1 / (x1 + x2), leaving zero denominators missing.

Plot: box and density-jittered scatter, one group per x position (WT, SH, GT),
figure size 1.821 x 2.000 in. Boxes show the median and quartiles, and
whiskers extend to the most extreme value within 0.75 x IQR of the box edge.
The y axis is fixed to [0.4, 0.6].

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

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "..", "data", "edfig4", "edfig4_f_activity")


def main(data_dir=DATA, out_dir=HERE):
    STY = gt_init()
    rng = np.random.default_rng()

    S = load_struct(os.path.join(data_dir, "Figure_S4f_data.mat"))
    wt1 = np.asarray(S.wt1, dtype=float).ravel()
    wt2 = np.asarray(S.wt2, dtype=float).ravel()
    sh1 = np.asarray(S.sh1, dtype=float).ravel()
    sh2 = np.asarray(S.sh2, dtype=float).ravel()
    gt1 = np.asarray(S.gt1, dtype=float).ravel()
    gt2 = np.asarray(S.gt2, dtype=float).ravel()

    def away_fraction(away, toward):
        total = away + toward
        return np.divide(away, total, out=np.full_like(total, np.nan),
                         where=np.isfinite(total) & (total != 0))

    r1 = away_fraction(wt1, wt2)
    r2 = away_fraction(sh1, sh2)
    r3 = away_fraction(gt1, gt2)

    fig, ax = gt_boxscatter_figure(STY, fig_w=1.821, fig_h=2.000)
    gt_colorboxplot(ax, [r1, r2, r3], STY, whisker=0.75, rng=rng)
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(["WT", "SH", "GT"])
    ax.set_xlim(0.5, 3.5)
    ax.set_ylim(0.4, 0.6)
    gt_boxsig(ax, STY)          # three-group comparison, drawn after set_ylim
    ax.set_ylabel("Away / (toward + away)", fontname=STY.font.name, fontsize=STY.font.lab)
    gt_axes(ax, STY)
    gt_color_xticklabels(ax, STY)
    gt_figStyle(fig, STY)
    gt_saveFig(fig, "edfig4_f_activity", out_dir)

    print(f"n = {np.sum(~np.isnan(r1))}/{np.sum(~np.isnan(r2))}/{np.sum(~np.isnan(r3))}, "
          f"means = {np.nanmean(r1):.4f}/{np.nanmean(r2):.4f}/{np.nanmean(r3):.4f}")

    return fig


if __name__ == "__main__":
    main()
