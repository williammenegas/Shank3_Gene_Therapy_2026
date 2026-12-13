"""
fig4_f_touch_centrality.py

Figure 4, panel f: fraction of screen touches falling in the central region
(WT, SH, GT).

Data. Fields wt_center / sh_center / gt_center of center_type1_data.mat,
center_type4_data.mat and center_type5_data.mat (one file per session type):
one row per animal (1000-slot axis), one value per touch, 1 for a touch in the
tablet center and 0 for a touch at the periphery, the animal's sessions joined
end to end, NaN only after its last touch. An animal's fraction of central
touches on a session type is 1 minus its share of 0s, as the original analysis
computed it. The script averages the three session types within animal, so
each point is one animal's mean fraction of central touches across session
types 1, 4 and 5.

Display. The shared gt_colorboxplot helper draws one box per group (median,
quartiles, whiskers at 0.75*IQR) with jittered individual animals.

Statistics. The shared three-group test (gt_boxsig): Levene-gated one-way
ANOVA (Welch when variances are unequal) with Tukey-Kramer post-hoc.
Pairwise brackets are drawn only when the omnibus test is significant.

Point jitter is unseeded, so horizontal offsets of individual animals differ
slightly between runs.
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gtstyle import *  # noqa: E402,F403

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "..", "data", "fig4", "fig4_f_touch_centrality")

TYPE_FILES = ["center_type1_data.mat", "center_type4_data.mat", "center_type5_data.mat"]


def fraction_in_center(rows):
    """Per animal: 1 minus the share of 0s among its touches, NaN for an
    animal with no touches."""
    rows = np.asarray(rows, dtype=float)
    n = np.sum(~np.isnan(rows), axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, 1 - np.sum(rows == 0, axis=1) / n, np.nan)


def main(data_dir=DATA, out_dir=HERE):
    STY = gt_init()
    rng = np.random.default_rng()

    wt_cols, sh_cols, gt_cols = [], [], []
    for fn in TYPE_FILES:
        S = load_struct(os.path.join(data_dir, fn))
        wt_cols.append(fraction_in_center(S.wt_center))
        sh_cols.append(fraction_in_center(S.sh_center))
        gt_cols.append(fraction_in_center(S.gt_center))

    with np.errstate(invalid="ignore"):
        r1 = np.nanmean(np.column_stack(wt_cols), axis=1)
        r2 = np.nanmean(np.column_stack(sh_cols), axis=1)
        r3 = np.nanmean(np.column_stack(gt_cols), axis=1)

    fig, ax = gt_boxscatter_figure(STY)
    gt_colorboxplot(ax, [r1, r2, r3], STY, rng=rng)
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(["WT", "SH", "GT"])
    ax.set_xlim(0.5, 3.5)
    ax.set_ylim(0.2, 1.0)
    gt_boxsig(ax, STY)          # house 3-group test, drawn after ylim
    ax.set_ylabel("Fraction in center", fontname=STY.font.name, fontsize=STY.font.lab)
    gt_axes(ax, STY)
    gt_color_xticklabels(ax, STY)
    gt_figStyle(fig, STY)
    gt_saveFig(fig, "fig4_f_touch_centrality", out_dir)

    print(f"n = {np.sum(~np.isnan(r1))}/{np.sum(~np.isnan(r2))}/{np.sum(~np.isnan(r3))}, "
          f"means = {np.nanmean(r1):.4f}/{np.nanmean(r2):.4f}/{np.nanmean(r3):.4f}")

    return fig


if __name__ == "__main__":
    main()
