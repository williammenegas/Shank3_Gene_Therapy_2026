"""fig6_a1_radar_control.py

Figure 6, panel a, control condition: 16-endpoint radar of group means.

We recalculated the four cognitive endpoints for the control condition
using the updated touchscreen analyses in ED Fig. 7. We standardized each
measurement using the WT mean and sample standard deviation for this
condition and recalculated the group means and standard errors.

Each spoke represents one of the 16 endpoints in marm_beh_all.mat,
marm_soc_all.mat, marm_cog_all.mat and marm_fmri_all.mat. This panel
uses the <domain>_<group>_c fields.

Each spoke shows the group mean for one endpoint. The shaded band extends
one standard error on each side of the mean. The WT standard error is 1 /
sqrt(n), with n specific to that spoke. Closeness to the WT reference ring
indicates similarity to the WT mean. The enclosed area depends on the order
of the spokes.

The radial display spans -2.4 to +1.5. The control comparisons are
in Extended Data Fig. 9a-c.

The panel is descriptive: no statistical test is applied, and group sizes
vary by domain.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gtstyle import *  # noqa: E402,F403
from _f6common import DOMS, DOMLAB, local_build, local_radar  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "..", "data", "fig6", "fig6_a1_radar_control")


def main(data_dir=DATA, out_dir=HERE):
    STY = gt_init()
    STY.fs_tick = 7
    STY.fs_title = 8
    CMEAN = STY.cmean

    S = local_build(data_dir, DOMS, "c")

    FIG_W, FIG_H = 3.30, 3.10
    fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor="w")
    ax = fig.add_axes([0.03, 0.14, 0.94, 0.80])

    handles = local_radar(ax, S, "Control endpoints", CMEAN, STY)
    gt_panelLetter(ax, "a", STY, dy=1.04)

    fig.legend(handles, ["WT", "SH", "GT"], loc="lower center", ncol=3,
               frameon=False, fontsize=7, handlelength=1.4,
               bbox_to_anchor=(0.5, 0.0))

    print("Figure 6a: Control radar")
    print("  16 endpoints, group mean z-score +/- SE")
    for ep in S:
        wt = ep.wt[~np.isnan(ep.wt)]
        sh = ep.sh[~np.isnan(ep.sh)]
        gt = ep.gt[~np.isnan(ep.gt)]
        print(f"  {ep.name:<6}  WT {wt.mean():+5.2f}   SH {sh.mean():+5.2f}   GT {gt.mean():+5.2f}")

    gt_figStyle(fig, STY)
    gt_saveFig(fig, "fig6_a1_radar_control", out_dir, eps_from_pdf=True)
    return fig


if __name__ == "__main__":
    main()
