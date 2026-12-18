"""fig6_e3_forest_gtsh.py

Figure 6, panel e, third forest plot: the GT-versus-SH movement per endpoint,
test condition. This is the contrast on which the endpoint that is not
rescued is identified: GT does not move away from SH there as it does on the
other endpoints.

Data. marm_beh_all.mat, marm_soc_all.mat, marm_cog_all.mat and
marm_fmri_all.mat, test-condition fields (<domain>_<group>_t), giving 16
endpoints in four domains. Values are z-scored to WT separately within each
condition.

Display. One row per endpoint, in domain order. The marker is Hedges' g for
the GT-minus-SH contrast and the horizontal line is its 95 per cent
confidence interval, against a vertical reference at zero. The endpoint that
is not rescued by gene therapy is shaded.

Display limits. The upper end of the 95% confidence interval for
behavioral endpoint 1 reaches +3.5833. The plot stops at +3.5. The
calculations retain the full interval.

We recalculated the test cognitive endpoints from the updated touchscreen
analyses and repeated the GT versus SH comparison. We updated Hedges' g,
the 95% confidence intervals and the permutation p-values. We applied
the Benjamini-Hochberg correction across all 16 endpoints for this
contrast in the test condition.

The two-sided tests use 20,000 permutations per endpoint by default.
The strip shows the adjusted p-values (q). Color intensity follows
-log10(q) and saturates at q = 0.001. Pass use_cache=False to recompute
the permutation results.

Effect sizes are Hedges' g, Cohen's d with the small-sample correction that
removes the upward bias of d at these group sizes.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gtstyle import *  # noqa: E402,F403
from _f6common import (  # noqa: E402
    DOMS, DOMLAB, local_build, local_forest, local_sigstrip, local_contrast,
    compute_perm_p, load_permcache, save_permcache,
)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "..", "data", "fig6", "fig6_a1_radar_control")

WHICH = "gtsh"
PANEL_NAME = "fig6_e3_forest_gtsh"


def main(data_dir=DATA, out_dir=HERE, nperm=20000, use_cache=True):
    STY = gt_init()
    STY.fs_tick = 7
    STY.fs_ticksm = 6
    STY.fs_lab = 7
    STY.fs_title = 8
    STY.fs_star = 8
    CMEAN = STY.cmean
    CGTWT = STY.clr.gtwt

    S = local_build(data_dir, DOMS, "t")

    AX_W, AX_H = 1.30, 2.30
    MARGIN_L, MARGIN_R, MARGIN_B, MARGIN_T = 0.62, 0.42, 0.42, 0.32
    STRIP_W, STRIP_GAP = 0.16, 0.04
    FIG_W = MARGIN_L + AX_W + STRIP_GAP + STRIP_W + MARGIN_R
    FIG_H = MARGIN_B + AX_H + MARGIN_T

    fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor="w")
    ax = fig.add_axes([MARGIN_L / FIG_W, MARGIN_B / FIG_H, AX_W / FIG_W, AX_H / FIG_H])
    local_forest(ax, S, WHICH, "GT - SH", True, CMEAN, CGTWT, STY)

    axs = fig.add_axes([(MARGIN_L + AX_W + STRIP_GAP) / FIG_W, MARGIN_B / FIG_H,
                         STRIP_W / FIG_W, AX_H / FIG_H])

    cache = load_permcache(PANEL_NAME) if use_cache else None
    p = compute_perm_p(S, WHICH, nperm, cache=cache)
    if use_cache:
        save_permcache(PANEL_NAME, cache)
    q = gt_bh(p)
    local_sigstrip(axs, S, WHICH, q, CMEAN, CGTWT, STY)

    print("Figure 6e: Test, GT - SH movement")
    g = np.full(len(S), np.nan)
    lo = g.copy()
    hi = g.copy()
    for i, ep in enumerate(S):
        gi, _, ci = local_contrast(ep, WHICH)
        g[i], lo[i], hi[i] = gi, ci[0], ci[1]
    for i, ep in enumerate(S):
        print(f"  {ep.name:<6} g = {g[i]:+5.2f} [{lo[i]:+5.2f} {hi[i]:+5.2f}]  "
              f"p = {p[i]:<9.3g} q = {q[i]:.3g}")
    nsig = int(np.sum(q < PSTAR_T1))
    print(f"  {nsig}/{len(S)} endpoints with q < {PSTAR_T1:g}")

    gt_figStyle(fig, STY)
    gt_saveFig(fig, "fig6_e3_forest_gtsh", out_dir)
    return fig


if __name__ == "__main__":
    main()
