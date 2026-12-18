"""edfig9_b_control_gtwt.py -- Extended Data Fig. 9, panel b.

GT-versus-WT effect size per endpoint in the CONTROL condition: the
control-condition counterpart of the test-condition GT-versus-WT forest in
Figure 6e.

WHAT IS PLOTTED. A forest plot of Hedges' g with its 95% confidence interval,
one row per endpoint, across the 16 endpoints of the four domains (behavior,
social, cognition, fMRI), with a q-value strip alongside. The number of
animals depends on the endpoint: WT 13 to 43 and GT 6 to 8 (6 only for social
attention).

DATA. marm_{beh,soc,cog,fmri}_all.mat, the per-domain endpoint files shared
by the Figure 6 panel family. Values are z-scored to the WT distribution
separately within each condition. The WT mean is zero and its sample
standard deviation is one.

We recalculated the control cognitive endpoints from the updated touchscreen
analyses and repeated the GT versus WT comparison. We updated Hedges' g,
the 95% confidence intervals and the permutation p-values. We applied
the Benjamini-Hochberg correction across all 16 endpoints for this
contrast in the control condition.

The two-sided tests use 20,000 permutations per endpoint to compare the
group means.

DISPLAY. The GT-versus-WT series is drawn in S.clr.gtwt, a near-black
distinct from the WT group color, so it is not read as a WT series; the q
strip for this contrast uses its own dark gray. The confidence intervals are
marginal (g +/- 1.96 se) and are not adjusted for multiplicity, whereas the
asterisks in the q strip are FDR-adjusted. Color depth in the q strip
encodes -log10(q).

The `seed` argument seeds NumPy's global generator; this panel makes no
unseeded random draws, so it does not affect the output.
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
# The four per-domain endpoint files shared with the Figure 6 panels.
DATA = os.path.join(HERE, "..", "..", "data", "fig6", "fig6_a1_radar_control")

WHICH = "gtwt"
PANEL_NAME = "edfig9_b_control_gtwt"


def main(data_dir=DATA, out_dir=HERE, nperm=20000, use_cache=True, seed=1):
    STY = gt_init()
    STY.fs_tick = 7
    STY.fs_ticksm = 6
    STY.fs_lab = 7
    STY.fs_title = 8
    STY.fs_star = 8
    CMEAN = STY.cmean
    CGTWT = STY.clr.gtwt

    if seed is not None:
        np.random.seed(seed)

    S = local_build(data_dir, DOMS, "c")

    AX_W, AX_H = 1.30, 2.30
    MARGIN_L, MARGIN_R, MARGIN_B, MARGIN_T = 0.62, 0.42, 0.42, 0.32
    STRIP_W, STRIP_GAP = 0.16, 0.04
    FIG_W = MARGIN_L + AX_W + STRIP_GAP + STRIP_W + MARGIN_R
    FIG_H = MARGIN_B + AX_H + MARGIN_T

    fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor="w")
    ax = fig.add_axes([MARGIN_L / FIG_W, MARGIN_B / FIG_H, AX_W / FIG_W, AX_H / FIG_H])
    local_forest(ax, S, WHICH, "GT - WT", True, CMEAN, CGTWT, STY)
    gt_panelLetter(ax, "b", STY)

    axs = fig.add_axes([(MARGIN_L + AX_W + STRIP_GAP) / FIG_W, MARGIN_B / FIG_H,
                         STRIP_W / FIG_W, AX_H / FIG_H])

    cache = load_permcache(PANEL_NAME) if use_cache else None
    p = compute_perm_p(S, WHICH, nperm, cache=cache)
    if use_cache:
        save_permcache(PANEL_NAME, cache)
    q = gt_bh(p)
    local_sigstrip(axs, S, WHICH, q, CMEAN, CGTWT, STY)

    print("Extended Data Figure 9b: Control, GT - WT residual")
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
    gt_saveFig(fig, "edfig9_b_control_gtwt", out_dir)
    return fig


if __name__ == "__main__":
    main()
