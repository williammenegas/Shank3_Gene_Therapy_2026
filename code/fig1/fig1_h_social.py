"""
Figure 1, panel h. Time spent in the social state.

The scored session is the first 5 minutes (300 seconds) of each video,
regardless of recording length. The plotted percentage is the share of
that interval spent in the social state.

Groups: WT, SH (Shank3 mutant + AAV-GFP), GT (Shank3 mutant + AAV-miniSHANK3),
all from the high-dose batch. n = 15 / 19 / 12. Bars are group means with
s.e.m. whiskers over a beeswarm of individual animals.

Animal ID encodes batch: 3-digit IDs are the high-dose batch, 4-digit IDs the
low-dose batch. GT animals at this dose exist only in the high-dose batch, so
controls are drawn from the same batch. Batch and dose are therefore the same
variable, and the panel makes no dose comparison.

Statistics: Levene's test for equal variance, then one-way ANOVA with
Tukey-Kramer post-hoc, or Welch's ANOVA with Games-Howell where equal
variance is rejected (POST_HOC_CORRECTION = 'levene'), with Cohen's d for
each pair. The script draws pairwise brackets only when the omnibus test
passes ANOVA_ALPHA; otherwise it annotates the panel 'ANOVA n/s'.

Data: main_e_socialstate.mat
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gtstyle import *  # noqa: E402,F403

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "..", "data", "fig1", "fig1_h_social")

POST_HOC_CORRECTION = "levene"   # 'levene' | 'tukey' | 'bh' | 'none' | 'bonferroni' | 'holm'
ANOVA_ALPHA = 0.05               # omnibus test must pass this for brackets to be drawn

# Display cap. The y axis is capped at 1.0. The measure is a proportion and
# cannot exceed that, so no data are hidden. One WT animal sits at exactly
# 1.0; gt_bar3(ymax=) disables clipping so that point renders whole rather
# than cut by the top spine. Statistics use the full data.
YMAX = 100.0


def main(data_dir=DATA, out_dir=HERE):
    STY = gt_init()
    S = load_struct(os.path.join(data_dir, "main_e_socialstate.mat"))

    # The stored label distinguishes the dose ("GT-HD"); the published panel reads
    # "GT", so the script sets the display name here and leaves the data as is.
    gnames = ["WT", "SH", "GT"]

    # Data, in WT / SH / GT order, with missing values removed.
    # Convert the social state fraction for the first 300 seconds to percent.
    G = [100.0 * np.asarray(v, dtype=float).ravel() for v in (S.wt, S.sh, S.gt)]
    G = [v[~np.isnan(v)] for v in G]

    # Figure geometry is pinned across the three-group bar panels: an axes
    # width of 1.0208 in over xlim [-0.6, 2.6] gives 0.319 in per x-unit,
    # which fixes the physical bar width.
    fig, ax = gt_barpanel_figure(STY)
    n_off = gt_bar3(ax, G, STY, ymax=YMAX)

    # Statistics: variance-gated omnibus test, pairwise contrasts and
    # Cohen's d (gtstyle.stats.gt_compare3).
    R = gt_compare3(G, POST_HOC_CORRECTION)
    p_anova, Fstat, df1, df2 = R["p_anova"], R["F"], R["df1"], R["df2"]
    p_adj, d = R["q"], R["d"]

    print(f"{S.ptitle} (batch {int(np.ravel(S.batch_id)[0])})")
    print(f"  ANOVA F({df1},{df2}) = {Fstat:.3f}, p = {p_anova:.4g}")
    print(f"  WT vs SH  p = {p_adj[0]:.4g}  d = {d[0]:+.2f}")
    print(f"  SH vs {str(S.gt_label):<5} p = {p_adj[1]:.4g}  d = {d[1]:+.2f}")
    print(f"  WT vs {str(S.gt_label):<5} p = {p_adj[2]:.4g}  d = {d[2]:+.2f}")

    # Y limits, then significance brackets. YMAX overrides the limits stored
    # in the .mat file; the statistics above use the full data.
    ax.set_ylim(0.0, YMAX)
    yl = ax.get_ylim()
    rng = yl[1] - yl[0]
    h = 0.012 * rng

    # Bracket placement: the stack must clear the tallest point still on
    # screen, and must also stay inside the frame. Here one WT animal sits at
    # the axis ceiling, so those cannot both hold. Staying in the frame takes
    # precedence: the topmost bracket is clamped to base_ceiling, leaving room
    # for its label.
    vis_max = max([v[v <= YMAX].max() for v in G if (v <= YMAX).any()] or [0.0])
    base_ceiling = yl[1] - 0.055 * rng
    base = min(max(yl[0] + 0.860 * rng, vis_max + 0.035 * rng), base_ceiling)

    if p_anova < ANOVA_ALPHA:
        gt_drawSig(ax, 0, 1, base, h, gt_pstar(p_adj[0]), STY)
        gt_drawSig(ax, 1, 2, base, h, gt_pstar(p_adj[1]), STY)
        gt_drawSig(ax, 0, 2, base + 0.075 * rng, h, gt_pstar(p_adj[2]), STY)
    else:
        # Pairwise stars under a null omnibus test would be uncontrolled
        # comparisons, so none are drawn.
        ax.text(1, base + 0.05 * rng, "ANOVA n/s", ha="center",
                fontsize=STY.font.ns, color=STY.clr.ns_txt,
                fontname=STY.font.name)

    # Labels
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(gnames)
    gt_axes(ax, STY)
    gt_color_xticklabels(ax, STY)
    ax.set_ylabel("Fraction of session (%)")
    # Stored as "Social state"; the published panel reads "Social".
    ax.set_title("Social", fontname=STY.font.name,
                 fontsize=STY.font.title, pad=STY.geom.title_pad)
    gt_panelLetter(ax, "h", STY)

    ylf = ax.get_ylim()
    for g in range(3):
        # The n= row sits 0.205 of the y range below the axis so that it
        # clears the group tick labels, which sit about 11 pt below it.
        ax.text(g, ylf[0] - 0.205 * (ylf[1] - ylf[0]), f"n={G[g].size}",
                ha="center", fontsize=STY.font.n, color=STY.clr.n_txt,
                fontname=STY.font.name)

    # Name the count and group of any animals hidden by the display cap.
    gt_offscale_note(ax, n_off, gnames, YMAX, STY)

    gt_figStyle(fig, STY)
    gt_saveFig(fig, "fig1_h_social", out_dir)
    return fig


if __name__ == "__main__":
    main()
