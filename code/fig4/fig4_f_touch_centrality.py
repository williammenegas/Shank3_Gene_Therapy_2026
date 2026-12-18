"""Fig. 4f. Fraction of touches in the center on tasks 1, 4 and 5.

We set each task’s center boundary using the position and size of the
central stimulus. A touch is central when 1 - |y| exceeds 0.15 on
task 1 or 0.25 on tasks 4 and 5. The vertical coordinate is x_user on
task 1 and y_user on tasks 4 and 5. Values
below the boundary indicate edge touches. Masked positions and exact
boundary ties are left unclassified.

For each session with at least 10 classified touches, we calculated the
fraction of those touches that fell in the center. We then averaged the
session fractions for each animal, giving every eligible session equal
weight across the tasks shown.

The center_type<t>_data.mat files store one row per animal. For each
group (wt, sh or gt), <group>_center codes center as 1, edge as 0 and
unclassified touches as NaN. <group>_session numbers sessions from 1
within each animal and task. Unused positions are NaN.

The labeled y-axis ticks run from 0.4 to 1.0, with space above for test
annotations.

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
DATA = os.path.join(HERE, "..", "..", "data", "fig4", "fig4_f_touch_centrality")

TYPE_FILES = ["center_type1_data.mat", "center_type4_data.mat", "center_type5_data.mat"]


MIN_TOUCHES = 10   # a session counts only with at least this many classified touches


def fraction_in_center(f):
    """One session: the share of its classified touches that are central."""
    f = np.asarray(f, dtype=float)
    f = f[~np.isnan(f)]
    return float(np.mean(f == 1)) if f.size else np.nan


def session_values(center, session, stat):
    """Per animal (1000-slot axis), the value of `stat` for each of its sessions with at
    least MIN_TOUCHES classified touches."""
    center = np.asarray(center, dtype=float)
    session = np.asarray(session, dtype=float)
    out = [[] for _ in range(center.shape[0])]
    for a in range(center.shape[0]):
        s = session[a]
        for k in np.unique(s[~np.isnan(s)]):
            f = center[a, s == k]
            if np.sum(~np.isnan(f)) >= MIN_TOUCHES:
                v = stat(f)
                if np.isfinite(v):
                    out[a].append(v)
    return out


def per_animal(files, group, stat):
    """An animal's value: the mean over all of its sessions in `files`, every session counting
    the same; NaN for an animal with no session over the floor."""
    vals = [[] for _ in range(1000)]
    for S in files:
        rows = session_values(getattr(S, f"{group}_center"), getattr(S, f"{group}_session"), stat)
        for a, v in enumerate(rows):
            vals[a].extend(v)
    return np.array([np.mean(v) if v else np.nan for v in vals])


def main(data_dir=DATA, out_dir=HERE):
    STY = gt_init()
    rng = np.random.default_rng()

    files = [load_struct(os.path.join(data_dir, fn)) for fn in TYPE_FILES]
    r1, r2, r3 = (per_animal(files, g, fraction_in_center) for g in ("wt", "sh", "gt"))

    fig, ax = gt_boxscatter_figure(STY)
    gt_colorboxplot(ax, [r1, r2, r3], STY, rng=rng)
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(["WT", "SH", "GT"])
    ax.set_xlim(0.5, 3.5)
    ax.set_ylim(0.4, 1.1)       # axis 0.4-1.0; the room above it holds the test marks
    ax.set_yticks([0.4, 0.6, 0.8, 1.0])
    gt_boxsig(ax, STY)          # house 3-group test, drawn after ylim
    ax.set_ylabel("Fraction in center", fontname=STY.font.name, fontsize=STY.font.lab)
    gt_axes(ax, STY, matlab_ticks=False)   # keep the 0.4-1.0 ticks set above
    ax.spines["left"].set_bounds(0.4, 1.0)
    gt_color_xticklabels(ax, STY)
    gt_figStyle(fig, STY)
    gt_saveFig(fig, "fig4_f_touch_centrality", out_dir)

    print(f"n = {np.sum(~np.isnan(r1))}/{np.sum(~np.isnan(r2))}/{np.sum(~np.isnan(r3))}, "
          f"means = {np.nanmean(r1):.4f}/{np.nanmean(r2):.4f}/{np.nanmean(r3):.4f}")

    return fig


if __name__ == "__main__":
    main()
