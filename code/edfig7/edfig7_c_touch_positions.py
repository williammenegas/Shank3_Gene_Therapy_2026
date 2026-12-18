"""ED Fig. 7c. Touch positions pooled within each treatment group.

We corrected a session-loading bug that could omit a partially completed
block. We also eliminated a concatenation bug that could cause the first
recorded touch or row of touches in a session to be appended twice
consecutively during the first loop iteration containing touch data.

The recording software stored touches in blocks, but the tasks had no
block structure. We counted each valid touch once, including touches in
the final partial block and in sessions with a trial counter of one.

We updated the maps using the corrected coordinates. For each animal, we
pooled tasks 1–3. We sampled 10,000 paired x and y positions
with replacement at plot time. We used all valid positions, including
those from short sessions. Each draw is weighted by n / 10,000, where n is
the animal’s number of valid positions. This preserves each animal’s
contribution to the group count.

The files touches_type1_data.mat through touches_type3_data.mat store
<group>_x, <group>_y and <group>_session for wt, sh and gt. Row uid - 1
contains one animal's touches in session order. Masked positions and
padding are NaN. The random seed is [20261129, 1, group, uid], where
group is 0 for WT, 1 for SH and 2 for GT.

We plotted X = |0.5 - x| and Y = 1 - y on a 50 × 50 grid of 0.02-wide
bins. The vertical axis is multiplied by 10 for display. Gaussian
smoothing uses a standard deviation of 2.5 bins and zero padding at
the edges. We normalized each density to its own maximum, omitted the outer
ring and drew seven contour levels. The side histogram shows weighted
counts along the vertical axis. The maps are descriptive.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from scipy.signal import convolve2d

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gtstyle import *  # noqa: E402,F403

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "..", "data", "edfig7", "edfig7_c_touch_positions")

BIN_WIDTH = 0.02
# Touch position is stored normalized to [0, 1]. The published panels plot
# it on a 0 to 10 screen scale, ticked 0, 2, 4, 6, 8, so the y axis alone is
# multiplied by this factor at draw time. The density, its bins and every
# statistic stay in normalized units.
Y_SCALE = 10.0
SMOOTH_SIGMA = 0.05
OVERLAY_POINTS = False
N_LEVELS = 7
CMAP_RES = 256
CMAP_GAMMA = 1.0
LOG_ALPHA = 0.0
MID_LIGHTEN = 0.30
MID_SH = np.array([230, 35, 45]) / 255.0
MID_GT = np.array([60, 50, 222]) / 255.0


TYPES = (1, 2, 3)
SEED, N_DRAWS, PANEL = 20261129, 10000, 1   # resampling: seed [SEED, PANEL, group, uid]
GROUPS = ("wt", "sh", "gt")


def _load_group_xy(files, g):
    """Every animal of group `g`: its touches over TYPES pooled in type order (x and y kept
    paired, masked touches dropped), n of them, and N_DRAWS drawn with replacement; all
    animals pooled, each draw weighted n / N_DRAWS. Returns X = |0.5 - x|, Y = 1 - y, W."""
    X, Y, W = [], [], []
    for row in range(np.asarray(getattr(files[0], f"{g}_x")).shape[0]):
        x = np.concatenate([np.asarray(getattr(S, f"{g}_x"), dtype=float)[row] for S in files])
        y = np.concatenate([np.asarray(getattr(S, f"{g}_y"), dtype=float)[row] for S in files])
        keep = ~np.isnan(x) & ~np.isnan(y)
        if not keep.any():
            continue
        x, y = x[keep], y[keep]
        j = np.random.default_rng([SEED, PANEL, GROUPS.index(g), row + 1]).integers(0, x.size, N_DRAWS)
        X.append(np.abs(0.5 - x[j])); Y.append(1 - y[j]); W.append(np.full(N_DRAWS, x.size / N_DRAWS))
    return np.concatenate(X), np.concatenate(Y), np.concatenate(W)


def _fspecial_gaussian(sz, sigma):
    """Normalized 2-D Gaussian kernel of side `sz` and width `sigma`, summing
    to 1."""
    ax = np.arange(sz) - (sz - 1) / 2.0
    xx, yy = np.meshgrid(ax, ax)
    h = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
    h[h < np.finfo(float).eps * h.max()] = 0
    s = h.sum()
    if s != 0:
        h = h / s
    return h


def _binned_smooth_2d(X, Y, edges, sigma_px, weights=None):
    """2-D histogram over `edges` (of `weights` per point, when given) plus
    Gaussian smoothing of width `sigma_px` bins, with zero padding at the
    edges. Returns (raw, smoothed)."""
    Nraw, _, _ = np.histogram2d(X, Y, bins=[edges, edges], weights=weights)
    sz = 2 * int(np.ceil(2 * sigma_px)) + 1
    g = _fspecial_gaussian(sz, sigma_px)
    Nsm = convolve2d(Nraw, g, mode="same", boundary="fill", fillvalue=0)
    return Nraw, Nsm


def _log_tone_map(X, alpha):
    X = np.clip(X, 0, 1)
    if alpha <= 0:
        return X
    return np.log1p(alpha * X) / np.log1p(alpha)


def _white_mid_black(mid_color, n, gamma_val, lighten, gray_ref):
    """Colormap running white to `mid_color` to black by per-channel linear RGB
    interpolation. `lighten` blends the mid color toward white, `gamma_val`
    warps the position of the mid color, and `n` is the number of levels."""
    if isinstance(mid_color, str):
        if mid_color.lower() in ("gray", "grey"):
            target = np.asarray(gray_ref, dtype=float)
        else:
            raise ValueError("Unsupported color name. Use 'gray' or supply an RGB triplet.")
    else:
        target = np.asarray(mid_color, dtype=float).reshape(3)
        target = (1 - lighten) * target + lighten * np.ones(3)
        target = np.clip(target, 0, 1)

    t = np.array([0.0, 0.5, 1.0])
    Rk = np.array([1.0, target[0], 0.0])
    Gk = np.array([1.0, target[1], 0.0])
    Bk = np.array([1.0, target[2], 0.0])

    x = np.linspace(0, 1, n)
    xg = x ** gamma_val

    R = np.interp(xg, t, Rk)
    G = np.interp(xg, t, Gk)
    B = np.interp(xg, t, Bk)

    return np.clip(np.column_stack([R, G, B]), 0, 1)


def _draw_panel(ax_main, ax_hist, Nraw, Nsm, title_str, centers, rel_levels,
                 cmap_rgb, log_alpha, STY):
    maxVal = np.max(Nsm)
    Nsm_norm = Nsm / max(maxVal, np.finfo(float).eps)
    Nsm_tone = _log_tone_map(Nsm_norm, log_alpha)

    Zdisp = np.flipud(np.rot90(Nsm_tone.T, 1))
    CrawDisp = np.flipud(np.rot90(Nraw.T, 1))

    if centers.size >= 3:
        keep = slice(1, -1)
        centers_plot = centers[keep]
        Zdisp_plot = Zdisp[keep, keep]
        CrawDisp_plot = CrawDisp[keep, keep]
    else:
        centers_plot = centers
        Zdisp_plot = Zdisp
        CrawDisp_plot = CrawDisp

    cmap = mcolors.ListedColormap(cmap_rgb)
    lo, hi = centers_plot[0], centers_plot[-1]
    ax_main.imshow(Zdisp_plot, origin="lower",
                   extent=[lo, hi, lo * Y_SCALE, hi * Y_SCALE],
                   cmap=cmap, vmin=0, vmax=1, aspect="auto", interpolation="nearest")

    for lvl in rel_levels:
        grayVal = 1 - lvl
        lineCol = (grayVal, grayVal, grayVal)
        ax_main.contour(centers_plot, centers_plot * Y_SCALE, Zdisp_plot, levels=[lvl],
                        colors=[lineCol], linewidths=0.9)

    ax_main.set_xlim(0, 1)
    ax_main.set_ylim(0, Y_SCALE)
    # The published panel leaves this axis unlabeled: "Touch position" on
    # y and the "Center" bracket carry the reading, and "Density" belongs
    # to the color bar.
    ax_main.set_ylabel("Touch position", fontname=STY.font.name, fontsize=STY.font.lab)
    ax_main.set_title(title_str, fontname=STY.font.name, fontweight="bold",
                      fontsize=STY.font.title)
    gt_axes(ax_main, STY)
    ax_main.spines["top"].set_visible(True)      # the heatmap keeps its full frame
    ax_main.spines["right"].set_visible(True)
    for side in ("top", "right"):
        ax_main.spines[side].set_linewidth(STY.lw.axis)
        ax_main.spines[side].set_color(tuple(STY.clr.axis))

    # ---- side histogram: one bar per displayed Y bin, edge bins excluded --
    rowCounts = CrawDisp_plot.sum(axis=1)
    yCentersH = centers_plot
    collect = rowCounts

    histColor = tuple(cmap_rgb[round(cmap_rgb.shape[0] / 2) - 1])
    ax_hist.barh(yCentersH[:collect.size] * Y_SCALE, collect,
                 height=BIN_WIDTH * Y_SCALE, color=histColor, edgecolor="none")
    gt_axes(ax_hist, STY, matlab_ticks=False)
    ax_hist.tick_params(axis="x", labelsize=STY.font.tick)
    ax_hist.spines["top"].set_visible(True)
    ax_hist.spines["right"].set_visible(True)
    for side in ("top", "right"):
        ax_hist.spines[side].set_linewidth(STY.lw.axis)
        ax_hist.spines[side].set_color(tuple(STY.clr.axis))
    ax_hist.set_ylim(0, Y_SCALE)
    ax_hist.set_yticks([])
    mx = collect.max() if collect.size else 0
    if mx <= 0:
        mx = 1
    ax_hist.set_xlim(0, mx * 1.05)


def main(data_dir=DATA, out_dir=HERE):
    STY = gt_init()

    files = [load_struct(os.path.join(data_dir, f"touches_type{t}_data.mat")) for t in TYPES]
    Xw, Yw, Ww = _load_group_xy(files, "wt")
    Xs, Ys, Ws = _load_group_xy(files, "sh")
    Xg, Yg, Wg = _load_group_xy(files, "gt")
    print(f"wt n_touches={Ww.sum():.0f}  sh n_touches={Ws.sum():.0f}  gt n_touches={Wg.sum():.0f}")

    edges = np.arange(0, 1 + 1e-9, BIN_WIDTH)
    centers = edges[:-1] + BIN_WIDTH / 2.0
    sigma_px = max(0.5, SMOOTH_SIGMA / BIN_WIDTH)

    # Y occupies the first histogram axis and X the second
    Nw_raw, Nw_sm = _binned_smooth_2d(Yw, Xw, edges, sigma_px, Ww)
    Ns_raw, Ns_sm = _binned_smooth_2d(Ys, Xs, edges, sigma_px, Ws)
    Ng_raw, Ng_sm = _binned_smooth_2d(Yg, Xg, edges, sigma_px, Wg)

    rel_levels = np.linspace(0, 1, N_LEVELS)

    cmap_wt = _white_mid_black("gray", CMAP_RES, CMAP_GAMMA, 0.0, STY.clr.gray_ref)
    cmap_sh = _white_mid_black(MID_SH, CMAP_RES, CMAP_GAMMA, MID_LIGHTEN, STY.clr.gray_ref)
    cmap_gt = _white_mid_black(MID_GT, CMAP_RES, CMAP_GAMMA, MID_LIGHTEN, STY.clr.gray_ref)

    # ---- figure: three tiles plus a shared colorbar -----------------------
    fig = plt.figure(figsize=(9.6, 3.4), facecolor="w")
    left, right_cbar = 0.060, 0.10
    bottom, top = 0.16, 0.84
    inter_gap = 0.068
    n_tiles = 3
    avail_w = 1 - left - right_cbar
    tile_w = (avail_w - (n_tiles - 1) * inter_gap) / n_tiles
    tile_h = top - bottom

    panels = [
        (Nw_raw, Nw_sm, "WT", cmap_wt),
        (Ns_raw, Ns_sm, "Shank3", cmap_sh),
        (Ng_raw, Ng_sm, "GT", cmap_gt),
    ]

    ax_main_last, cmap_last = None, None
    for i, (Nraw, Nsm, title_str, cmap_rgb) in enumerate(panels):
        tile_left = left + i * (tile_w + inter_gap)
        gap = 0.085 * tile_w
        histW = 0.24 * tile_w
        mainW = tile_w - histW - gap
        ax_main = fig.add_axes([tile_left, bottom, mainW, tile_h])
        ax_hist = fig.add_axes([tile_left + mainW + gap, bottom, histW, tile_h])
        _draw_panel(ax_main, ax_hist, Nraw, Nsm, title_str, centers, rel_levels,
                    cmap_rgb, LOG_ALPHA, STY)
        ax_main_last, cmap_last = ax_main, cmap_rgb

    # ---- shared colorbar on the right, showing the last panel's colormap
    # (gene therapy); each panel has its own colormap.
    cax = fig.add_axes([1 - right_cbar + 0.02, bottom, 0.018, tile_h])
    sm = plt.cm.ScalarMappable(cmap=mcolors.ListedColormap(cmap_last),
                                norm=mcolors.Normalize(vmin=0, vmax=1))
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label("Density", fontname=STY.font.name, fontsize=STY.font.tick)
    cb.ax.tick_params(labelsize=STY.font.tick)
    for lbl in cb.ax.get_yticklabels():
        lbl.set_fontname(STY.font.name)

    gt_figStyle(fig, STY)
    gt_saveFig(fig, "edfig7_c_touch_positions", out_dir)

    return fig


if __name__ == "__main__":
    main()
