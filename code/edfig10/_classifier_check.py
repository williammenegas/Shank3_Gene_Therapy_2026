"""ED Fig. 10d. Check classifier performance in the console.

We recalculated AUROCs using the updated cognitive endpoints and the
other twelve endpoints in marm_{beh,soc,cog,fmri}_all.mat. The models
use ridge logistic regression with penalty 5, availability-weighted link
scores and at least two observed domains per animal.

To prevent data leakage from dyad-level measurements, we assigned both
members of each WT social-test pair to the same cross-validation fold
whenever both animals were included. Within each
fold, we estimated each feature's mean and standard deviation using only
the training animals. We used those values to standardize the held-out
animals.

The script reports five quantities, each as the median and interquartile
range of the AUROC over its runs. Every run seeds its own fold assignment,
so the output is reproducible:

  1. WT against SH, all animals: the contrast used for the Figure 6 link
     score (200 repetitions of five-fold cross-validation).
  2. WT against GT (200 repetitions).
  3. WT against SH with SH downsampled to the size of the treated group (200
     repetitions, each with a fresh subsample): a control showing that the
     classifier can detect the observed WT-SH difference when the SH group
     is reduced to the size of the GT group.
  4. WT against GT with the labels permuted: a shuffled-label reference
     distribution from 2,000 independent label permutations, each evaluated
     using a single five-fold cross-validation run, printed with its 95th
     percentile and an empirical p-value for row 2 against it.
  5. WT split at random against itself (200 random splits): a second chance
     reference, built from data containing no group difference.

Shuffled-label reference. The observed classifier performance is summarized
as the median and interquartile range of the AUROC across 200 repetitions
of five-fold cross-validation, whereas the shuffled-label reference
distribution comes from 2,000 independent label permutations, each evaluated
using a single five-fold cross-validation run. WT partners are kept together
in one fold during cross-validation, while the group labels are shuffled at
the level of individual animals. Because the observed and shuffled
statistics involve different numbers of cross-validation repetitions, the
shuffled-label comparison, including the empirical p-value of row 4, should
not be interpreted as a formal permutation test of the median AUROC. In
Extended Data Fig. 10d (edfig10_d_wt_vs_gt_control.py) the shaded regions
are the 5th to 95th percentiles of the shuffled-label distributions, one per
contrast, provided as descriptive references. The endpoint-level permutation
tests and FDR corrections of the forest plots are separate from this.

The script takes the condition from the first command line argument, 't' for
test (the default) or 'c' for control.

Run:  python _classifier_check.py [t|c]
"""

import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from _f6common import (load_struct, local_zfit, local_nan0, local_ridge,
                       local_kfold, local_etaavail, local_auroc,
                       local_pair_units)

DATA = os.path.join(HERE, "..", "..", "data", "fig6", "fig6_a1_radar_control")
DOMS = ("beh", "soc", "cog", "fmri")
COND = "t"          # 't' = test, 'c' = control
CONDLAB = {"t": "test", "c": "control"}
LAM = 5.0           # ridge penalty
NFOLD = 5
NREP = 200          # cross-validation repeats, each with seeded folds
NPERM = 2000        # label permutations, one five-fold run each
MIN_DOMAINS = 2     # minimum observed domains per animal


# ---------------------------------------------------------------------------
def load_matrix(cond=COND, min_domains=MIN_DOMAINS):
    """Return X, the animals-by-endpoints matrix with NaN for unobserved
    endpoints; grp, a group vector coding WT, SH and GT as 1, 2 and 3; and
    unit, the cross-validation unit of each animal (local_pair_units): the
    two members of a WT pair carry the same label.

    Assembly matches local_combined_eta, including the removal of all-NaN
    rows and the min_domains coverage filter, but stops before the model is
    fit so that the caller can choose the training contrast.
    """
    gs = ("wt", "sh", "gt")
    Xg, ug, dom_w = {}, {}, []
    for g in gs:
        cols, widths = [], []
        for dom in DOMS:
            M = load_struct(os.path.join(DATA, f"marm_{dom}_all.mat"))
            block = np.atleast_2d(np.asarray(M[f"{dom}_{g}_{cond}"], dtype=float))
            cols.append(block)
            widths.append(block.shape[1])
        Xg[g] = np.hstack(cols)
        if not dom_w:
            dom_w = widths
    for g in gs:
        keep_g = ~np.all(np.isnan(Xg[g]), axis=1)
        Xg[g] = Xg[g][keep_g]
        ug[g] = np.flatnonzero(keep_g) + 1

    X = np.vstack([Xg[g] for g in gs])
    unit = local_pair_units([u for g in gs for u in ug[g]])
    grp = np.concatenate([np.full(Xg[g].shape[0], i + 1) for i, g in enumerate(gs)])
    domcol = np.concatenate([np.full(w, di) for di, w in enumerate(dom_w)])

    O = ~np.isnan(X)
    ndom = np.array([np.unique(domcol[O[i]]).size for i in range(X.shape[0])])
    keep = ndom >= min_domains
    return X[keep], grp[keep], unit[keep]


def cv_auroc(X, y, unit=None, nfold=NFOLD, lam=LAM):
    """Cross-validated AUROC for one ridge-logistic fit.

    y: binary labels, 1 for the positive class. unit: the cross-validation
    unit of each animal (from load_matrix); animals with the same unit are
    kept in one fold. Every animal is scored by a model fit without its fold,
    on endpoints standardized with that fold's training animals only.
    Returns NaN if any fold leaves the training set with a single class or
    empty."""
    O = ~np.isnan(X)
    fold = local_kfold(y, nfold, unit)
    oof = np.full(y.shape, np.nan)
    for ff in range(1, nfold + 1):
        trm, te = fold != ff, fold == ff
        if len(np.unique(y[trm])) < 2 or not te.any():
            return np.nan
        m, s = local_zfit(X[trm])
        Z = (X - m) / s
        w, b = local_ridge(local_nan0(Z[trm]), y[trm], lam)
        oof[te] = local_etaavail(w, b, Z[te], O[te])
    ok = ~np.isnan(oof)
    return local_auroc(y[ok], oof[ok])


def repeat_auroc(X, y, unit=None, nrep=NREP, seed0=0):
    """Cross-validated AUROC over nrep repeats, each with its own fold
    assignment seeded from seed0. Returns the array of finite values."""
    vals = []
    for r in range(nrep):
        np.random.seed(seed0 + r)
        a = cv_auroc(X, y, unit)
        if not np.isnan(a):
            vals.append(a)
    v = np.asarray(vals)
    return v


def summarize(name, v, extra=""):
    """Print one row of the summary table: median AUROC with its
    interquartile range."""
    if v.size == 0:
        print(f"  {name:<44} n/a")
        return
    print(f"  {name:<44} AUROC {np.median(v):.3f}   "
          f"[IQR {np.percentile(v, 25):.3f}-{np.percentile(v, 75):.3f}]{extra}")


# ---------------------------------------------------------------------------
def main(cond=None):
    cond = cond or (sys.argv[1][:1].lower()
                    if len(sys.argv) > 1 else COND)
    X, grp, unit = load_matrix(cond=cond)
    iWT, iSH, iGT = grp == 1, grp == 2, grp == 3
    nWT, nSH, nGT = int(iWT.sum()), int(iSH.sum()), int(iGT.sum())
    print("=" * 74)
    print(f"WT-vs-GT separability check   ({CONDLAB[cond]} condition, "
          ">=2 domains, lambda=5)")
    print("=" * 74)
    print(f"  n: WT {nWT}   SH {nSH}   GT {nGT}    endpoints: {X.shape[1]}")
    print(f"  Median [IQR] AUROC over {NREP} CV repeats per row ({NPERM} "
          "permutations\n  of one CV run each for row 4); every run has "
          "seeded folds.\n")

    # 1. the contrast used for the Figure 6 link score
    m = iWT | iSH
    v_shwt = repeat_auroc(X[m], iWT[m].astype(float), unit[m])
    summarize("1. WT vs SH  (Figure 6 link-score contrast)", v_shwt)

    # 2. WT against GT
    m = iWT | iGT
    Xg, yg, ug = X[m], iWT[m].astype(float), unit[m]
    v_gtwt = repeat_auroc(Xg, yg, ug)
    summarize("2. WT vs GT", v_gtwt)

    # 3. power reference: SH downsampled to the size of the treated group
    idxWT, idxSH = np.flatnonzero(iWT), np.flatnonzero(iSH)
    vals = []
    for r in range(NREP):
        rng = np.random.RandomState(1000 + r)
        sub = rng.choice(idxSH, size=nGT, replace=False)
        sel = np.concatenate([idxWT, sub])
        y = np.concatenate([np.ones(idxWT.size), np.zeros(nGT)])
        np.random.seed(1000 + r)
        a = cv_auroc(X[sel], y, unit[sel])
        if not np.isnan(a):
            vals.append(a)
    v_down = np.asarray(vals)
    summarize(f"3. WT vs SH, SH downsampled to n={nGT}", v_down)

    # 4. chance distribution: WT against GT with the labels permuted
    null = []
    for r in range(NPERM):
        rng = np.random.RandomState(50000 + r)
        yp = yg[rng.permutation(yg.size)]
        np.random.seed(50000 + r)
        a = cv_auroc(Xg, yp, ug)
        if not np.isnan(a):
            null.append(a)
    null = np.asarray(null)
    obs = np.median(v_gtwt)
    p = (np.sum(null >= obs) + 1) / (null.size + 1)
    summarize("4. WT vs GT, labels permuted (null)", null,
              extra=f"   95th pct {np.percentile(null, 95):.3f}")
    print(f"  {'   -> empirical p for row 2 vs this null':<44} p = {p:.4f}")

    # 5. second chance distribution: WT split at random against itself
    vals = []
    for r in range(NREP):
        rng = np.random.RandomState(9000 + r)
        perm = rng.permutation(idxWT)
        half = idxWT.size // 2
        sel = np.concatenate([perm[:half], perm[half:2 * half]])
        y = np.concatenate([np.ones(half), np.zeros(half)])
        np.random.seed(9000 + r)
        a = cv_auroc(X[sel], y, unit[sel])
        if not np.isnan(a):
            vals.append(a)
    summarize("5. WT vs WT, random split (floor)", np.asarray(vals))

    # descriptive summary of the observed AUROCs
    print("\n" + "-" * 74)
    floor = np.percentile(null, 95)
    print(f"  WT vs SH median AUROC ......... {np.median(v_shwt):.3f}")
    print(f"  WT vs SH at the same n ........ {np.median(v_down):.3f}")
    print(f"  WT vs GT median AUROC ......... {np.median(v_gtwt):.3f}")
    print(f"  shuffled-label 95th percentile  {floor:.3f}")
    print("-" * 74)
    print("\nMedians are over repeated cross-validation; the shuffled-label")
    print("values come from single cross-validation runs, so they are a")
    print("descriptive reference, not a formal permutation test of the")
    print("median AUROC.")


if __name__ == "__main__":
    main()
