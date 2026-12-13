"""
fig4_i_glmhmm.py

Figure 4, panel i: GLM-HMM decomposition of center/edge touch dynamics
(WT, SH, GT).

Data. This panel's data folder holds, one row per animal (1000-slot axis), the
animal's touches on session types 1, 4 and 5 joined end to end, NaN only after
its last touch: center_data.mat (wt_center, sh_center, gt_center: 1 for a touch
in the center, 0 for one at the edge, with d = 1 - y_touches above or below
STATE_THRESH = 0.3) and
state1_prob_data.mat ... state5_prob_data.mat (wt_prob, sh_prob, gt_prob: the
probability of that state at each touch, NaN at the first L = 3 touches, which
only serve as the model's lag inputs). k_sweep_data.mat holds the K-sweep
log-likelihood, AIC and BIC (LL, AIC, BIC, for K = 1 to 5).

The probabilities come from the model below, trained on the center_data.mat
sequences (symbol 1, "edge", for 0 and symbol 2, "center", for 1). Animals with
at least MIN_SEQ_LEN (10) touches are pooled across WT, SH and GT to train a
single shared model.

Model. A K = 5 state GLM-HMM. Each state carries its own logistic regression
for the probability of switching symbol, with an intercept and the previous
L = 3 binary symbols as regressors (D = L + 1 = 4 coefficients per state).
Transitions use a Dirichlet prior with self-transition weight SELF_BIAS = 12.
Fitting is by expectation-maximization: a scaled forward-backward E step, a
ridge-penalized IRLS M step for the GLM weights (LAMBDA_RIDGE = 1e-4) and a
MAP M step under the Dirichlet prior for the transition matrix. EM stops at a
relative log-likelihood improvement below TOL_EM (1e-8) or after MAX_EM
(20000) iterations.

Every animal is then decoded to give its state probabilities at each touch
(the state<k>_prob rows). Per-state usage is the mean of that state's probability
row, and per-state bias comes from the probability-weighted 2 x 2 table of
consecutive touches (each pair adds 0.5 * (p[t-1] + p[t]) to its
(previous, current) cell, rows normalized): the mean probability of a center
touch under that state, 0.5 * (P(center | edge) + P(center | center)).

Figures produced:
  p1     Training log-likelihood, AIC and BIC against the number of states,
         from a separate K = 1..5 sweep with the same EM settings.
  p2-p4  One panel per group. Upward bars are the median per-state bias,
         downward bars the median per-state usage, with per-animal jittered
         points, a black median marker and a black 25th-75th percentile bar.
         States are sorted by ascending pooled median bias (all animals),
         the same order in every group; the x tick labels give the
         underlying state index.

Fitting the model and the K sweep together take about 50 minutes, so the
script plots from those files by default. Set the environment variable
GT_REFIT=1 to refit from center_data.mat and rewrite the probability and
K-sweep files.

No group comparison test is applied; the outputs are log-likelihood, AIC, BIC
and descriptive medians and quartiles. The EM weight initialization is seeded
(12345). Point jitter is unseeded, so horizontal offsets differ slightly
between runs.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat, savemat

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gtstyle import *  # noqa: E402,F403

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "..", "data", "fig4", "fig4_i_glmhmm")

STATE_THRESH = 0.3
MIN_SEQ_LEN = 10
N_STATES = 5
TYPES = [1, 4, 5]
GROUPS = ["wt", "sh", "gt"]

# GT_REFIT=1 refits from center_data.mat and rewrites the state files.
REFIT = os.environ.get("GT_REFIT", "0") not in ("", "0")

L = 3
MAX_EM = int(os.environ.get("GT_MAX_EM", "20000"))   # EM iteration cap. Lower
# it with GT_MAX_EM, alongside GT_REFIT=1, for a quick layout preview, in which
# case the model is not converged and the numbers are not final.
TOL_EM = 1e-8
LAMBDA_RIDGE = 1e-4
SELF_BIAS = 12
K_VALUES = [1, 2, 3, 4, 5]


# Data assembly
def _build_animal_obs(data_dir):
    """Per-animal symbol sequences (1 = edge, 2 = center) from center_data.mat in data_dir."""
    C = loadmat(os.path.join(data_dir, "center_data.mat"))
    animal_obs = {g: [None] * 1000 for g in GROUPS}
    for g in GROUPS:
        M = np.asarray(C[f"{g}_center"], dtype=float)
        for a in range(M.shape[0]):
            obs = M[a][~np.isnan(M[a])]
            if obs.size:
                animal_obs[g][a] = obs + 1
    return animal_obs


# GLM-HMM core
def sigmoid(a):
    return 1.0 / (1.0 + np.exp(-a))


def make_lag_design(y01, lag):
    y01 = np.asarray(y01, dtype=float).ravel()
    T = y01.size
    if T <= lag:
        return np.zeros((0, lag + 1)), np.zeros(0)
    X = np.ones((T - lag, lag + 1))
    for l_ in range(1, lag + 1):
        X[:, l_] = y01[lag - l_: T - l_]
    y_curr = y01[lag:T]
    y_prev = y01[lag - 1: T - 1]
    y_switch = (y_curr != y_prev).astype(float)
    return X, y_switch


def make_pooled_design(seqs, lag):
    X_all, y_all, slices = [], [], []
    row = 0
    for seq in seqs:
        y01 = seq - 1
        X, y = make_lag_design(y01, lag)
        n = X.shape[0]
        if n == 0:
            slices.append((row, row - 1))
            continue
        X_all.append(X)
        y_all.append(y)
        slices.append((row, row + n - 1))
        row += n
    X_all = np.vstack(X_all) if X_all else np.zeros((0, lag + 1))
    y_all = np.concatenate(y_all) if y_all else np.zeros(0)
    return X_all, y_all, slices


def fb_core(like, A, pi0):
    """Scaled forward-backward. like: (K,T), A: (K,K), pi0: (K,)."""
    K, T = like.shape
    alpha = np.zeros((K, T))
    c = np.zeros(T)
    alpha[:, 0] = pi0 * like[:, 0]
    c[0] = alpha[:, 0].sum()
    if c[0] == 0:
        c[0] = np.finfo(float).eps
    alpha[:, 0] /= c[0]
    for t in range(1, T):
        alpha[:, t] = (A.T @ alpha[:, t - 1]) * like[:, t]
        c[t] = alpha[:, t].sum()
        if c[t] == 0:
            c[t] = np.finfo(float).eps
        alpha[:, t] /= c[t]

    beta = np.ones((K, T))
    for t in range(T - 2, -1, -1):
        beta[:, t] = A @ (like[:, t + 1] * beta[:, t + 1])
        beta[:, t] /= c[t + 1]

    Gamma = alpha * beta
    Gamma = Gamma / np.maximum(Gamma.sum(axis=0), np.finfo(float).eps)

    Xi = np.zeros((K, K, max(T - 1, 0)))
    for t in range(T - 1):
        numer = alpha[:, t][:, None] * A * (like[:, t + 1] * beta[:, t + 1])[None, :]
        denom = numer.sum()
        if denom == 0:
            denom = np.finfo(float).eps
        Xi[:, :, t] = numer / denom

    ll = np.sum(np.log(c))
    return Gamma, Xi, ll


def e_step_glm_hmm(X_all, y_all, slices, beta, A, pi0):
    K = beta.shape[1]
    Gamma_cells, Xi_cells = [], []
    ll_sum = 0.0
    for (r0, r1) in slices:
        if r1 < r0:
            Gamma_cells.append(None)
            Xi_cells.append(None)
            continue
        X = X_all[r0:r1 + 1]
        y = y_all[r0:r1 + 1]
        P1 = sigmoid(X @ beta)
        P1 = np.clip(P1, np.finfo(float).eps, 1 - np.finfo(float).eps)
        like = (P1 * y[:, None] + (1 - P1) * (1 - y[:, None])).T   # (K, n)
        Gamma, Xi, ll = fb_core(like, A, pi0)
        Gamma_cells.append(Gamma)
        Xi_cells.append(Xi)
        ll_sum += ll
    return Gamma_cells, Xi_cells, ll_sum


def m_step_transitions(Gamma_cells, Xi_cells, self_bias):
    K = None
    for xi in Xi_cells:
        if xi is not None:
            K = xi.shape[0]
            break
    if K is None:
        raise ValueError("No valid sequences for transition update.")

    Cexp = np.zeros((K, K))
    pi_acc = np.zeros(K)
    for Gm, Xi in zip(Gamma_cells, Xi_cells):
        if Gm is None:
            continue
        Cexp += Xi.sum(axis=2)
        pi_acc += Gm[:, 0]

    A_prior = np.ones((K, K))
    np.fill_diagonal(A_prior, self_bias)
    A_new = Cexp + A_prior
    A_new = A_new / A_new.sum(axis=1, keepdims=True)
    pi0_new = pi_acc / pi_acc.sum() if pi_acc.sum() > 0 else np.ones(K) / K
    if not np.all(np.isfinite(pi0_new)):
        pi0_new = np.ones(K) / K
    return A_new, pi0_new


def irls_logreg(X, y, w, lam, max_it=50, tol=1e-6):
    D = X.shape[1]
    b = np.zeros(D)
    I = np.eye(D)
    for _ in range(max_it):
        eta = X @ b
        p = 1.0 / (1.0 + np.exp(-eta))
        p = np.clip(p, 1e-9, 1 - 1e-9)
        W = w * p * (1 - p)
        z = eta + (y - p) / np.maximum(p * (1 - p), 1e-9)
        XtW = X.T * W
        H = XtW @ X + lam * I
        g = XtW @ z
        b_new = np.linalg.solve(H, g)
        if np.linalg.norm(b_new - b) < tol * (1 + np.linalg.norm(b)):
            b = b_new
            break
        b = b_new
    return b


def m_step_betas(X_all, y_all, Gamma_cells, slices, K, lam):
    D = X_all.shape[1]
    beta_new = np.zeros((D, K))
    for k in range(K):
        w_all = np.zeros(X_all.shape[0])
        for (r0, r1), Gm in zip(slices, Gamma_cells):
            if r1 < r0 or Gm is None:
                continue
            w_all[r0:r1 + 1] = Gm[k, :]
        beta_new[:, k] = irls_logreg(X_all, y_all, w_all, lam)
    return beta_new


def fit_glm_hmm(seqs_train, K, D, rng, max_em=MAX_EM, tol_em=TOL_EM,
                 self_bias=SELF_BIAS, lam=LAMBDA_RIDGE, verbose=False, label=""):
    X_all, y_all, slices = make_pooled_design(seqs_train, L)
    beta = 0.01 * rng.standard_normal((D, K))
    A = np.ones((K, K))
    np.fill_diagonal(A, self_bias)
    A = A / A.sum(axis=1, keepdims=True)
    pi0 = np.ones(K) / K

    prev_ll = -np.inf
    ll_sum = prev_ll
    for it in range(max_em):
        Gamma_cells, Xi_cells, ll_sum = e_step_glm_hmm(X_all, y_all, slices, beta, A, pi0)
        A_new, pi0_new = m_step_transitions(Gamma_cells, Xi_cells, self_bias)
        beta_new = m_step_betas(X_all, y_all, Gamma_cells, slices, K, lam)
        rel_improve = (ll_sum - prev_ll) / max(1, abs(prev_ll))
        if verbose:
            print(f"  [{label}] EM {it+1:3d} | LL={ll_sum:.6f} | rel={rel_improve:.3e}")
        beta, A, pi0 = beta_new, A_new, pi0_new
        if rel_improve < tol_em:
            break
        prev_ll = ll_sum

    return dict(beta=beta, A=A, pi0=pi0, ll=ll_sum, X_all=X_all, y_all=y_all, slices=slices)


def posterior_glm_hmm_sequence(X_seq, y_switch, beta, A, pi0):
    if X_seq.shape[0] == 0:
        K = A.shape[0]
        return np.zeros((K, 0)), np.full((K, K), np.nan)
    P1 = sigmoid(X_seq @ beta)
    P1 = np.clip(P1, np.finfo(float).eps, 1 - np.finfo(float).eps)
    like = (P1 * y_switch[:, None] + (1 - P1) * (1 - y_switch[:, None])).T
    Gamma, Xi, _ = fb_core(like, A, pi0)
    Cexp = Xi.sum(axis=2)
    rows = Cexp.sum(axis=1, keepdims=True)
    rows[rows == 0] = 1
    Texp = Cexp / rows
    return Gamma, Texp


def _k_sweep(seqs_train, D, rng):
    """Refit the model at each K in K_VALUES and return LL, AIC and BIC."""
    LL_perK, AIC_perK, BIC_perK = [], [], []
    for K in K_VALUES:
        fit = fit_glm_hmm(seqs_train, K, D, rng, label=f"K={K} sweep")
        LL_perK.append(fit["ll"])
        Nobs = fit["y_all"].size
        p = D * K + K * (K - 1) + (K - 1)
        AIC_perK.append(2 * p - 2 * fit["ll"])
        BIC_perK.append(p * np.log(max(1, Nobs)) - 2 * fit["ll"])
    return {"K_values": np.array(K_VALUES, dtype=float),
            "LL_perK": np.array(LL_perK),
            "AIC_perK": np.array(AIC_perK),
            "BIC_perK": np.array(BIC_perK)}


# Panels
def _panel1_k_sweep(R, STY):
    """Log-likelihood, AIC and BIC against the number of states."""
    K_values = [int(k) for k in R["K_values"]]
    LL_perK = np.asarray(R["LL_perK"], dtype=float)
    AIC_perK = np.asarray(R["AIC_perK"], dtype=float)
    BIC_perK = np.asarray(R["BIC_perK"], dtype=float)
    Kv = np.asarray(K_values, dtype=float)

    x = (Kv - Kv[0]) / max(np.finfo(float).eps, Kv[-1] - Kv[0])
    yv = (LL_perK - LL_perK[0]) / max(np.finfo(float).eps, LL_perK[-1] - LL_perK[0])
    elbow_idx = int(np.argmax(np.abs(yv - x)))
    K_elbow = K_values[elbow_idx]
    iA = int(np.argmin(AIC_perK))
    iB = int(np.argmin(BIC_perK))
    print(f"  Elbow(LL): K={K_elbow} | min AIC at K={K_values[iA]} | min BIC at K={K_values[iB]}")

    fig, axes = plt.subplots(1, 3, figsize=(6.0, 2.0), facecolor="w")
    axes[0].plot(K_values, LL_perK, "-o", lw=STY.lw.fit)
    axes[0].set_xlabel("Number of states K")
    axes[0].set_ylabel("Log-likelihood (train)")
    axes[0].set_title("GLM-HMM fit vs K (LL)")

    axes[1].plot(K_values, AIC_perK, "-o", lw=STY.lw.fit)
    axes[1].set_xlabel("K")
    axes[1].set_ylabel("AIC")
    axes[1].set_title("AIC vs K")

    axes[2].plot(K_values, BIC_perK, "-o", lw=STY.lw.fit)
    axes[2].set_xlabel("K")
    axes[2].set_ylabel("BIC")
    axes[2].set_title("BIC vs K")

    for ax in axes:
        gt_axes(ax, STY)
    gt_figStyle(fig, STY)
    return fig


def _panel_group_bias_usage(group_label, bias, usage, STY, rng_plot, order):
    """Per-state bias and usage for one group, states in the given order (the
    pooled order, the same for every group). bias and usage are (nAnimals, K)
    arrays."""
    K = bias.shape[1]
    valid = np.any(~np.isnan(bias), axis=1) | np.any(~np.isnan(usage), axis=1)
    B = bias[valid]
    U = usage[valid]

    with np.errstate(invalid="ignore"):
        med_bias = np.nanmedian(B, axis=0)
        q25_bias = np.nanpercentile(B, 25, axis=0)
        q75_bias = np.nanpercentile(B, 75, axis=0)
        med_use = np.nanmedian(U, axis=0)
        q25_use = np.nanpercentile(U, 25, axis=0)
        q75_use = np.nanpercentile(U, 75, axis=0)

    order = np.asarray(order, dtype=int).ravel()
    B, U = B[:, order], U[:, order]
    med_bias, q25_bias, q75_bias = med_bias[order], q25_bias[order], q75_bias[order]
    med_use, q25_use, q75_use = med_use[order], q25_use[order], q75_use[order]
    xlabs = [f"s{s+1}" for s in order]

    bias_color = STY.clr.bias
    usage_color = STY.clr.usage

    fig, ax = plt.subplots(figsize=(1.52, 1.43), facecolor="w")
    xs = np.arange(1, K + 1)
    ax.bar(xs, med_bias, width=0.8, color=bias_color, alpha=0.65, edgecolor="none",
           zorder=1)
    ax.bar(xs, -med_use, width=0.8, color=usage_color, alpha=0.65, edgecolor="none",
           zorder=1)

    # Jittered per-animal dots (behind the black median markers).
    for s in range(K):
        xj = xs[s] + 0.14 * (rng_plot.random(B.shape[0]) - 0.5)
        ax.scatter(xj, B[:, s], s=STY.mk.pt, c=[bias_color], alpha=0.60,
                   edgecolors="none", zorder=2)
        xj2 = xs[s] + 0.14 * (rng_plot.random(U.shape[0]) - 0.5)
        ax.scatter(xj2, -U[:, s], s=STY.mk.pt, c=[usage_color], alpha=0.60,
                   edgecolors="none", zorder=2)

    # Black median dot and black interquartile bar per state, so the summary
    # reads clearly against the colored bars behind it.
    for s in range(K):
        ax.plot([xs[s], xs[s]], [q25_bias[s], q75_bias[s]], "-", color="k",
                lw=STY.lw.fit, zorder=3)
        ax.plot([xs[s], xs[s]], [-q25_use[s], -q75_use[s]], "-", color="k",
                lw=STY.lw.fit, zorder=3)
        ax.scatter([xs[s]], [med_bias[s]], s=STY.mk.mean, c="k", zorder=4)
        ax.scatter([xs[s]], [-med_use[s]], s=STY.mk.mean, c="k", zorder=4)

    ax.set_xlim(0.5, K + 0.5)
    ax.set_ylim(-1.05, 1.05)
    ax.set_xticks(xs)
    ax.set_xticklabels(xlabs)
    ax.set_ylabel("Bias (up)  |  Usage (down)")
    # Group name only: the x tick order already shows the bias sorting, and a
    # longer title does not fit the 1.52 in panel.
    ax.set_title(group_label.upper())
    ax.axhline(0, color="k", lw=STY.lw.axis)          # solid 0 baseline
    ax.axhline(0.5, color="k", ls="--", lw=STY.lw.hair)  # dashed 0.5 marker
    gt_axes(ax, STY)
    gt_figStyle(fig, STY)
    return fig


def _fit_all(data_dir):
    """Fit the K = 5 model, run the K sweep and decode every animal.

    Returns the arrays the four sub-panels draw: the fitted parameters, the
    global state order, the K-sweep LL/AIC/BIC, the per-animal per-state bias
    and usage of each group, and the sequence counts printed by _report."""
    rng_em = np.random.default_rng(12345)   # seeds the EM weight initialization

    print("fig4_i_glmhmm: reading the per-animal binary sequences (types 1,4,5)...")
    animal_obs = _build_animal_obs(data_dir)

    counts = {}
    for g in GROUPS:
        idx = [a for a in range(1000) if animal_obs[g][a] is not None]
        tot0 = sum(int(np.sum(animal_obs[g][a] - 1 == 0)) for a in idx)
        tot1 = sum(int(np.sum(animal_obs[g][a] - 1 == 1)) for a in idx)
        ratios = [np.mean(animal_obs[g][a] - 1) for a in idx]
        counts[g] = np.array([len(idx), tot0, tot1, float(np.mean(ratios))])

    seqs_train = []
    seq_owner = []   # (group, animal_idx) parallel to seqs_train
    for g in GROUPS:
        for a in range(1000):
            O = animal_obs[g][a]
            if O is not None and O.size >= MIN_SEQ_LEN:
                seqs_train.append(O)
                seq_owner.append((g, a))
    n_pooled = int(sum(s.size for s in seqs_train))
    print(f"Collected {len(seqs_train)} animals (WT+SH+GT combined) with >= {MIN_SEQ_LEN} samples for TRAINING.")

    D = L + 1

    print(f"Fitting main K={N_STATES} GLM-HMM ({n_pooled} pooled observations)...")
    fit = fit_glm_hmm(seqs_train, N_STATES, D, rng_em, label=f"K={N_STATES} main")
    beta, A, pi0 = fit["beta"], fit["A"], fit["pi0"]
    print(f"  converged: LL={fit['ll']:.3f}")

    # Decode every animal: per-state usage and 0/1 observation-transition matrices.
    usage_by_group = {g: np.full((1000, N_STATES), np.nan) for g in GROUPS}
    obs01_trans_by_state = {g: [None] * 1000 for g in GROUPS}
    decoded = {g: {} for g in GROUPS}      # animal -> (touches from the 4th on, probabilities)

    for g, a in seq_owner:
        O = animal_obs[g][a]
        y_seq = O - 1
        X_seq, y_switch = make_lag_design(y_seq, L)
        Gamma, _ = posterior_glm_hmm_sequence(X_seq, y_switch, beta, A, pi0)
        if Gamma.shape[1] == 0:
            continue
        decoded[g][a] = (y_seq, Gamma)
        usage_by_group[g][a, :] = Gamma.mean(axis=1)

        T = y_seq.size
        mats = [None] * N_STATES
        if T >= L + 2:
            for k in range(N_STATES):
                C = np.zeros((2, 2))
                for t_g in range(1, Gamma.shape[1]):
                    y_prev = y_seq[L + t_g - 1]
                    y_curr = y_seq[L + t_g]
                    if np.isnan(y_prev) or np.isnan(y_curr):
                        continue
                    w = 0.5 * (Gamma[k, t_g - 1] + Gamma[k, t_g])
                    C[int(y_prev), int(y_curr)] += w
                rows = C.sum(axis=1, keepdims=True)
                rows[rows == 0] = 1
                mats[k] = C / rows
        obs01_trans_by_state[g][a] = mats

    # Per-animal per-state bias, drawn by sub-panels p2-p4.
    R = {}
    for g in GROUPS:
        bias = np.full((1000, N_STATES), np.nan)
        for a in range(1000):
            mats = obs01_trans_by_state[g][a]
            if mats is None:
                continue
            for s in range(N_STATES):
                M = mats[s]
                if M is None or not np.all(np.isfinite(M)):
                    continue
                bias[a, s] = 0.5 * (M[0, 1] + M[1, 1])
        R[f"bias_{g}"] = bias
        R[f"usage_{g}"] = usage_by_group[g]

    # Global state ordering, by pooled (all-group) median center bias; the
    # per-group panels below are sorted by it.
    all_bias = np.vstack([R[f"bias_{g}"] for g in GROUPS])
    all_bias = all_bias[np.any(~np.isnan(all_bias), axis=1)]
    global_med_bias = (np.nanmedian(all_bias, axis=0) if all_bias.size
                       else np.full(N_STATES, np.nan))

    # Sub-panel p1: refit at each K for the LL/AIC/BIC curves.
    print("K-sweep (LL/AIC/BIC vs K)...")
    R.update(_k_sweep(seqs_train, D, rng_em))

    R.update(beta=beta, A=A, pi0=pi0, L=L, N_STATES=N_STATES,
             global_order=np.argsort(global_med_bias),
             global_med_bias=global_med_bias, ll=fit["ll"],
             n_train=len(seqs_train), n_pooled=n_pooled,
             **{f"counts_{g}": counts[g] for g in GROUPS})
    R["decoded"] = decoded
    return R


def state_files(decoded):
    """{file name: arrays} of the state files from decoded[g][a] = (touches, probabilities K x n):
    center_data.mat (every touch) and state<k>_prob_data.mat (NaN at the first L touches), one row
    per animal on the 1000-slot axis, NaN after its last touch."""
    out = {"center_data.mat": {}}
    out.update({f"state{k + 1}_prob_data.mat": {} for k in range(N_STATES)})
    for g in GROUPS:
        W = max((v[0].size for v in decoded[g].values()), default=1)
        C = np.full((1000, W), np.nan)
        P = [np.full((1000, W), np.nan) for _ in range(N_STATES)]
        for a, (y, G) in decoded[g].items():
            C[a, :y.size] = y
            for k in range(N_STATES):
                P[k][a, L:y.size] = G[k]                 # the first L touches have no state
        out["center_data.mat"][f"{g}_center"] = C
        for k in range(N_STATES):
            out[f"state{k + 1}_prob_data.mat"][f"{g}_prob"] = P[k]
    return out


def load_states(folder):
    """The state files of a data folder: per group the 0/1 touches and the K probability rows."""
    C = loadmat(os.path.join(folder, "center_data.mat"))
    P = [loadmat(os.path.join(folder, f"state{k + 1}_prob_data.mat")) for k in range(N_STATES)]
    return {g: (np.asarray(C[f"{g}_center"], dtype=float),
                [np.asarray(p[f"{g}_prob"], dtype=float) for p in P]) for g in GROUPS}


def summarize_states(S):
    """Per group the per-animal per-state usage and bias the panels draw, and the pooled state
    order, from the state files (load_states)."""
    R = {}
    for g in GROUPS:
        C, P = S[g]
        usage = np.full((1000, N_STATES), np.nan)
        bias = np.full((1000, N_STATES), np.nan)
        for a in range(C.shape[0]):
            n = int(np.sum(~np.isnan(P[0][a])))          # touches with a state, from touch L + 1
            if n == 0:
                continue
            y = C[a, L:L + n]
            G = np.vstack([p[a, L:L + n] for p in P])    # K x n
            usage[a, :] = G.mean(axis=1)
            if n < 2:
                continue
            for k in range(N_STATES):
                M = np.zeros((2, 2))
                for t in range(1, n):
                    M[int(y[t - 1]), int(y[t])] += 0.5 * (G[k, t - 1] + G[k, t])
                rows = M.sum(axis=1, keepdims=True)
                rows[rows == 0] = 1
                M = M / rows
                bias[a, k] = 0.5 * (M[0, 1] + M[1, 1])
        R[f"bias_{g}"] = bias
        R[f"usage_{g}"] = usage
        R[f"n_{g}"] = int(np.sum(np.any(~np.isnan(P[0]), axis=1)))
        R[f"touches_{g}"] = int(np.sum(~np.isnan(P[0])))
    all_bias = np.vstack([R[f"bias_{g}"] for g in GROUPS])
    all_bias = all_bias[np.any(~np.isnan(all_bias), axis=1)]
    R["global_order"] = np.argsort(np.nanmedian(all_bias, axis=0))
    return R


def load_k_sweep(folder):
    """The K-sweep curves (k_sweep_data.mat) under the names _panel1_k_sweep reads."""
    W = loadmat(os.path.join(folder, "k_sweep_data.mat"))
    return {"K_values": np.array(K_VALUES, dtype=float),
            **{f"{k}_perK": np.asarray(W[k], dtype=float).ravel() for k in ("LL", "AIC", "BIC")}}


def _report(R):
    """Print the decoded animals and touches and the K sweep."""
    for g in GROUPS:
        print(f"  {g.upper()}: n={R[f'n_{g}']} animals, {R[f'touches_{g}']} decoded touches")
    for K, ll, aic, bic in zip(R["K_values"], R["LL_perK"], R["AIC_perK"], R["BIC_perK"]):
        print(f"  K={int(K):2d} | LL={ll:.3f} | AIC={aic:.3f} | BIC={bic:.3f}")


def main(data_dir=DATA, out_dir=HERE, refit=REFIT):
    STY = gt_init()
    rng_plot = np.random.default_rng()

    if refit or not os.path.exists(os.path.join(data_dir, "state1_prob_data.mat")):
        F = _fit_all(data_dir)
        files = {data_dir: state_files(F["decoded"])}
        files[data_dir]["k_sweep_data.mat"] = {k: F[f"{k}_perK"] for k in ("LL", "AIC", "BIC")}
        for folder, named in files.items():
            os.makedirs(folder, exist_ok=True)
            for name, arrays in named.items():
                savemat(os.path.join(folder, name), arrays, do_compression=True)
                print(f"  wrote {os.path.join(folder, name)}")
    else:
        print("fig4_i_glmhmm: plotting the state probabilities in data/fig4/fig4_i_glmhmm"
              "\n  (set GT_REFIT=1 to refit from center_data.mat, which takes about 50 minutes)")
    R = summarize_states(load_states(data_dir))
    R.update(load_k_sweep(data_dir))

    _report(R)

    figs = [_panel1_k_sweep(R, STY)]
    for g in GROUPS:
        figs.append(_panel_group_bias_usage(g, R[f"bias_{g}"], R[f"usage_{g}"],
                                            STY, rng_plot, R["global_order"]))

    for i, fig in enumerate(figs, start=1):
        gt_saveFig(fig, f"fig4_i_glmhmm_p{i}", out_dir)

    return figs


if __name__ == "__main__":
    main()
