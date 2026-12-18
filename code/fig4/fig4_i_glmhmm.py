"""Fig. 4i. Center bias and usage of the five GLM-HMM states.

We refitted a five-state GLM-HMM to the corrected touch sequences from
tasks 1, 4 and 5, pooling WT, SH and GT. We kept each animal's sequence
separate. We inserted one neutral interval between consecutive sessions
so the boundary would provide no evidence for either staying in the
same region or switching between center and edge.

We set each task’s center boundary using the position and size of the
central stimulus. A touch is central when 1 - |y| exceeds 0.15 on
task 1 or 0.25 on tasks 4 and 5. The vertical coordinate is x_user on
task 1 and y_user on tasks 4 and 5. Values
below the boundary indicate edge touches. Masked positions and exact
boundary ties are left unclassified.

The model used 70,954 classified touches from 49 group-animal observations.
Animals needed at least 10 classified touches in total across these tasks.
We included all sessions with at least one classified touch in fitting
and scoring for these animals, including short sessions.

Each state has a logistic regression for switching between center (1)
and edge (0). The predictors are an intercept and the previous three
positions. Missing lags at the start of an animal's sequence are zero.
The neutral interval is coded 0.5. Transitions involving it have equal
likelihood in all states and zero weight in the regression update.
The hidden state and lag history continue through the interval.

We fitted the model by expectation-maximization with seed 12345,
transition prior weights of 12 on the diagonal and 1 elsewhere, a ridge
penalty of 0.0001 for the logistic regressions (IRLS) and a relative
log-likelihood improvement threshold of 1e-8.

We calculated a posterior probability for each state at every real touch,
including the first. The first touch has a neutral outcome for scoring.
We averaged each state's probability within each session and then gave
equal weight to sessions with at least 10 classified touches.

Center bias uses all adjacent classified touches within sessions, including
short sessions. Each pair contributes the mean of its two state probabilities
to the corresponding transition count. After normalizing each starting
position separately, bias is 0.5 × (P(center | edge) + P(center | center)).

center_data.mat stores <group>_center and <group>_session by animal for
wt, sh and gt. Session numbers continue across tasks. glmhmm_model.mat
stores beta, A and pi0. The five state<k>_prob_data.mat files store
<group>_prob for real touches only. By default this script reads those
probabilities. GT_RESCORE=1 recalculates them and updates state3.mat
for Fig. 4j using the saved model.

The separate model-selection fits joined sessions directly, without
neutral intervals. k_sweep_data.mat stores K, LL, AIC, BIC, n_params and
n_outcomes for one to five states. For n = 70,905 modeled outcomes and
p = 4K + K(K - 1) + K - 1 parameters, AIC = 2p - 2LL and BIC = p ln(n) - 2LL.
AIC was lowest at five states and BIC at four.

States are ordered by median center bias across groups (s4, s3, s2, s1, s5).
Bars above zero show median bias. Bars below zero show median usage,
which is stored as a positive fraction. Points represent animals, and
the lines show the interquartile range. No group test is applied.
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

BOUNDS = {1: 0.15, 2: 0.2, 3: 0.2, 4: 0.25, 5: 0.25}   # center when 1 - |y| exceeds it
MIN_SEQ_LEN = 10
N_STATES = 5
TYPES = [1, 4, 5]
GROUPS = ["wt", "sh", "gt"]

# GT_RESCORE=1 scores center_data.mat with the model and rewrites the state files.
RESCORE = os.environ.get("GT_RESCORE", "0") not in ("", "0")

L = 3
MODEL_FILE = "glmhmm_model.mat"         # the model, in this panel's data folder
OCC_STATE = 3                           # 0-based index of the least center-biased state
MIN_SESSION_TOUCHES = 10                # sessions shorter than this do not enter the usage
BUFFER_VALUE = 0.5                      # a neutral slot: passes no evidence
BUFFER_LEN = 1                          # slots between consecutive sessions
OCC_DIR = os.path.join(HERE, "..", "..", "data", "fig4", "fig4_j_state_occupancy")


# Data assembly
def _build_animal_obs(data_dir):
    """Per animal, its sessions as symbol sequences (1 = edge, 2 = center), in the order
    center_data.mat joins them (<g>_center, split by <g>_session)."""
    C = loadmat(os.path.join(data_dir, "center_data.mat"))
    animal_obs = {g: [None] * 1000 for g in GROUPS}
    for g in GROUPS:
        M = np.asarray(C[f"{g}_center"], dtype=float)
        K = np.asarray(C[f"{g}_session"], dtype=float)
        for a in range(M.shape[0]):
            ok = ~np.isnan(M[a])
            if not ok.any():
                continue
            y, s = M[a][ok], K[a][ok]
            animal_obs[g][a] = [y[s == k] + 1 for k in np.unique(s)]
    return animal_obs


# GLM-HMM core
def sigmoid(a):
    return 1.0 / (1.0 + np.exp(-a))


def buffered_stream(sessions):
    """An animal's sessions end to end as 0/1 values, with BUFFER_LEN slots of BUFFER_VALUE
    between consecutive sessions, and a flag per slot for whether it is a real touch."""
    sym, real = [], []
    for i, O in enumerate(sessions):
        if i:
            sym += [BUFFER_VALUE] * BUFFER_LEN
            real += [False] * BUFFER_LEN
        sym += list(np.asarray(O, dtype=float) - 1)
        real += [True] * len(O)
    return np.array(sym, dtype=float), np.array(real, dtype=bool)


def buffered_design(sym):
    """The lag design over a buffered stream: one row per slot from the second on, with an
    intercept and the L previous slots as regressors (0 before the stream starts), and the
    outcome |y_t - y_(t-1)|. An outcome involving a neutral 0.5 slot is 0.5, whose likelihood
    is the same under every state, so the slot carries no evidence; it only spends a
    transition."""
    T = sym.size
    t = np.arange(1, T)
    X = np.ones((t.size, L + 1))
    for l_ in range(1, L + 1):
        src = t - l_
        X[:, l_] = np.where(src >= 0, sym[np.clip(src, 0, T - 1)], 0.0)
    return X, np.abs(sym[t] - sym[t - 1])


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


def score_animal(sessions, beta, A, pi0):
    """An animal's touches (0/1) and their K x n state probabilities. Its sessions are one buffered
    stream (buffered_stream, buffered_design) with one more step in front for the animal's first
    touch, whose outcome is set to BUFFER_VALUE: like the first touch of every later session it
    carries no evidence, so its probability comes from pi0 and the touches after it. The buffer
    slots' columns are dropped."""
    sym, real = buffered_stream(sessions)
    X_seq, y_switch = buffered_design(sym)
    X_seq = np.vstack([np.r_[1.0, np.zeros(L)], X_seq])
    y_switch = np.r_[BUFFER_VALUE, y_switch]
    Gamma, _ = posterior_glm_hmm_sequence(X_seq, y_switch, beta, A, pi0)
    return sym[real], Gamma[:, real]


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
    fig.subplots_adjust(left=0.115, right=0.985, wspace=0.79, bottom=0.22, top=0.82)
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
    fig.subplots_adjust(left=0.32, right=0.965, bottom=0.17, top=0.825)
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


def load_model(data_dir):
    """The GLM-HMM: beta ((L + 1) x K), A (K x K) and pi0 (K)."""
    M = loadmat(os.path.join(data_dir, MODEL_FILE))
    return (np.asarray(M["beta"], dtype=float), np.asarray(M["A"], dtype=float),
            np.asarray(M["pi0"], dtype=float).ravel())


def rescore(data_dir):
    """Score every animal of center_data.mat with the model: decoded[g][a] = (touches,
    K x n state probabilities, session of each touch) for animals with at least MIN_SEQ_LEN
    touches. The sessions are one sequence with BUFFER_LEN neutral slots between them, which
    are not scored; every touch is scored, the animal's first included (score_animal)."""
    beta, A, pi0 = load_model(data_dir)
    animal_obs = _build_animal_obs(data_dir)
    decoded = {g: {} for g in GROUPS}
    for g in GROUPS:
        for a in range(1000):
            ss = animal_obs[g][a]
            if ss is None or sum(len(O) for O in ss) < MIN_SEQ_LEN:
                continue
            y, G = score_animal(ss, beta, A, pi0)
            sess = np.concatenate([np.full(len(O), k, dtype=float) for k, O in enumerate(ss, start=1)])
            decoded[g][a] = (y, G, sess)
    return decoded


def session_usage(G, sess):
    """Per-state usage: the mean probability within each session of at least
    MIN_SESSION_TOUCHES touches, sessions weighted equally. An animal with no such session
    weights all of its scored sessions equally, and one with none of those its scored touches."""
    scored = ~np.isnan(G[0])
    ids = np.unique(sess)
    means = [G[:, scored & (sess == k)].mean(axis=1) for k in ids
             if np.sum(sess == k) >= MIN_SESSION_TOUCHES and np.any(scored & (sess == k))]
    if not means:
        means = [G[:, scored & (sess == k)].mean(axis=1) for k in ids if np.any(scored & (sess == k))]
    return np.mean(means, axis=0) if means else G[:, scored].mean(axis=1)


def session_bias(y, G, sess):
    """Per-state center bias from the probability-weighted 2 x 2 table of consecutive scored
    touches inside one session: each pair adds 0.5 * (p[t-1] + p[t]) to its (previous,
    current) cell, rows normalized; bias = 0.5 * (P(center | edge) + P(center | center))."""
    scored = ~np.isnan(G[0])
    ok = scored[:-1] & scored[1:] & (sess[:-1] == sess[1:])
    prev, cur = y[:-1][ok], y[1:][ok]
    bias = np.full(N_STATES, np.nan)
    for k in range(N_STATES):
        w = (0.5 * (G[k, :-1] + G[k, 1:]))[ok]
        M = np.array([[w[(prev == p) & (cur == c)].sum() for c in (0, 1)] for p in (0, 1)])
        rows = M.sum(axis=1, keepdims=True)
        rows[rows == 0] = 1
        M = M / rows
        bias[k] = 0.5 * (M[0, 1] + M[1, 1])
    return bias


def occupancy_file(decoded):
    """state3.mat for panel j: per animal 100 x the usage of state OCC_STATE, the least
    center-biased state (session_usage)."""
    r = {}
    for i, g in enumerate(GROUPS, start=1):
        v = np.full((1, 1000), np.nan)
        for a, (y, G, sess) in decoded[g].items():
            v[0, a] = 100 * session_usage(G, sess)[OCC_STATE]
        r[f"r{i}"] = v
    return r


def state_files(decoded):
    """{file name: arrays} of the state files from decoded[g][a] = (touches, probabilities
    K x n, sessions): state<k>_prob_data.mat, one row per animal on the 1000-slot axis, NaN
    after its last touch."""
    out = {f"state{k + 1}_prob_data.mat": {} for k in range(N_STATES)}
    for g in GROUPS:
        W = max((v[0].size for v in decoded[g].values()), default=1)
        P = [np.full((1000, W), np.nan) for _ in range(N_STATES)]
        for a, (y, G, sess) in decoded[g].items():
            for k in range(N_STATES):
                P[k][a, :y.size] = G[k]
        for k in range(N_STATES):
            out[f"state{k + 1}_prob_data.mat"][f"{g}_prob"] = P[k]
    return out


def load_states(folder):
    """The state files of a data folder: per group the 0/1 touches, their sessions and the K
    probability rows."""
    C = loadmat(os.path.join(folder, "center_data.mat"))
    P = [loadmat(os.path.join(folder, f"state{k + 1}_prob_data.mat")) for k in range(N_STATES)]
    return {g: (np.asarray(C[f"{g}_center"], dtype=float),
                np.asarray(C[f"{g}_session"], dtype=float),
                [np.asarray(p[f"{g}_prob"], dtype=float) for p in P]) for g in GROUPS}


def summarize_states(S):
    """Per group the per-animal per-state usage (session_usage) and bias (session_bias) the
    panels draw, and the pooled state order, from the state files (load_states)."""
    R = {}
    for g in GROUPS:
        C, Ks, P = S[g]
        usage = np.full((1000, N_STATES), np.nan)
        bias = np.full((1000, N_STATES), np.nan)
        for a in range(C.shape[0]):
            n = int(np.sum(~np.isnan(Ks[a])))
            if n == 0 or n > P[0].shape[1] or not np.any(~np.isnan(P[0][a, :n])):
                continue
            y, sess = C[a, :n], Ks[a, :n]
            G = np.vstack([p[a, :n] for p in P])
            usage[a, :] = session_usage(G, sess)
            bias[a, :] = session_bias(y, G, sess)
        R[f"bias_{g}"] = bias
        R[f"usage_{g}"] = usage
        R[f"n_{g}"] = int(np.sum(np.any(~np.isnan(P[0]), axis=1)))
        R[f"touches_{g}"] = int(np.sum(~np.isnan(P[0])))
    all_bias = np.vstack([R[f"bias_{g}"] for g in GROUPS])
    all_bias = all_bias[np.any(~np.isnan(all_bias), axis=1)]
    R["global_order"] = np.argsort(np.nanmedian(all_bias, axis=0))
    return R


def load_k_sweep(folder):
    """The model-selection curves (k_sweep_data.mat) under the names _panel1_k_sweep reads."""
    W = loadmat(os.path.join(folder, "k_sweep_data.mat"))
    return {"K_values": np.asarray(W["K"], dtype=float).ravel(),
            **{f"{k}_perK": np.asarray(W[k], dtype=float).ravel() for k in ("LL", "AIC", "BIC")}}


def _report(R):
    """Print the decoded animals and touches and the K sweep."""
    for g in GROUPS:
        print(f"  {g.upper()}: n={R[f'n_{g}']} animals, {R[f'touches_{g}']} decoded touches")
    for K, ll, aic, bic in zip(R["K_values"], R["LL_perK"], R["AIC_perK"], R["BIC_perK"]):
        print(f"  K={int(K):2d} | LL={ll:.3f} | AIC={aic:.3f} | BIC={bic:.3f}")


def main(data_dir=DATA, out_dir=HERE, rescore_first=RESCORE):
    STY = gt_init()
    rng_plot = np.random.default_rng()

    if rescore_first or not os.path.exists(os.path.join(data_dir, "state1_prob_data.mat")):
        print("fig4_i_glmhmm: scoring center_data.mat with the model "
              f"({MODEL_FILE})")
        decoded = rescore(data_dir)
        files = {data_dir: {k: v for k, v in state_files(decoded).items() if k != "center_data.mat"},
                 OCC_DIR: {"state3.mat": occupancy_file(decoded)}}
        for folder, named in files.items():
            os.makedirs(folder, exist_ok=True)
            for name, arrays in named.items():
                savemat(os.path.join(folder, name), arrays, do_compression=True)
                print(f"  wrote {os.path.join(folder, name)}")
    else:
        print("fig4_i_glmhmm: plotting the state probabilities in data/fig4/fig4_i_glmhmm"
              "\n  (set GT_RESCORE=1 to rescore center_data.mat with the model)")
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
