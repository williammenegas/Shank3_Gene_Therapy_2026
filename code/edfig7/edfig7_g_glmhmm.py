"""ED Fig. 7g. Center bias and usage of the five GLM-HMM states.

We refitted a five-state GLM-HMM to the corrected touch sequences from
tasks 2 and 3, pooling WT, SH and GT. We kept each animal's sequence
separate. We inserted one neutral interval between consecutive sessions
so the boundary would provide no evidence for either staying in the
same region or switching between center and edge.

We set each task’s center boundary using the position and size of the
central stimulus. A touch is central when 1 - |y| exceeds 0.20 on
tasks 2 and 3. The vertical coordinate is y_user on both tasks. Values
below the boundary indicate edge touches. Masked positions and exact
boundary ties are left unclassified.

The model used 77,598 classified touches from 49 group-animal observations.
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
probabilities. GT_RESCORE=1 recalculates them and updates the file
state3_control.mat
for ED Fig. 7h using the saved model.

States are ordered by median center bias across groups (s4, s2, s5, s3, s1).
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
DATA = os.path.join(HERE, "..", "..", "data", "edfig7", "edfig7_g_glmhmm")

BOUNDS = {1: 0.15, 2: 0.2, 3: 0.2, 4: 0.25, 5: 0.25}   # center when 1 - |y| exceeds it
MIN_SEQ_LEN = 10
N_STATES = 5
TYPES = (2, 3)
GROUPS = ("wt", "sh", "gt")

# GT_RESCORE=1 scores center_data.mat with the model and rewrites the state files.
RESCORE = os.environ.get("GT_RESCORE", "0") not in ("", "0")

L = 3                                               # number of lag features
MODEL_FILE = "glmhmm_model.mat"         # the model, in this panel's data folder
OCC_STATE = 3                           # 0-based index of the least center-biased state
MIN_SESSION_TOUCHES = 10                # sessions shorter than this do not enter the usage
BUFFER_VALUE = 0.5                      # a neutral slot: passes no evidence
BUFFER_LEN = 1                          # slots between consecutive sessions
OCC_DIR = os.path.join(HERE, "..", "..", "data", "edfig7", "edfig7_h_state_occupancy")

EPS = np.finfo(float).eps


# ---------------------------------------------------------------------------
# Model components
# ---------------------------------------------------------------------------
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
    """Scaled forward-backward pass over one sequence.

    like: K x T per-state observation likelihoods. Returns the state posteriors
    Gamma (K x T), the pairwise posteriors Xi (K x K x T-1) and the sequence
    log-likelihood.
    """
    K, T = like.shape
    alpha = np.zeros((K, T))
    c = np.zeros(T)
    alpha[:, 0] = pi0 * like[:, 0]
    c[0] = alpha[:, 0].sum()
    if c[0] == 0:
        c[0] = EPS
    alpha[:, 0] /= c[0]

    AT = A.T
    for t in range(1, T):
        a = (AT @ alpha[:, t - 1]) * like[:, t]
        s = a.sum()
        if s == 0:
            s = EPS
        alpha[:, t] = a / s
        c[t] = s

    beta = np.ones((K, T))
    for t in range(T - 2, -1, -1):
        b = A @ (like[:, t + 1] * beta[:, t + 1])
        beta[:, t] = b / c[t + 1]

    Gamma = alpha * beta
    Gamma = Gamma / np.maximum(Gamma.sum(axis=0), EPS)

    Xi = np.zeros((K, K, T - 1))
    for t in range(T - 1):
        likexbeta = like[:, t + 1] * beta[:, t + 1]
        numer = np.outer(alpha[:, t], likexbeta) * A
        denom = numer.sum()
        if denom == 0:
            denom = EPS
        Xi[:, :, t] = numer / denom

    ll = np.sum(np.log(c))
    return Gamma, Xi, ll


def posterior_glm_hmm_sequence(X_seq, y_switch, beta, A, pi0):
    """Posterior state probabilities and expected transition matrix for one
    sequence under a fitted model."""
    K = A.shape[0]
    if X_seq.shape[0] == 0:
        return np.full((K, 0), np.nan), np.full((K, K), np.nan)
    P1 = sigmoid(X_seq @ beta)
    P1 = np.clip(P1, EPS, 1 - EPS)
    like = (P1 * y_switch[:, None] + (1 - P1) * (1 - y_switch[:, None])).T
    Gamma, Xi, _ = fb_core(like, A, pi0)
    Cexp = Xi.sum(axis=2)
    rows = Cexp.sum(axis=1)
    rows[rows == 0] = 1
    Texp = Cexp / rows[:, None]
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


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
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
    """state3_control.mat for panel h: per animal 100 x the usage of state OCC_STATE, the
    least center-biased state (session_usage)."""
    r = {}
    for i, g in enumerate(GROUPS, start=1):
        v = np.full((1000, 1), np.nan)
        for a, (y, G, sess) in decoded[g].items():
            v[a, 0] = 100 * session_usage(G, sess)[OCC_STATE]
        r[f"r{i}_control"] = v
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


def _report(R):
    """Print the decoded animals and touches."""
    for g in GROUPS:
        print(f"  {g.upper()}: n={R[f'n_{g}']} animals, {R[f'touches_{g}']} decoded touches")


def main(data_dir=DATA, out_dir=HERE, rescore_first=RESCORE):
    """Draw one bias/usage figure per group from the GLM-HMM's state probabilities."""
    STY = gt_init()

    if rescore_first or not os.path.exists(os.path.join(data_dir, "state1_prob_data.mat")):
        print(f"edfig7_g_glmhmm: scoring center_data.mat with the model ({MODEL_FILE})")
        decoded = rescore(data_dir)
        files = {data_dir: {k: v for k, v in state_files(decoded).items() if k != "center_data.mat"},
                 OCC_DIR: {"state3_control.mat": occupancy_file(decoded)}}
        for folder, named in files.items():
            os.makedirs(folder, exist_ok=True)
            for name, arrays in named.items():
                savemat(os.path.join(folder, name), arrays, do_compression=True)
                print(f"  wrote {os.path.join(folder, name)}")
    else:
        print("edfig7_g_glmhmm: plotting the state probabilities in data/edfig7/edfig7_g_glmhmm"
              "\n  (set GT_RESCORE=1 to rescore center_data.mat with the model)")
    R = summarize_states(load_states(data_dir))

    _report(R)

    metrics = {g: R[f"bias_{g}"] for g in GROUPS}
    usage_by_group = {g: R[f"usage_{g}"] for g in GROUPS}

    # ---- sorted bias-up / usage-down summary, one figure per group ----------
    rng_plot = np.random.default_rng(0)    # seeds the per-animal dot jitter only
    biasColor = tuple(STY.clr.bias)
    usageColor = tuple(STY.clr.usage)
    barsAlpha = 0.65
    dotAlpha = 0.60
    dotSize = STY.mk.pt

    figs = []
    for g in GROUPS:
        B = metrics[g]
        U = usage_by_group[g]

        valid = np.any(~np.isnan(B), axis=1) | np.any(~np.isnan(U), axis=1)
        B = B[valid]
        U = U[valid]

        if B.size == 0 and U.size == 0:
            print(f"WARNING: {g.upper()}: no data to plot.")
            continue

        with np.errstate(invalid="ignore"):
            medBias = np.nanmedian(B, axis=0)
            q25Bias = np.nanpercentile(B, 25, axis=0)
            q75Bias = np.nanpercentile(B, 75, axis=0)
            medUse = np.nanmedian(U, axis=0)
            q25Use = np.nanpercentile(U, 25, axis=0)
            q75Use = np.nanpercentile(U, 75, axis=0)

        order = np.asarray(R["global_order"], dtype=int).ravel()   # pooled order, every group
        B = B[:, order]
        U = U[:, order]
        medBias = medBias[order]
        q25Bias = q25Bias[order]
        q75Bias = q75Bias[order]
        medUse = medUse[order]
        q25Use = q25Use[order]
        q75Use = q75Use[order]

        xlabs = [f"s{int(s)+1}" for s in order]   # state index before sorting, 1-based

        fig, ax = plt.subplots(figsize=(5.2, 3.4), facecolor="w")
        fig.subplots_adjust(left=0.12, right=0.72, bottom=0.12, top=0.90)
        ax.set_axisbelow(False)

        xpos = np.arange(1, N_STATES + 1)
        ax.bar(xpos, medBias, width=0.8, color=biasColor, alpha=barsAlpha, edgecolor="none")
        ax.bar(xpos, -medUse, width=0.8, color=usageColor, alpha=barsAlpha, edgecolor="none")

        for si in range(N_STATES):
            s = si + 1
            ax.plot([s, s], [q25Bias[si], q75Bias[si]], "-", color=biasColor, lw=2.5)
            ax.plot([s, s], [-q25Use[si], -q75Use[si]], "-", color=usageColor, lw=2.5)

        for si in range(N_STATES):
            s = si + 1
            nB = B.shape[0]
            xj = s + 0.14 * (rng_plot.random(nB) - 0.5)
            ax.scatter(xj, B[:, si], s=dotSize, c=[biasColor], alpha=dotAlpha,
                       edgecolors=[biasColor], linewidths=0.3)
            nU = U.shape[0]
            xj2 = s + 0.14 * (rng_plot.random(nU) - 0.5)
            ax.scatter(xj2, -U[:, si], s=dotSize, c=[usageColor], alpha=dotAlpha,
                       edgecolors=[usageColor], linewidths=0.3)

        ax.set_xlim(0.5, N_STATES + 0.5)
        ax.set_ylim(-1.05, 1.05)
        ax.set_xticks(xpos)
        ax.set_xticklabels(xlabs, rotation=0)
        ax.set_ylabel("Bias (up)  |  Usage (down)", fontname=STY.font.name, fontsize=STY.font.tick)
        ax.set_title(f"{g.upper()}",
                     fontname=STY.font.name, fontsize=STY.font.title)

        ax.axhline(0, color="k", lw=STY.lw.hair, linestyle="-")
        ax.axhline(0.5, color="k", lw=STY.lw.hair, linestyle=":")

        from matplotlib.patches import Patch
        from matplotlib.lines import Line2D
        legend_handles = [
            Patch(facecolor=biasColor, alpha=barsAlpha, label="Median bias"),
            Patch(facecolor=usageColor, alpha=barsAlpha, label="Median usage"),
            Line2D([0], [0], color="k", lw=2.5, label="IQR"),
        ]
        ax.legend(handles=legend_handles, loc="center left", bbox_to_anchor=(1.02, 0.5),
                  frameon=False, fontsize=STY.font.tick)

        # ---- axis styling: house tick and line settings, then all four
        # spines restored so the panel keeps its full frame.
        gt_axes(ax, STY)
        ax.spines["top"].set_visible(True)
        ax.spines["right"].set_visible(True)
        for side in ("top", "right"):
            ax.spines[side].set_linewidth(STY.lw.axis)
            ax.spines[side].set_color(tuple(STY.clr.axis))
        ax.title.set_fontsize(STY.font.tick)
        for txt in fig.findobj(match=plt.Text):
            txt.set_fontsize(STY.font.tick)
            txt.set_fontname(STY.font.name)

        gt_figStyle(fig, STY)
        gt_saveFig(fig, f"edfig7_g_glmhmm_biasusage_{g}", out_dir)
        figs.append(fig)

        n_report = B.shape[0]
        print(f"{g.upper()}: n={n_report} animals, states sorted (orig idx) = {xlabs}, "
              f"medBias={np.round(medBias,3).tolist()}, medUse={np.round(medUse,3).tolist()}")

    return figs


if __name__ == "__main__":
    main()
