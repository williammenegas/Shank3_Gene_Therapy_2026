"""Extended Data Figure 7, panel g: GLM-HMM decomposition of touchscreen
behavior into hidden states, per-state bias and usage.

Data: this panel's data folder holds, one row per animal (1000-slot axis), the
animal's touches on session types 2 and 3 joined end to end, NaN only after its
last touch: `center_data.mat` (`wt_center`, `sh_center`, `gt_center`: 1 for a
touch in the center, 0 for one at the edge, with Y = 1 - y_touches above or
below STATE_THRESH = 0.3, touches exactly at the threshold left out) and
`state1_prob_data.mat` ...
`state5_prob_data.mat` (`wt_prob`, `sh_prob`, `gt_prob`: the probability of
that state at each touch, NaN at the first L = 3 touches, which only serve as
the model's lag inputs), and `glmhmm_model_v17.mat` holds the frozen model
(`beta`, `A`, `pi0`).

Model: a frozen K = N_STATES = 5 state GLM-HMM (generalised linear model with
hidden Markov dynamics), fitted in v17 and not refit since. It was fitted by
expectation-maximization on the v17 `center_data.mat` sequences of every
eligible animal from all three groups pooled together (sequences shorter than
MIN_SEQ_LEN = 10 observations excluded), so the model is shared across groups
and only the posterior state usage differs by group. In v18, duplicated
sessions were removed from `center_data.mat` and the corrected sequences were
scored with this frozen model; the model was not retrained, so every animal
whose touches did not change keeps its v17 state probabilities.

Each state's emission model is a logistic regression, sigmoid(X @ beta_k),
giving the probability of a switch (y_t differing from y_{t-1}) from an
intercept plus L = 3 lags of the binarized series. The transition matrix
carries a sticky Dirichlet prior with SELF_BIAS = 12 on the diagonal, so states
persist.

The v17 fit alternated a scaled forward-backward E step with an M step for the
transition matrix (sticky Dirichlet prior, SELF_BIAS = 12) and each state's
beta_k (responsibility-weighted ridge logistic regression by iteratively
reweighted least squares, ridge penalty 1e-4), seeded 12345, until the relative
log-likelihood improvement fell below 1e-8.

Scoring: every animal with at least MIN_SEQ_LEN + L observations is scored with
the frozen model by scaled forward-backward (`fb_core`), giving posterior state
probabilities (the state<k>_prob rows; the first L frames
have no lag features and are left out). A state's usage is the mean of its
probability row, and its responsibility-weighted 2 x 2 observation transition
matrix is formed by adding 0.5 * (p[t-1] + p[t]) to the (y_prev, y_curr) cell
of each pair of consecutive touches and normalizing each row. From each of
those matrices, the state's center bias is
0.5 * (P(y_t = 1 | y_{t-1} = 0) + P(y_t = 1 | y_{t-1} = 1)).

Plot: one figure per group. The five states are sorted by ascending pooled
median bias (all animals), the same order in every group. Median bias is drawn
as upward bars and median usage as downward bars,
each with a 25th-to-75th-percentile bar and jittered per-animal dots. The x
tick labels give each state's index before sorting. The y axis spans
[-1.05, 1.05], with reference lines at 0 and 0.5.

The script plots from the stored state files by default. Set the environment
variable GT_RESCORE=1 to score center_data.mat with the frozen model and
rewrite the state<k>_prob files and
data/edfig7/edfig7_h_state_occupancy/state3_control.mat (100 x the usage of
state s4, the least center-biased state, per animal) before plotting.
Rescoring takes seconds and reproduces the stored files (to about 1e-12, the
precision to which the stored v17 probabilities were saved).

Random number generation: a generator seeded 0 produces the per-animal dot
jitter in the plots.

The panel is descriptive; the GLM-HMM is a model fit rather than a hypothesis
test, and no significance test is applied.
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

STATE_THRESH = 0.3
MIN_SEQ_LEN = 10
N_STATES = 5
TYPES = (2, 3)
GROUPS = ("wt", "sh", "gt")

# GT_RESCORE=1 scores center_data.mat with the frozen v17 model and rewrites the state files.
RESCORE = os.environ.get("GT_RESCORE", "0") not in ("", "0")

L = 3                                               # number of lag features
MODEL_FILE = "glmhmm_model_v17.mat"                 # frozen model, in this panel's data folder
OCC_STATE = 3                                       # 0-based index of s4, the least center-biased state
OCC_DIR = os.path.join(HERE, "..", "..", "data", "edfig7", "edfig7_h_state_occupancy")

EPS = np.finfo(float).eps


# ---------------------------------------------------------------------------
# Model components
# ---------------------------------------------------------------------------
def sigmoid(a):
    return 1.0 / (1.0 + np.exp(-a))


def make_lag_design(y01, Lval):
    """Build the lag design matrix for one sequence.

    y01: 1-D 0/1 array. Returns (X, y_switch), where X holds an intercept and
    `Lval` lags of y01 and y_switch marks where the series changes value.
    """
    y01 = np.asarray(y01, dtype=float).ravel()
    T = y01.size
    if T <= Lval:
        return np.zeros((0, Lval + 1)), np.zeros((0,))
    X = np.ones((T - Lval, Lval + 1))
    for l in range(1, Lval + 1):
        X[:, l] = y01[Lval - l:T - l]
    y_curr = y01[Lval:T]
    y_prev = y01[Lval - 1:T - 1]
    y_switch = (y_curr != y_prev).astype(float)
    return X, y_switch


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


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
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


def load_model(data_dir):
    """The frozen v17 GLM-HMM: beta ((L + 1) x K), A (K x K) and pi0 (K)."""
    M = loadmat(os.path.join(data_dir, MODEL_FILE))
    return (np.asarray(M["beta"], dtype=float), np.asarray(M["A"], dtype=float),
            np.asarray(M["pi0"], dtype=float).ravel())


def rescore(data_dir):
    """Score every animal of center_data.mat with the frozen model: decoded[g][a] =
    (touches, K x n state probabilities) for animals with at least MIN_SEQ_LEN + L touches."""
    beta, A, pi0 = load_model(data_dir)
    animal_obs = _build_animal_obs(data_dir)
    decoded = {g: {} for g in GROUPS}
    for g in GROUPS:
        for a in range(1000):
            O = animal_obs[g][a]
            if O is None or O.size < (MIN_SEQ_LEN + L):
                continue
            y_seq = O - 1
            X_seq, y_switch = make_lag_design(y_seq, L)
            Gamma, _ = posterior_glm_hmm_sequence(X_seq, y_switch, beta, A, pi0)
            if Gamma.shape[1] == 0:
                continue
            decoded[g][a] = (y_seq, Gamma)
    return decoded


def occupancy_file(decoded):
    """state3_control.mat for panel h: per animal 100 x the mean probability of state OCC_STATE (s4)."""
    r = {}
    for i, g in enumerate(GROUPS, start=1):
        v = np.full((1000, 1), np.nan)
        for a, (y, G) in decoded[g].items():
            v[a, 0] = 100 * G[OCC_STATE].mean()
        r[f"r{i}_control"] = v
    return r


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
                rows = M.sum(axis=1)
                rows[rows == 0] = 1
                M = M / rows[:, None]
                bias[a, k] = 0.5 * (M[0, 1] + M[1, 1])
        R[f"bias_{g}"] = bias
        R[f"usage_{g}"] = usage
        R[f"n_{g}"] = int(np.sum(np.any(~np.isnan(P[0]), axis=1)))
        R[f"touches_{g}"] = int(np.sum(~np.isnan(P[0])))
    R["global_order"] = np.argsort(np.nanmedian(np.vstack([R[f"bias_{g}"] for g in GROUPS]), axis=0))
    return R


def _report(R):
    """Print the decoded animals and touches."""
    for g in GROUPS:
        print(f"  {g.upper()}: n={R[f'n_{g}']} animals, {R[f'touches_{g}']} decoded touches")


def main(data_dir=DATA, out_dir=HERE, rescore_first=RESCORE):
    """Draw one bias/usage figure per group from the frozen GLM-HMM's state probabilities."""
    STY = gt_init()

    if rescore_first or not os.path.exists(os.path.join(data_dir, "state1_prob_data.mat")):
        print(f"edfig7_g_glmhmm: scoring center_data.mat with the frozen v17 model ({MODEL_FILE})")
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
              "\n  (set GT_RESCORE=1 to rescore center_data.mat with the frozen v17 model)")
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
