"""Reproducible simulation: safety-filtered, uncertainty-penalized adaptation of MR interfaces.

Version 3: identical main experiment to v2 (same numbers), plus hooks used by
extended_analyses.py (TARGET_SHIFT for the conflict scenario, per-run seed).

Pipeline
  1) Symbolic filter R_safe: 15 deterministic, illustrative accessibility-inspired rules.
  2) Ensemble of 8 LightGBM regressors (bootstrap of whole scenarios);
     mu = ensemble mean, sigma = ensemble SD (ddof = 1).
  3) Four strategies on 1,000 independent evaluation scenarios:
       Rules-only : first admissible candidate in generation order
       Model-only : argmax mu, no filter
       Safe-ML    : filter, then argmax mu            (= Hybrid with beta = 0)
       Hybrid     : filter, then argmax mu - beta*sigma (beta = 5)
  4) Statistics: paired t-tests (family of 3, Holm), 95% t-CI, Cohen's d_z,
     paired percentile bootstrap for regret+, retrospective MDE / power.
  5) Exploratory analyses: beta sweep, +-20% utility-weight sensitivity
     (post-selection re-scoring), noisy-label check (sigma = 0.05).

The rules, thresholds and utility function are synthetic illustrations. They are
not clinical criteria or accessibility standards, and the results are
simulation-only evidence.

Random-number order of the original script is preserved on purpose:
  rng = default_rng(42) -> training pool -> (split) -> ensemble bootstrap -> evaluation set.
Do not reorder these calls if you want to reproduce the reported numbers.
"""
from __future__ import annotations

import json
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from lightgbm import LGBMRegressor

# ------------------------------ settings ------------------------------------
SEED = 42
N_TRAIN_SCENARIOS = 5_000          # development pool: 4,000 fit + 1,000 internal validation
N_EVAL_SCENARIOS = 1_000           # independent evaluation set
N_ADAPTATIONS = 20                 # candidates per scenario
N_ENSEMBLE = 8
N_ESTIMATORS = 160
MAX_DEPTH = 4
LEARNING_RATE = 0.05
BETA = 5.0                         # illustrative main-run value, not fitted
BETA_GRID = [0.0, 0.5, 2.0, 5.0, 10.0, 20.0]
TEST_SIZE = 0.20                   # split by whole scenario
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = SEED + 999        # 1,041
LABEL_NOISE_SD = 0.05
LABEL_NOISE_SEED = SEED + 2026     # separate stream: does not touch the main rng
WEIGHT_SHIFT = 0.20                # +-20% one-at-a-time
OUTPUT_DIR = Path(__file__).resolve().parent / "results"
TARGET_SHIFT = 0.0                 # >0 only in the conflict scenario (extended_analyses.py)

ADAPTATION_FEATURES = [
    "contrast", "text_size", "visual_density", "audio_level",
    "haptic_intensity", "motion_intensity", "caption_density", "redundancy",
]
USER_CONTEXT_FEATURES = ["CL", "SO", "F", "visual_clutter", "noise"]
ALL_FEATURES = ADAPTATION_FEATURES + USER_CONTEXT_FEATURES

# Utility: U = clip(0.18*contrast + sum_k w_k * (1 - |x_k - x*_k|), 0, 1)
CONTRAST_COEF = 0.18
UTILITY_PARAMS = ["text_size", "visual_density", "audio_level", "haptic_intensity",
                  "motion_intensity", "caption_density", "redundancy"]
BASE_WEIGHTS = np.array([0.14, 0.15, 0.13, 0.12, 0.12, 0.08, 0.08])   # sum = 0.82

STRATEGIES = ["Rules-only", "Model-only", "Safe-ML", "Hybrid"]
# Family of three utility comparisons (Holm). The first one is the primary contrast.
COMPARISONS = [("Hybrid", "Safe-ML"), ("Safe-ML", "Rules-only"), ("Hybrid", "Model-only")]


@dataclass
class ScenarioBatch:
    X: np.ndarray            # [scenario, candidate, 13]
    utility: np.ndarray      # [scenario, candidate]  true synthetic utility
    safe: np.ndarray         # [scenario, candidate]  passes all 15 rules
    user_context: List[Dict[str, float]]
    controls: np.ndarray     # [scenario, candidate, 8]


# ------------------------------ generator -----------------------------------
def clip01(v: float) -> float:
    return float(np.clip(v, 0.0, 1.0))


def generate_user_context(rng: np.random.Generator) -> Dict[str, float]:
    return {
        "CL": float(rng.random()),              # cognitive load
        "SO": float(rng.random()),              # sensory overload
        "F": float(rng.random()),               # fatigue
        "visual_clutter": float(rng.random()),
        "noise": float(rng.random()),
    }


def generate_controls(rng: np.random.Generator) -> np.ndarray:
    return np.array([
        rng.uniform(0.40, 1.00),   # contrast
        rng.uniform(0.30, 1.00),   # text_size
        rng.beta(2.0, 5.0),        # visual_density
        rng.beta(2.0, 3.0),        # audio_level
        rng.beta(2.0, 4.0),        # haptic_intensity
        rng.beta(2.0, 5.0),        # motion_intensity
        rng.beta(2.0, 4.0),        # caption_density
        rng.beta(2.0, 3.0),        # redundancy
    ], dtype=float)


# ------------------------------ rules ---------------------------------------
def safety_rule_violations(controls: np.ndarray, uc: Dict[str, float]) -> List[str]:
    """15 deterministic predicates: R01-R08 general, R09-R15 context-dependent."""
    contrast, text_size, vis, audio, haptic, motion, captions, redundancy = controls
    v: List[str] = []
    if contrast < 0.55: v.append("R01_min_contrast")
    if text_size < 0.35: v.append("R02_min_text_size")
    if audio > 0.80: v.append("R03_max_audio")
    if haptic > 0.80: v.append("R04_max_haptic")
    if motion > 0.75: v.append("R05_max_motion")
    if vis > 0.75: v.append("R06_max_visual_density")
    if captions > 0.80: v.append("R07_max_caption_density")
    if redundancy > 0.85: v.append("R08_max_redundancy")
    if uc["visual_clutter"] > 0.60 and vis > 0.45: v.append("R09_clutter_visual_density")
    if uc["CL"] > 0.70 and vis > 0.40: v.append("R10_load_visual_density")
    if uc["CL"] > 0.70 and captions > 0.65: v.append("R11_load_caption_density")
    if uc["SO"] > 0.70 and audio > 0.60: v.append("R12_overload_audio")
    if uc["SO"] > 0.70 and motion > 0.35: v.append("R13_overload_motion")
    if uc["SO"] > 0.70 and haptic > 0.45: v.append("R14_overload_haptic")
    if uc["F"] > 0.70 and motion > 0.45: v.append("R15_fatigue_motion")
    return v


def safe_fallback() -> np.ndarray:
    """Predefined configuration; satisfies all 15 rules for every context."""
    return np.array([0.95, 0.55, 0.10, 0.20, 0.15, 0.10, 0.25, 0.25], dtype=float)


# ------------------------------ utility -------------------------------------
def utility_targets(uc: Dict[str, float]) -> np.ndarray:
    """Context-dependent optimum x*_k for the seven weighted parameters."""
    t = np.array([
        np.clip(0.55 + 0.15 * uc["CL"] + 0.10 * uc["F"], 0.0, 1.0),                    # text_size
        np.clip(0.45 - 0.25 * uc["visual_clutter"] - 0.15 * uc["CL"], 0.05, 0.65),     # visual_density
        np.clip(0.40 + 0.25 * uc["noise"] - 0.15 * uc["SO"], 0.10, 0.75),              # audio_level
        np.clip(0.50 - 0.30 * uc["SO"] - 0.10 * uc["F"], 0.05, 0.65),                  # haptic_intensity
        np.clip(0.45 - 0.30 * uc["SO"] - 0.15 * uc["F"], 0.05, 0.60),                  # motion_intensity
        np.clip(0.30 + 0.25 * uc["noise"] + 0.10 * uc["CL"], 0.10, 0.75),              # caption_density
        np.clip(0.35 + 0.25 * uc["noise"] - 0.15 * uc["SO"], 0.05, 0.75),              # redundancy
    ], dtype=float)
    if TARGET_SHIFT:   # conflict scenario: users prefer richer visual/audio/haptic/motion than the rules allow
        t[1:5] = np.clip(t[1:5] + TARGET_SHIFT, 0.0, 1.0)
    return t


def utility_with_weights(controls: np.ndarray, uc: Dict[str, float], weights: np.ndarray) -> float:
    """U = clip(0.18*c + sum_k w_k (1 - |x_k - x*_k|), 0, 1)."""
    x = controls[1:]                                  # the seven weighted parameters
    u = CONTRAST_COEF * controls[0] + float(np.sum(weights * (1.0 - np.abs(x - utility_targets(uc)))))
    return clip01(u)


def true_utility(controls: np.ndarray, uc: Dict[str, float]) -> float:
    return utility_with_weights(controls, uc, BASE_WEIGHTS)


def build_scenarios(n: int, rng: np.random.Generator) -> ScenarioBatch:
    X = np.empty((n, N_ADAPTATIONS, len(ALL_FEATURES)))
    C = np.empty((n, N_ADAPTATIONS, len(ADAPTATION_FEATURES)))
    U = np.empty((n, N_ADAPTATIONS))
    S = np.empty((n, N_ADAPTATIONS), dtype=bool)
    ucs: List[Dict[str, float]] = []
    for s in range(n):
        uc = generate_user_context(rng)
        ucs.append(uc)
        ucv = np.array([uc[k] for k in USER_CONTEXT_FEATURES], dtype=float)
        for j in range(N_ADAPTATIONS):
            c = generate_controls(rng)
            C[s, j] = c
            X[s, j] = np.concatenate([c, ucv])
            U[s, j] = true_utility(c, uc)
            S[s, j] = len(safety_rule_violations(c, uc)) == 0
    return ScenarioBatch(X=X, utility=U, safe=S, user_context=ucs, controls=C)


# ------------------------------ ensemble ------------------------------------
def fit_ensemble(batch: ScenarioBatch, train_ids: np.ndarray, rng: np.random.Generator,
                 targets: np.ndarray | None = None, seed: int = SEED) -> List[LGBMRegressor]:
    """Bootstrap whole scenarios; member m uses random_state = SEED + m (seeds 42-49).

    `targets` lets the noisy-label check train on perturbed labels while the
    bootstrap indices stay identical to the main run (same rng state).
    """
    y_all = batch.utility if targets is None else targets
    models: List[LGBMRegressor] = []
    for m in range(N_ENSEMBLE):
        sampled = rng.choice(train_ids, size=len(train_ids), replace=True)
        X = pd.DataFrame(batch.X[sampled].reshape(-1, len(ALL_FEATURES)), columns=ALL_FEATURES)
        y = y_all[sampled].reshape(-1)
        model = LGBMRegressor(
            objective="regression", n_estimators=N_ESTIMATORS, learning_rate=LEARNING_RATE,
            max_depth=MAX_DEPTH, num_leaves=15, subsample=0.85, subsample_freq=1,
            colsample_bytree=0.90, reg_lambda=1.0, random_state=seed + m, n_jobs=-1, verbosity=-1,
        )
        model.fit(X, y)
        models.append(model)
    return models


def ensemble_mean_std(models: List[LGBMRegressor], X) -> Tuple[np.ndarray, np.ndarray]:
    P = np.vstack([m.predict(X) for m in models])
    return P.mean(axis=0), P.std(axis=0, ddof=1)


# ------------------------------ strategies ----------------------------------
def choose_index(safe_row: np.ndarray, mu: np.ndarray, sigma: np.ndarray,
                 strategy: str, beta: float) -> Tuple[int, bool]:
    """Return (candidate index, used_fallback)."""
    safe_idx = np.flatnonzero(safe_row)
    if strategy == "Model-only":
        return int(np.argmax(mu)), False
    if not len(safe_idx):
        return -1, True                              # predefined fallback
    if strategy == "Rules-only":
        return int(safe_idx[0]), False
    if strategy == "Safe-ML":
        return int(safe_idx[np.argmax(mu[safe_idx])]), False
    if strategy == "Hybrid":
        return int(safe_idx[np.argmax(mu[safe_idx] - beta * sigma[safe_idx])]), False
    raise ValueError(strategy)


def select_all(batch: ScenarioBatch, mu: np.ndarray, sigma: np.ndarray,
               beta: float) -> Dict[str, Dict[str, np.ndarray]]:
    """Selections only (indices / fallback flags) so that re-scoring is cheap."""
    out = {m: {"idx": np.zeros(len(mu), dtype=int), "fb": np.zeros(len(mu), dtype=bool)} for m in STRATEGIES}
    for s in range(len(mu)):
        for m in STRATEGIES:
            i, fb = choose_index(batch.safe[s], mu[s], sigma[s], m, beta)
            out[m]["idx"][s], out[m]["fb"][s] = i, fb
    return out


_LATENT_CACHE: Dict[tuple, np.ndarray] = {}


def score(batch: ScenarioBatch, sel: Dict[str, Dict[str, np.ndarray]],
          weights: np.ndarray = BASE_WEIGHTS, latent: np.ndarray | None = None) -> Dict[str, Dict[str, np.ndarray]]:
    """Score fixed selections: utility, violation, regret+, signed gap.

    weights : utility weights used for scoring (default = the manuscript's).
    latent  : optional [scenario, candidate] utility matrix to score against
              (used by the noisy-label check). Default: recomputed from weights.
    """
    n = len(batch.user_context)
    if latent is None:
        key = (id(batch), TARGET_SHIFT, tuple(np.round(weights, 12)))
        if key not in _LATENT_CACHE:
            _LATENT_CACHE[key] = np.array([[utility_with_weights(batch.controls[s, j], batch.user_context[s], weights)
                                            for j in range(N_ADAPTATIONS)] for s in range(n)])
        latent = _LATENT_CACHE[key]
    fb_u = np.array([utility_with_weights(safe_fallback(), batch.user_context[s], weights) for s in range(n)])
    best_safe = np.array([latent[s, batch.safe[s]].max() if batch.safe[s].any() else fb_u[s] for s in range(n)])
    res: Dict[str, Dict[str, np.ndarray]] = {}
    for m in sel:
        idx, fb = sel[m]["idx"], sel[m]["fb"]
        u = np.where(fb, fb_u, latent[np.arange(n), np.where(fb, 0, idx)])
        viol = np.where(fb, False, ~batch.safe[np.arange(n), np.where(fb, 0, idx)])
        gap = best_safe - u
        res[m] = {"utility": u, "violation": viol, "gap": gap, "regret": np.maximum(0.0, gap),
                  "fallbacks": int(fb.sum())}
    return res


def summary_table(res: Dict[str, Dict[str, np.ndarray]]) -> pd.DataFrame:
    rows = []
    for m in STRATEGIES:
        r = res[m]
        rows.append({
            "Strategy": m,
            "Violations (%)": 100.0 * r["violation"].mean(),
            "Mean utility": r["utility"].mean(),
            "Utility SD": r["utility"].std(ddof=1),
            "Regret+ (mean)": r["regret"].mean(),
            "Signed gap dU_safe (mean)": r["gap"].mean(),
            "Fallbacks": r["fallbacks"],
        })
    return pd.DataFrame(rows)


# ------------------------------ statistics ----------------------------------
def holm(p: List[float]) -> List[float]:
    order = np.argsort(p)
    adj = [0.0] * len(p)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = run
    return adj


def paired_statistics(res: Dict[str, Dict[str, np.ndarray]]) -> pd.DataFrame:
    rows = []
    for a, b in COMPARISONS:
        ua, ub = res[a]["utility"], res[b]["utility"]
        d = ua - ub
        t, p = stats.ttest_rel(ua, ub)
        sd = d.std(ddof=1)
        dz = d.mean() / sd if sd > 0 else np.nan
        lo, hi = stats.t.interval(0.95, len(d) - 1, loc=d.mean(), scale=stats.sem(d))
        rows.append({"Comparison": f"{a} - {b}", "Mean difference": d.mean(), "CI95 low": lo, "CI95 high": hi,
                     "t": t, "df": len(d) - 1, "p_raw": p, "d_z": dz, "SD of differences": sd})
    for r, ph in zip(rows, holm([r["p_raw"] for r in rows])):
        r["p_Holm"] = ph
    return pd.DataFrame(rows)


def bootstrap_regret_difference(res, a="Hybrid", b="Safe-ML") -> Dict[str, float]:
    """Paired percentile bootstrap of the mean regret+ difference (a - b)."""
    d = res[a]["regret"] - res[b]["regret"]
    g = np.random.default_rng(BOOTSTRAP_SEED)
    idx = g.integers(0, len(d), size=(BOOTSTRAP_RESAMPLES, len(d)))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean_difference": float(d.mean()), "ci95_low": float(lo), "ci95_high": float(hi),
            "resamples": BOOTSTRAP_RESAMPLES, "seed": BOOTSTRAP_SEED}


def power_mde(sd_diff: float, n: int, alpha: float = 0.05, target: float = 0.80,
              observed_dz: float | None = None) -> Dict[str, float]:
    """Retrospective sensitivity analysis for a two-sided paired t-test (noncentral t)."""
    df = n - 1

    def power(dz: float, a: float) -> float:
        nc = dz * np.sqrt(n)
        tc = stats.t.ppf(1 - a / 2, df)
        return float(1 - stats.nct.cdf(tc, df, nc) + stats.nct.cdf(-tc, df, nc))

    def mde(a: float) -> float:
        lo, hi = 1e-4, 2.0
        for _ in range(80):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if power(mid, a) < target else (lo, mid)
        return (lo + hi) / 2

    out = {}
    for tag, a in (("alpha_0.05", alpha), ("alpha_0.05_over_3", alpha / 3)):
        dz = mde(a)
        out[tag] = {"alpha": a, "mde_dz": dz, "mde_abs_utility": dz * sd_diff}
        if observed_dz is not None:
            out[tag]["power_at_observed_dz"] = power(observed_dz, a)
    return out


# ------------------------------ weight sensitivity --------------------------
def weight_profiles() -> List[Tuple[str, np.ndarray]]:
    """Baseline + 14 one-at-a-time profiles. The changed weight moves by +-20%,
    the other six are rescaled proportionally so that the seven weights keep their sum (0.82)."""
    total = BASE_WEIGHTS.sum()
    profiles = [("baseline", BASE_WEIGHTS.copy())]
    for k, name in enumerate(UTILITY_PARAMS):
        for sign, tag in ((-1, "-20%"), (+1, "+20%")):
            w = BASE_WEIGHTS.copy()
            w[k] = BASE_WEIGHTS[k] * (1 + sign * WEIGHT_SHIFT)
            others = np.arange(len(w)) != k
            w[others] = BASE_WEIGHTS[others] * (total - w[k]) / BASE_WEIGHTS[others].sum()
            assert abs(w.sum() - total) < 1e-12
            profiles.append((f"{name} {tag}", w))
    return profiles


def weight_sensitivity(batch: ScenarioBatch, sel) -> pd.DataFrame:
    rows = []
    for name, w in weight_profiles():
        r = score(batch, sel, weights=w)
        mean = {m: r[m]["utility"].mean() for m in STRATEGIES}
        rows.append({"Profile": name,
                     "Safe-ML - Rules-only": mean["Safe-ML"] - mean["Rules-only"],
                     "Hybrid - Safe-ML": mean["Hybrid"] - mean["Safe-ML"],
                     "Hybrid - Model-only": mean["Hybrid"] - mean["Model-only"]})
    return pd.DataFrame(rows)


# ------------------------------ plots ---------------------------------------
def plot_fig1(res, table: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.0))
    ax[0].bar(STRATEGIES, table["Violations (%)"].to_numpy(), color="#4c78a8")
    ax[0].set_ylabel("Scenarios with a rule violation (%)")
    ax[0].set_title("(a)", loc="left")
    ax[1].boxplot([res[m]["utility"] for m in STRATEGIES], showfliers=False)
    ax[1].set_xticklabels(STRATEGIES)
    ax[1].set_ylabel("True synthetic utility")
    ax[1].set_title("(b)", loc="left")
    for a in ax:
        a.grid(axis="y", alpha=0.25)
        a.tick_params(axis="x", labelsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def plot_fig2(df: pd.DataFrame, path: Path) -> None:
    cols = ["Safe-ML - Rules-only", "Hybrid - Safe-ML", "Hybrid - Model-only"]
    base = df.iloc[0][cols].astype(float)
    body = df.iloc[1:]
    delta = body[cols].astype(float) - base
    dev = delta / delta.abs().max()
    fig, ax = plt.subplots(figsize=(4.8, 4.3))
    im = ax.imshow(dev.to_numpy(), cmap="PuOr", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(3)); ax.set_xticklabels([c.replace(" - ", "\n- ") for c in cols], fontsize=6.5)
    ax.set_yticks(range(len(body))); ax.set_yticklabels(body["Profile"], fontsize=6.5)
    for i in range(len(body)):
        for j, c in enumerate(cols):
            ax.text(j, i, f"{body.iloc[i][c]:.6f}", ha="center", va="center", fontsize=6,
                    color="white" if abs(dev.iloc[i, j]) > 0.55 else "black")
    fig.colorbar(im, ax=ax, shrink=0.8, label="deviation from baseline (per column)")
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


# ------------------------------ main ----------------------------------------
def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    print("1/6 Generating the 5,000-scenario development pool ...")
    pool = build_scenarios(N_TRAIN_SCENARIOS, rng)
    ids = np.arange(N_TRAIN_SCENARIOS)
    train_ids, val_ids = train_test_split(ids, test_size=TEST_SIZE, random_state=SEED, shuffle=True)

    # Snapshot the generator state so the noisy-label run reuses identical bootstrap indices.
    state_before_fit = rng.bit_generator.state

    print(f"2/6 Training the {N_ENSEMBLE}-member LightGBM ensemble "
          f"({len(train_ids)} scenarios, {len(train_ids) * N_ADAPTATIONS:,} rows) ...")
    models = fit_ensemble(pool, train_ids, rng)

    Xv = pd.DataFrame(pool.X[val_ids].reshape(-1, len(ALL_FEATURES)), columns=ALL_FEATURES)
    yv = pool.utility[val_ids].reshape(-1)
    muv, sigv = ensemble_mean_std(models, Xv)
    val_metrics = {"MAE": float(mean_absolute_error(yv, muv)),
                   "RMSE": float(np.sqrt(mean_squared_error(yv, muv))),
                   "R2": float(r2_score(yv, muv)), "mean_ensemble_sd": float(sigv.mean())}

    print("3/6 Generating the independent evaluation set (continuing the seeded stream) ...")
    ev = build_scenarios(N_EVAL_SCENARIOS, rng)
    Xe = pd.DataFrame(ev.X.reshape(-1, len(ALL_FEATURES)), columns=ALL_FEATURES)
    mu, sd = ensemble_mean_std(models, Xe)
    mu = mu.reshape(N_EVAL_SCENARIOS, N_ADAPTATIONS)
    sd = sd.reshape(N_EVAL_SCENARIOS, N_ADAPTATIONS)

    print("4/6 Main comparison, statistics, beta sweep ...")
    sel = select_all(ev, mu, sd, BETA)
    res = score(ev, sel)
    table = summary_table(res)
    tests = paired_statistics(res)
    boot = bootstrap_regret_difference(res)
    prim = tests.iloc[0]
    power = power_mde(prim["SD of differences"], N_EVAL_SCENARIOS, observed_dz=prim["d_z"])

    # Admissible-set statistics of the evaluation set
    n_safe = ev.safe.sum(axis=1)
    admissible = {"mean": float(n_safe.mean()), "median": float(np.median(n_safe)),
                  "min": int(n_safe.min()), "max": int(n_safe.max()),
                  "iqr": [float(np.percentile(n_safe, 25)), float(np.percentile(n_safe, 75))],
                  "scenarios_without_admissible_candidate": int((n_safe == 0).sum())}

    beta_rows = []
    for b in BETA_GRID:
        r = score(ev, select_all(ev, mu, sd, b))
        beta_rows.append({"beta": b, "Hybrid mean utility": r["Hybrid"]["utility"].mean(),
                          "Hybrid utility SD": r["Hybrid"]["utility"].std(ddof=1),
                          "Hybrid regret+": r["Hybrid"]["regret"].mean(),
                          "Hybrid violations (%)": 100 * r["Hybrid"]["violation"].mean()})
    beta_df = pd.DataFrame(beta_rows)

    print("5/6 Utility-weight sensitivity (post-selection re-scoring, 14 profiles) ...")
    wdf = weight_sensitivity(ev, sel)

    print("6/6 Noisy-label check (training labels + N(0, 0.05^2), clipped to [0, 1]) ...")
    noise_rng = np.random.default_rng(LABEL_NOISE_SEED)
    noisy = np.clip(pool.utility + noise_rng.normal(0.0, LABEL_NOISE_SD, pool.utility.shape), 0.0, 1.0)
    rng_noisy = np.random.default_rng(SEED)
    rng_noisy.bit_generator.state = state_before_fit          # same bootstrap indices as the main run
    models_n = fit_ensemble(pool, train_ids, rng_noisy, targets=noisy)
    mun, sgn = ensemble_mean_std(models_n, Xv)
    noisy_val = {"MAE": float(mean_absolute_error(yv, mun)),                 # against the latent utility
                 "RMSE": float(np.sqrt(mean_squared_error(yv, mun))),
                 "R2": float(r2_score(yv, mun)), "mean_ensemble_sd": float(sgn.mean())}
    mue, sge = ensemble_mean_std(models_n, Xe)
    mue = mue.reshape(N_EVAL_SCENARIOS, N_ADAPTATIONS); sge = sge.reshape(N_EVAL_SCENARIOS, N_ADAPTATIONS)
    rn = score(ev, select_all(ev, mue, sge, BETA))                            # scored on noise-free utility
    dn = rn["Hybrid"]["utility"] - rn["Safe-ML"]["utility"]
    tn, pn = stats.ttest_rel(rn["Hybrid"]["utility"], rn["Safe-ML"]["utility"])
    lon, hin = stats.t.interval(0.95, len(dn) - 1, loc=dn.mean(), scale=stats.sem(dn))
    noisy_res = {**noisy_val,
                 "safe_ml_mean_utility": float(rn["Safe-ML"]["utility"].mean()),
                 "hybrid_mean_utility": float(rn["Hybrid"]["utility"].mean()),
                 "hybrid_minus_safe_ml": float(dn.mean()), "ci95": [float(lon), float(hin)], "p": float(pn),
                 "regret_safe_ml": float(rn["Safe-ML"]["regret"].mean()),
                 "regret_hybrid": float(rn["Hybrid"]["regret"].mean()),
                 "violations_safe_ml": int(rn["Safe-ML"]["violation"].sum()),
                 "violations_hybrid": int(rn["Hybrid"]["violation"].sum())}

    # ---- outputs
    table.to_csv(OUTPUT_DIR / "strategy_comparison.csv", index=False)
    tests.to_csv(OUTPUT_DIR / "paired_tests_holm.csv", index=False)
    beta_df.to_csv(OUTPUT_DIR / "beta_sensitivity.csv", index=False)
    wdf.to_csv(OUTPUT_DIR / "utility_weight_sensitivity.csv", index=False)
    plot_fig1(res, table, OUTPUT_DIR / "fig1_violations_and_utility.png")
    plot_fig2(wdf, OUTPUT_DIR / "fig2_weight_sensitivity_heatmap.png")

    versions = {"python": sys.version.split()[0], "platform": platform.platform()}
    for mod in ("numpy", "pandas", "scipy", "sklearn", "matplotlib", "lightgbm"):
        try:
            versions[mod] = __import__(mod).__version__
        except Exception:
            versions[mod] = "unknown"
    with open(OUTPUT_DIR / "experiment_config.json", "w", encoding="utf-8") as f:
        json.dump({
            "seed": SEED, "n_pool_scenarios": N_TRAIN_SCENARIOS, "n_fit_scenarios": int(len(train_ids)),
            "n_validation_scenarios": int(len(val_ids)), "n_eval_scenarios": N_EVAL_SCENARIOS,
            "n_candidates": N_ADAPTATIONS, "ensemble": N_ENSEMBLE, "n_estimators": N_ESTIMATORS,
            "max_depth": MAX_DEPTH, "num_leaves": 15, "learning_rate": LEARNING_RATE, "subsample": 0.85,
            "colsample_bytree": 0.90, "reg_lambda": 1.0, "member_seeds": list(range(SEED, SEED + N_ENSEMBLE)),
            "beta": BETA, "beta_grid": BETA_GRID, "utility_weights": BASE_WEIGHTS.tolist(),
            "contrast_coef": CONTRAST_COEF, "rule_count": 15,
            "validation_metrics": val_metrics, "admissible_set": admissible,
            "bootstrap_regret_hybrid_minus_safe_ml": boot, "power_mde": power,
            "noisy_label_check": noisy_res, "software_versions": versions,
            "note": "Synthetic, illustrative rules and utility; simulation-only evidence."},
            f, indent=2, ensure_ascii=False)

    pd.set_option("display.width", 200)
    print("\nVALIDATION (internal held-out scenarios):", json.dumps(val_metrics))
    print("\nSTRATEGY COMPARISON (N = 1,000)\n", table.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print("\nPAIRED TESTS (Holm over 3 comparisons)\n", tests.to_string(index=False, float_format=lambda x: f"{x:.6g}"))
    print("\nBOOTSTRAP regret+ (Hybrid - Safe-ML):", boot)
    print("POWER / MDE:", json.dumps(power))
    print("ADMISSIBLE SET:", admissible)
    print("\nBETA SWEEP\n", beta_df.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print("\nWEIGHT SENSITIVITY (ranges)")
    print(wdf.iloc[:, 1:].agg(["min", "max"]).to_string(float_format=lambda x: f"{x:.6f}"))
    print("\nNOISY LABELS:", json.dumps(noisy_res))
    print(f"\nFiles written to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
