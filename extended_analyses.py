"""Extended analyses requested in peer review (synthetic, simulation-only).

Run:  python extended_analyses.py --seeds 10 --out results_ext
      python extended_analyses.py --seeds 10 --start 0 --stop 5 ...   (chunks, then --aggregate)

For every seed (42, 43, ...) the whole pipeline is regenerated: development pool,
split, 8-member LightGBM ensemble, independent evaluation set. Per seed it reports

  * strategies: Rules-only, Random-admissible (exact expectation), Heuristic,
    Model-only, Safe-ML, Hybrid (beta = 5), Hybrid-min (worst ensemble member),
    Oracle-admissible (argmax of the known utility inside the filter);
  * the beta sweep;
  * sensitivity of the R_safe thresholds (joint tightening / loosening of limits and
    of trigger thresholds, plus 30 random +-20% perturbations of all 22 thresholds);
  * label noise at several levels;
  * the same set for a 'conflict' scenario (utility targets of visual density, audio,
    haptic and motion shifted by +0.25, i.e. users prefer richer output than the rules allow);
  * inference timing of the ensemble on the machine that runs the script.

Seed 42 / neutral scenario reproduces hybrid_mr_experiment_v3.py exactly (checked by --check).
"""
from __future__ import annotations
import argparse, json, time, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
import hybrid_mr_experiment_v3 as H

TH_NAMES = (["R01_contrast_min", "R02_text_min", "R03_audio_max", "R04_haptic_max", "R05_motion_max",
             "R06_visual_max", "R07_caption_max", "R08_redundancy_max", "R09_lim", "R10_lim", "R11_lim",
             "R12_lim", "R13_lim", "R14_lim", "R15_lim"] +
            ["T09_clutter", "T10_CL", "T11_CL", "T12_SO", "T13_SO", "T14_SO", "T15_F"])
TH0 = np.array([0.55, 0.35, 0.80, 0.80, 0.75, 0.75, 0.80, 0.85, 0.45, 0.40, 0.65, 0.60, 0.35, 0.45, 0.45,
                0.60, 0.70, 0.70, 0.70, 0.70, 0.70, 0.70])
LOWER = {0, 1}                           # lower-bound rules (R01, R02); all other limits are upper bounds
NOISE_LEVELS = [0.025, 0.05, 0.10]
CONFLICT_SHIFT = 0.25
LABELS = ["Rules-only", "Random-admissible", "Heuristic", "Model-only", "Safe-ML", "Hybrid", "Hybrid-min",
          "Oracle-admissible"]


def rules_mask(controls: np.ndarray, uc: np.ndarray, th: np.ndarray = TH0) -> np.ndarray:
    """Vectorised R_safe with adjustable thresholds. controls [n,k,8]; uc [n,5] = CL,SO,F,clutter,noise."""
    c, tx, v, a, h, m, cp, r = [controls[..., i] for i in range(8)]
    CL, SO, F, Vc = [uc[:, i][:, None] for i in range(4)]
    viol = ((c < th[0]) | (tx < th[1]) | (a > th[2]) | (h > th[3]) | (m > th[4]) | (v > th[5]) | (cp > th[6]) |
            (r > th[7]) |
            ((Vc > th[15]) & (v > th[8])) | ((CL > th[16]) & (v > th[9])) | ((CL > th[17]) & (cp > th[10])) |
            ((SO > th[18]) & (a > th[11])) | ((SO > th[19]) & (m > th[12])) | ((SO > th[20]) & (h > th[13])) |
            ((F > th[21]) & (m > th[14])))
    return ~viol


def scaled(limit_shift: float = 0.0, trigger_shift: float = 0.0) -> np.ndarray:
    """limit_shift > 0 tightens every limit (lower bounds up, upper bounds down) by that fraction;
    trigger_shift > 0 makes every context trigger fire earlier (threshold * (1 - shift))."""
    th = TH0.copy()
    for i in range(15):
        th[i] *= (1 + limit_shift) if i in LOWER else (1 - limit_shift)
    th[15:] *= (1 - trigger_shift)
    return th


def heuristic_scores(ev: H.ScenarioBatch, uc: np.ndarray) -> np.ndarray:
    """Hand-written rule of thumb that does not use the utility formula: prefer high contrast and
    parameters close to a generic moderate level that shrinks with the overall load."""
    load = uc[:, :4].mean(axis=1)[:, None]
    g = 0.5 * (1.0 - 0.5 * load)                                   # generic target in [0.25, 0.5]
    x = ev.controls[..., 1:]                                       # seven weighted parameters
    return ev.controls[..., 0] - np.abs(x - g[..., None]).sum(axis=-1)


def evaluate(ev, uc, mu, sd, P, safe, fb_u, beta=H.BETA):
    """Vectorised version of the four main strategies plus the extra baselines."""
    n, k = mu.shape
    ar = np.arange(n)
    U = ev.utility
    any_safe = safe.any(axis=1)
    neg = -np.inf

    def pick(score):
        return np.argmax(np.where(safe, score, neg), axis=1)

    idx = {"Rules-only": np.argmax(safe, axis=1),
           "Heuristic": pick(heuristic_scores(ev, uc)),
           "Model-only": np.argmax(mu, axis=1),
           "Safe-ML": pick(mu),
           "Hybrid": pick(mu - beta * sd),
           "Hybrid-min": pick(P.min(axis=0).reshape(n, k)),
           "Oracle-admissible": pick(U)}
    best_safe = np.where(any_safe, np.where(safe, U, neg).max(axis=1), fb_u)
    out = {}
    for m, i in idx.items():
        fb = (~any_safe) & (m != "Model-only")
        u = np.where(fb, fb_u, U[ar, i])
        viol = np.where(fb, False, ~safe[ar, i])
        out[m] = {"utility": u, "violation": viol, "regret": np.maximum(0.0, best_safe - u)}
    rnd = np.where(any_safe, (U * safe).sum(axis=1) / np.maximum(safe.sum(axis=1), 1), fb_u)
    out["Random-admissible"] = {"utility": rnd, "violation": np.zeros(n, bool), "regret": np.maximum(0.0, best_safe - rnd)}
    return out


def paired(a, b):
    d = a - b
    t, p = stats.ttest_rel(a, b)
    return {"diff": float(d.mean()), "p": float(p), "dz": float(d.mean() / d.std(ddof=1)) if d.std(ddof=1) > 0 else 0.0}


KEY = [("Hybrid", "Safe-ML"), ("Safe-ML", "Rules-only"), ("Hybrid", "Model-only"), ("Safe-ML", "Random-admissible"),
       ("Safe-ML", "Heuristic"), ("Hybrid-min", "Safe-ML"), ("Oracle-admissible", "Safe-ML")]


def summarise(res):
    s = {m: {"utility": float(res[m]["utility"].mean()), "violation_pct": float(100 * res[m]["violation"].mean()),
             "regret": float(res[m]["regret"].mean())} for m in LABELS}
    s["tests"] = {f"{a} - {b}": paired(res[a]["utility"], res[b]["utility"]) for a, b in KEY}
    return s


def run_one(seed: int, shift: float, with_extras: bool = True, verbose: bool = True):
    H.TARGET_SHIFT = shift
    H._LATENT_CACHE.clear()
    t0 = time.time()
    rng = np.random.default_rng(seed)
    pool = H.build_scenarios(H.N_TRAIN_SCENARIOS, rng)
    ids = np.arange(H.N_TRAIN_SCENARIOS)
    tr, va = train_test_split(ids, test_size=H.TEST_SIZE, random_state=seed, shuffle=True)
    state = rng.bit_generator.state
    models = H.fit_ensemble(pool, tr, rng, seed=seed)
    ev = H.build_scenarios(H.N_EVAL_SCENARIOS, rng)
    n, k = H.N_EVAL_SCENARIOS, H.N_ADAPTATIONS
    Xe = pd.DataFrame(ev.X.reshape(-1, len(H.ALL_FEATURES)), columns=H.ALL_FEATURES)
    P = np.vstack([m.predict(Xe) for m in models])
    mu, sd = P.mean(0).reshape(n, k), P.std(0, ddof=1).reshape(n, k)
    uc = ev.X[:, 0, 8:13]
    fb_u = np.array([H.utility_with_weights(H.safe_fallback(), ev.user_context[s], H.BASE_WEIGHTS) for s in range(n)])
    Xv = pd.DataFrame(pool.X[va].reshape(-1, len(H.ALL_FEATURES)), columns=H.ALL_FEATURES)
    yv = pool.utility[va].reshape(-1)
    pv = np.vstack([m.predict(Xv) for m in models])
    out = {"seed": seed, "shift": shift, "val_mae": float(mean_absolute_error(yv, pv.mean(0))),
           "mean_ensemble_sd": float(pv.std(0, ddof=1).mean())}
    assert np.array_equal(rules_mask(ev.controls, uc), ev.safe), "vectorised rules differ from the reference rules"
    base = evaluate(ev, uc, mu, sd, P, ev.safe, fb_u)
    out["main"] = summarise(base)
    out["admissible_mean"] = float(ev.safe.sum(1).mean())
    # share of scenarios in which the unfiltered choice is already admissible
    out["model_only_admissible_pct"] = float(100 - out["main"]["Model-only"]["violation_pct"])
    # beta sweep
    out["beta"] = {}
    for b in H.BETA_GRID:
        r = evaluate(ev, uc, mu, sd, P, ev.safe, fb_u, beta=b)["Hybrid"]
        out["beta"][str(b)] = float(r["utility"].mean())
    if with_extras:
        # R_safe threshold sensitivity (the ensemble stays fixed; only the filter changes)
        variants = [("limits tightened 20%", scaled(0.2, 0)), ("limits tightened 10%", scaled(0.1, 0)),
                    ("limits loosened 10%", scaled(-0.1, 0)), ("limits loosened 20%", scaled(-0.2, 0)),
                    ("triggers earlier 20%", scaled(0, 0.2)), ("triggers earlier 10%", scaled(0, 0.1)),
                    ("triggers later 10%", scaled(0, -0.1)), ("triggers later 20%", scaled(0, -0.2))]
        vr = np.random.default_rng(seed + 7000)
        for j in range(30):
            variants.append((f"random{j:02d}", TH0 * vr.uniform(0.8, 1.2, size=len(TH0))))
        out["thresholds"] = {}
        for name, th in variants:
            sf = rules_mask(ev.controls, uc, th)
            r = evaluate(ev, uc, mu, sd, P, sf, fb_u)
            d = summarise(r)
            d["empty_admissible"] = int((~sf.any(1)).sum()); d["admissible_mean"] = float(sf.sum(1).mean())
            out["thresholds"][name] = d
        # label noise
        z = np.random.default_rng(seed + 2026).normal(0.0, 1.0, pool.utility.shape)
        out["noise"] = {}
        for sg in NOISE_LEVELS:
            rn = np.random.default_rng(seed); rn.bit_generator.state = state
            noisy = np.clip(pool.utility + sg * z, 0, 1)
            mods = H.fit_ensemble(pool, tr, rn, targets=noisy, seed=seed)
            Pn = np.vstack([m.predict(Xe) for m in mods])
            mun, sdn = Pn.mean(0).reshape(n, k), Pn.std(0, ddof=1).reshape(n, k)
            r = evaluate(ev, uc, mun, sdn, Pn, ev.safe, fb_u)
            out["noise"][str(sg)] = {"hybrid_minus_safeml": paired(r["Hybrid"]["utility"], r["Safe-ML"]["utility"]),
                                      "safeml_utility": float(r["Safe-ML"]["utility"].mean()),
                                      "mean_ensemble_sd": float(Pn.std(0, ddof=1).mean()),
                                      "val_mae": float(mean_absolute_error(yv, np.vstack([m.predict(Xv) for m in mods]).mean(0)))}
    if verbose:
        print(f"seed {seed} shift {shift}: {time.time()-t0:.0f}s  Hybrid-SafeML "
              f"{out['main']['tests']['Hybrid - Safe-ML']['diff']:.6f}", flush=True)
    return out, (models, ev, uc)


def timing(models, ev, uc, reps=2000):
    """Inference time for one decision (20 candidates) with the 8-member ensemble, single thread."""
    X1 = np.ascontiguousarray(ev.X[0])                       # [20, 13]
    for m in models: m.booster_.predict(X1, num_threads=1)    # warm-up
    t = []
    for r in range(reps):
        t0 = time.perf_counter()
        P = np.vstack([m.booster_.predict(X1, num_threads=1) for m in models])
        mu, sd = P.mean(0), P.std(0, ddof=1)
        safe = rules_mask(ev.controls[:1], uc[:1])[0]
        _ = np.argmax(np.where(safe, mu - 5 * sd, -np.inf))
        t.append(time.perf_counter() - t0)
    t = np.array(t) * 1e3
    nodes = sum(m.booster_.num_trees() for m in models)
    return {"ms_per_decision_median": float(np.median(t)), "ms_p95": float(np.percentile(t, 95)),
            "total_trees": int(nodes), "reps": reps, "note": "this machine, single thread, LightGBM predict + 15 rules + argmax; not a wearable device"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10); ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int, default=None); ap.add_argument("--out", default="results_ext")
    ap.add_argument("--aggregate", action="store_true"); ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(exist_ok=True, parents=True)
    if a.check:                      # seed 42 must match hybrid_mr_experiment_v3.py
        o, (models, ev, uc) = run_one(H.SEED, 0.0, with_extras=False)
        print(json.dumps(o["main"], indent=1)); return
    if a.aggregate:
        aggregate(out, a.seeds); return
    stop = a.stop if a.stop is not None else a.seeds
    for i in range(a.start, stop):
        seed = H.SEED + i
        for shift, tag in ((0.0, "neutral"), (CONFLICT_SHIFT, "conflict")):
            f = out / f"run_{tag}_{seed}.json"
            if f.exists(): continue
            o, (models, ev, uc) = run_one(seed, shift, with_extras=True)
            if seed == H.SEED and shift == 0.0:
                o["timing"] = timing(models, ev, uc)
            f.write_text(json.dumps(o))


def aggregate(out: Path, nseeds: int):
    rows = []
    for tag in ("neutral", "conflict"):
        runs = [json.loads((out / f"run_{tag}_{H.SEED+i}.json").read_text()) for i in range(nseeds)]
        # strategies
        for m in LABELS:
            u = np.array([r["main"][m]["utility"] for r in runs]); v = np.array([r["main"][m]["violation_pct"] for r in runs])
            rg = np.array([r["main"][m]["regret"] for r in runs])
            rows.append({"scenario": tag, "kind": "strategy", "name": m, "util_mean": u.mean(), "util_sd_over_seeds": u.std(ddof=1),
                         "util_min": u.min(), "util_max": u.max(), "violation_pct_mean": v.mean(), "regret_mean": rg.mean()})
        for key in runs[0]["main"]["tests"]:
            d = np.array([r["main"]["tests"][key]["diff"] for r in runs]); p = np.array([r["main"]["tests"][key]["p"] for r in runs])
            t = stats.ttest_1samp(d, 0.0) if len(d) > 1 else None
            rows.append({"scenario": tag, "kind": "contrast", "name": key, "diff_mean": d.mean(), "diff_sd_over_seeds": d.std(ddof=1),
                         "diff_min": d.min(), "diff_max": d.max(), "seeds_p_lt_0.05": int((p < 0.05).sum()), "seeds": len(d),
                         "across_seed_t_p": float(t.pvalue) if t is not None else np.nan})
        bs = {b: np.array([r["beta"][b] for r in runs]) for b in runs[0]["beta"]}
        for b, u in bs.items():
            rows.append({"scenario": tag, "kind": "beta", "name": b, "util_mean": u.mean(), "util_sd_over_seeds": u.std(ddof=1)})
        best = pd.Series({b: u.mean() for b, u in bs.items()}).idxmax()
        rows.append({"scenario": tag, "kind": "beta_best", "name": best})
        # thresholds
        names = list(runs[0]["thresholds"])
        for grp, sel in (("deterministic", [n for n in names if not n.startswith("random")]), ("random30", [n for n in names if n.startswith("random")])):
            for key in ("Hybrid - Safe-ML", "Safe-ML - Rules-only", "Hybrid - Model-only", "Safe-ML - Random-admissible", "Safe-ML - Heuristic"):
                vals = np.array([[r["thresholds"][n]["tests"][key]["diff"] for n in sel] for r in runs])
                rows.append({"scenario": tag, "kind": "threshold_" + grp, "name": key, "diff_mean": vals.mean(), "diff_min": vals.min(), "diff_max": vals.max()})
            mv = np.array([[r["thresholds"][n]["Model-only"]["violation_pct"] for n in sel] for r in runs])
            ad = np.array([[r["thresholds"][n]["admissible_mean"] for n in sel] for r in runs])
            em = np.array([[r["thresholds"][n]["empty_admissible"] for n in sel] for r in runs])
            rows.append({"scenario": tag, "kind": "threshold_" + grp, "name": "Model-only violation %", "diff_mean": mv.mean(), "diff_min": mv.min(), "diff_max": mv.max()})
            rows.append({"scenario": tag, "kind": "threshold_" + grp, "name": "admissible set size", "diff_mean": ad.mean(), "diff_min": ad.min(), "diff_max": ad.max()})
            rows.append({"scenario": tag, "kind": "threshold_" + grp, "name": "scenarios with empty admissible set (max)", "diff_mean": em.mean(), "diff_min": em.min(), "diff_max": em.max()})
        # per deterministic variant, mean over seeds
        for n in [n for n in names if not n.startswith("random")]:
            rows.append({"scenario": tag, "kind": "threshold_variant", "name": n,
                         "util_mean": np.mean([r["thresholds"][n]["Safe-ML"]["utility"] for r in runs]),
                         "diff_mean": np.mean([r["thresholds"][n]["tests"]["Hybrid - Safe-ML"]["diff"] for r in runs]),
                         "violation_pct_mean": np.mean([r["thresholds"][n]["Model-only"]["violation_pct"] for r in runs]),
                         "diff_min": np.mean([r["thresholds"][n]["tests"]["Hybrid - Model-only"]["diff"] for r in runs]),
                         "diff_max": np.mean([r["thresholds"][n]["tests"]["Safe-ML - Rules-only"]["diff"] for r in runs]),
                         "regret_mean": np.mean([r["thresholds"][n]["admissible_mean"] for r in runs])})
        # noise
        for sg in runs[0]["noise"]:
            d = np.array([r["noise"][sg]["hybrid_minus_safeml"]["diff"] for r in runs]); p = np.array([r["noise"][sg]["hybrid_minus_safeml"]["p"] for r in runs])
            sdv = np.mean([r["noise"][sg]["mean_ensemble_sd"] for r in runs])
            rows.append({"scenario": tag, "kind": "noise", "name": sg, "diff_mean": d.mean(), "diff_sd_over_seeds": d.std(ddof=1), "diff_min": d.min(),
                         "diff_max": d.max(), "seeds_p_lt_0.05": int((p < 0.05).sum()), "seeds": len(d), "util_mean": sdv})
        rows.append({"scenario": tag, "kind": "val", "name": "val_mae / mean_ensemble_sd", "util_mean": np.mean([r["val_mae"] for r in runs]),
                     "util_sd_over_seeds": np.mean([r["mean_ensemble_sd"] for r in runs]), "diff_mean": np.mean([r["admissible_mean"] for r in runs])})
    pd.DataFrame(rows).to_csv(out / "extended_summary.csv", index=False)
    print(pd.DataFrame(rows).to_string(float_format=lambda x: f"{x:.6f}"))


if __name__ == "__main__":
    main()
