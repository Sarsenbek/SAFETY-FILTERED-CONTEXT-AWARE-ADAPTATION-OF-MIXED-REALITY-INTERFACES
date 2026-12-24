# Safety-filtered adaptation of MR interfaces: experiment code (v3)

Synthetic, simulation-only experiment. The rules, thresholds, features and utility are illustrative.

## Files
- `hybrid_mr_experiment_v3.py` - main experiment of the manuscript (Tables 3-4, Figures 1-2, Sections 4.1-4.3).
  Seed 42, 5,000-scenario pool (4,000 fit / 1,000 validation), 1,000 independent evaluation scenarios.
  Writes `results/` (CSV, JSON, figures).
- `extended_analyses.py` - analyses added in response to review (Section 4.4, Tables 5-6): ten seeds,
  random / heuristic / oracle / Hybrid-min references, conflict scenario, threshold sensitivity (8 deterministic +
  30 random variants), label noise (SD 0.025 / 0.05 / 0.10), inference timing.
- `mkfig2.py` - redraws Figure 2 from `results/utility_weight_sensitivity.csv`.
- `results_main/`, `results_ext/` - outputs that were used in the manuscript.

## Run
    pip install -r requirements.txt
    python hybrid_mr_experiment_v3.py                       # ~30 s
    python extended_analyses.py --check                     # seed 42 must equal the main run
    python extended_analyses.py --seeds 10 --out results_ext      # ~12 min (runs 10 seeds x 2 scenarios)
    python extended_analyses.py --seeds 10 --aggregate --out results_ext
    python mkfig2.py results/utility_weight_sensitivity.csv fig2.png

Do not reorder the random-number calls in the generator: they define the reported numbers.
Timing in `results_ext/run_neutral_42.json` was measured on a 2-core cloud CPU, not on an MR headset.

## Reproducibility note
The main-run numbers (e.g. Hybrid - Safe-ML = 0.000342339, MAE 0.0156) were identical under Python 3.13 / NumPy 2.5 /
LightGBM 4.7 and in the authors' Python 3.8 environment. The weight-sensitivity and noisy-label analyses in v2/v3
are re-implementations; their values differ slightly from earlier drafts and the manuscript now uses these.
