# NVG-GARCH — Source Code

Reference implementation of NVG-GARCH and the empirical pipeline of the paper
*"NVG-GARCH: A Semi-Parametric GARCH Model with Topologically Conditioned
Innovation Density for Energy Price Simulation"*.

## Folder structure

```
code/
├── *.py                 # Core pipeline + post-processing (23 scripts)
├── diagnostics/         # Exploratory tests (provenance, 7 scripts)
└── results/             # Cached arrays (.npy) consumed by build_* scripts
```

The repository uses MinIO / S3 for large-scale outputs and a Ray cluster
for distributed grid scans.  Object-store credentials are read from
environment variables (see `.env.example` and `config.py`); no secret is
committed to the repository.  Local cached arrays in `results/` are
sufficient to regenerate all figures and tables of the paper without
MinIO / Ray access.

## Pipeline order

The end-to-end reproduction of the paper follows the order below. Each step
produces inputs for the next; intermediate outputs are cached on MinIO and
optionally in `results/`.

**1. Data preparation**
- `preprocessing.py` — LOESS detrending (bandwidth `h=0.10`)
  → detrended log-price `X_t` for the four markets (PSV, PUN, HH, PJM)
- `innovations.py` — defines `compute_innovations(X_t, α)` and `ALPHA_TCN`
  (per-market AR(1) coefficients from the companion TCN paper [MM2026]),
  used as a module by most downstream scripts to produce
  `ε_t = X_t − (1−α)·X_{t−1}`
- `prepare_minio_data.py` — orchestrates steps 1.1–1.2 and uploads
  `ε_t` arrays to MinIO under `${MINIO_INPUT_PREFIX}{MARKET}_eps.npy`

**2. Network characterisation (§3)**
- `visibility_graph.py` — NVG/HVG primitives (used by all downstream)
- `garch_params.py` — fits GARCH(1,1), produces `tab_garch_params.tex`
- `network_analysis_dual.py` — produces `fig_degree_log_dual.pdf`,
  `fig_hvg_vs_iid_dual.pdf`, `fig_dfa_dual.pdf`, `tab_network_dual.tex`
- `hvg_4markets_job.py` — HVG decay rates vs i.i.d. benchmark
- `figs_paper.py` — produces `fig_innovations_4markets.pdf` and
  `fig_nvg_showcase_4markets.pdf`
- `fig_nvg_illustration.py` — produces `fig3_nvg_illustration.pdf`

**3. Empirical evaluation (§5)**
- `eval_full_suite_inline.py` — multi-seed evaluation of NVG-GARCH (7×6
  grid) and the six benchmarks on in-sample and hold-out windows
- `eval_pit_holdout_inline.py` — hold-out PIT recomputation (fixes the
  FHS in-sample trivial pass)
- `eval_nvg_best_local.py` — re-runs the four market-specific best
  configurations with `.npy` array saving for figure generation
- `holdout_4markets_inline.py` — joint moment coverage on hold-out

**4. Ablation programme (§6)**
- `eval_ablations_adaptive_ray.py` — reference adaptive configuration
  (Ray job, 4 markets × 5 seeds)
- `eval_ablations_bestconfig_ray.py` — best-configuration grid (Ray
  job, 7 variants × 6 `k` × 4 markets × 3 ablations × 5 seeds + global SAS)

**5. Aggregation and LaTeX output**
- `aggregate_4markets.py`, `aggregate_benchmark.py` — pool seeds and
  build per-(market, model) summary CSVs
- `build_cells_detail_all.py` → `tab_cells_detail_all.tex`
- `build_master_latex.py` → `tab_master_pass.tex`, `tab_master_detail.tex`
- `build_ablations_bestconfig_latex.py` → `tab_ablations.tex`
- `build_figs_nvg_adaptive.py` → `fig_acf_4markets_adaptive.pdf`,
  `fig_pit_4markets_adaptive.pdf`
- `figs_paths_matched.py` → `fig_paths_matched_4markets.pdf`
- `check_refs.py` — utility to verify LaTeX cross-references

> Note: `tab_master_aggregate.tex` and `tab_feat_by_market.tex` are
> shipped as static LaTeX in `paper_physica_a/tables/` (compiled by hand
> from the aggregated CSV outputs of step 5); they are not regenerated
> by any of the build scripts above.

## `diagnostics/` — provenance of exploratory tests

The seven scripts in `diagnostics/` document the empirical investigations
that led to the design choices reported in the paper. They are **not**
required to reproduce the paper (the Ray jobs in step 4 cover the same
grid scans with broader coverage), but are preserved for transparency:

- `eval_nvg_psv_grid_inline.py`, `eval_nvg_pun_grid_inline.py`,
  `eval_nvg_hh_grid_inline.py`, `eval_nvg_aggregate_pjm_grid_inline.py` —
  per-market 7×6 grid scans that informed the market-specific
  $(\mathcal{S}_N^\star, k^\star)$ of Table~5
- `eval_psv_pure_nvg_inline.py` — pure-NVG ablation test on PSV
- `eval_4mkt_lb_multilag_inline.py`, `eval_bench_lb_multilag_inline.py` —
  Ljung--Box multi-lag profiles that identified the residual lag-7
  seasonality on the Italian markets (§5.5)

## Configuration

All scripts read MinIO / S3 credentials from environment variables.  Copy
the template and fill in the values:

```bash
cp .env.example .env
# then edit .env with your MINIO_ENDPOINT / ACCESS_KEY / SECRET_KEY / BUCKET
```

Variables (loaded automatically by `python-dotenv`, or exported in the
shell):

| Variable               | Required | Description                            |
| ---------------------- | -------- | -------------------------------------- |
| `MINIO_ENDPOINT`       | yes      | `host:port`                            |
| `MINIO_ACCESS_KEY`     | yes      | access key                             |
| `MINIO_SECRET_KEY`     | yes      | secret key                             |
| `MINIO_BUCKET`         | yes      | bucket name                            |
| `MINIO_SECURE`         | no       | `true` for TLS (default: `false`)      |
| `MINIO_INPUT_PREFIX`   | no       | default: `vg-sas/input/`               |
| `MINIO_OUTPUT_PREFIX`  | no       | default: `vg-sas/output/`              |

The shared helper module `config.py` exposes `minio_client()`, `bucket()`,
`input_prefix()` and `output_prefix()` — all scripts go through it, so
adding a new endpoint or rotating credentials never requires touching
the analysis code.

## Dependencies

- Python 3.10+
- `numpy`, `pandas`, `scipy`, `matplotlib`, `statsmodels`, `arch`
- `minio` (for MinIO / S3 access)
- `ray[default]==2.53.0` (for distributed grid scans in step 4)
- `networkx` (for some NVG primitives)
- `python-dotenv` (optional, loads `.env` automatically)

Install everything with:

```bash
pip install -r requirements.txt
```

## Data and Monte Carlo outputs

Raw price series, fitted GARCH parameters, simulated trajectories, and
intermediate evaluation CSVs are archived on the configured object store
under `${MINIO_OUTPUT_PREFIX}` (typically `vg-sas/`).
