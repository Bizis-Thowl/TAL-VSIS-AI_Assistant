# Experiments

The experiments replay historical staff-planning days under different soft-constraint weights and compare the distribution of coverage across clients. The human baseline contains the assignments actually made in Missy. Fairness here means coverage inequality and the lower tail of client coverage, rather than demographic fairness.

## Current setup

- Evaluation period: **March 3 through May 29, 2026**, inclusive (88 calendar dates).
- Optimizer results: run **0001**, in `data/analysis_iforest_client_day_logs_optimal`.
- Human comparison: `data/analysis_client_day_logs/client_day_log_0005_human-baseline.csv`.
- Full panel: **6,362 client-days per variant**; **614 clients** have at least one locally eligible day.
- High-priority panel: priority **10**, **963 client-days per variant**, with **89 locally eligible clients**.
- All variants use the same reconstructed employee/client pools, eligibility rules, availability endpoints and client blacklists. The table generator checks that client-day panels, priorities, eligible employee counts and minimum distances agree.

Simulation dates, output directory and solver backend are configured in `config.py`. `analysis.py` loads static staff, client, school and distance caches when available and retrieves priority assignments through the Missy API. Historical substitution records come from `data/vertretungsfall_all.json`. Simulation requires the normal Python environment and `.env` credentials; export reconstruction and table generation use local files without API calls.

## iForest training

The model learns common patterns in actual human assignments. The current training export was rebuilt from all served rows of the full human baseline:

- `data/final_dataset.csv`: **1,143 human assignment-days**, spanning March 3-May 29.
- **1,120 complete rows** were used to train the model; 23 rows lack cached distance data, including 14 rows whose employees are absent from the employee cache.
- Training features, in order: distance to school, client experience, recent client experience, school experience, priority, employee availability, mobility, gender requirement, qualifications met and availability gap.
- Experience counts and priority come from the human baseline. Other features are reconstructed from employee, client, distance and substitution caches. For assigned clients without a separate absence record, the substitution end date supplies the client need's endpoint.
- Model: `models/isolation_forst.pkl`. The model stays fixed during each simulation.

Training and evaluation periods intentionally overlap in this experiment. These results measure a policy informed by observed planner patterns in that period; they are not a held-out generalization evaluation.

To rebuild and retrain:

```powershell
.venv/Scripts/python.exe rebuild_human_training_export.py
.venv/Scripts/python.exe train_iforest.py --cached-data
```

The cached-data training path skips SHAP generation. iForest scores are computed in one batch per variant/day using `config.training_features` order. Their negative values become integer assignment penalties: more typical pairs have lower penalties. Scores are multiplied by the assignment variable and abnormality weight. Zero-weight variants skip inference.

## Weight variants

Weights are defined in `analysis.py`. The unassigned penalty is large, but all terms belong to one weighted objective; this is not lexicographic optimization.

| Variant | Unassigned | Distance | Time window | Priority | iForest | Client exp. | School exp. | Recent client exp. | Availability gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 100000 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| default | 100000 | 30 | 10 | 1000 | 0 | 1000 | 333 | 1000 | 100 |
| default-iforest | 100000 | 30 | 10 | 1000 | 200 | 1000 | 333 | 1000 | 100 |
| iforest-high | 100000 | 30 | 10 | 1000 | 1000 | 1000 | 333 | 1000 | 100 |
| default-low-exp | 100000 | 30 | 10 | 1000 | 0 | 100 | 33 | 100 | 100 |
| default-high-dist | 100000 | 120 | 10 | 1000 | 0 | 100 | 33 | 100 | 100 |
| no-dist | 100000 | 0 | 10 | 1000 | 0 | 1000 | 333 | 1000 | 100 |
| no-exp | 100000 | 30 | 10 | 1000 | 0 | 0 | 0 | 0 | 100 |

`default` is the reference policy. `default-iforest` adds an iForest weight of 200; `iforest-high` raises it fivefold to 1000. `default-high-dist` combines a fourfold distance weight with reduced experience weights, so it changes both factors. The historical `human-baseline` is a comparison, not an optimizer weight setting.

## Simulation and resume

```powershell
.venv/Scripts/python.exe analysis.py
```

The current one-to-one assignment model uses exact OR-Tools minimum-cost flow. Edge costs preserve the same integer soft objective, and capacities enforce employee/client exclusivity and eligibility. General CP-SAT remains available via `simulation_solver_backend = "cp-sat"`; its 180-second limit may return a feasible solution without proving optimality. Objective-bounded alternative recommendations in `main.py` retain CP-SAT. Additional scheduling constraints require CP-SAT or an explicit extension of the flow formulation.

Each variant starts with empty experience history and updates only from its own assignments after each day. Variants for a day run concurrently, while days are processed chronologically. Equal-cost optima can select different assignments and therefore affect later experience histories.

The configured directory contains `run_state.json`, `run_<run_id>_experience_logs.json`, and one `client_day_log_<run_id>_<variant>.csv` per variant. Each CSV row records a client-day, service status, assigned employee, eligibility counts, distances, priority, experience counts and objective contributions.

Restarting with the same date window resumes the existing run and skips completed variant-days. Adding a new variant runs only its missing days with an independent history. Startup reconciles completion markers and rebuilds histories from CSV results, including assignments saved before a checkpoint failure. Checkpoints use unique temporary files and retries for transient Windows locks; the large experience checkpoint is written once per day. Duplicate or inconsistent CSV panels are rejected.

Changing weights or retraining a model does not invalidate existing completion markers. Use a fresh output directory for a changed policy under the same variant name to avoid mixing results. The `_optimal` directory keeps exact-flow runs separate from earlier time-limited experiments.

The legacy `human_baseline_log_run.py` still targets `data/analysis_client_day_logs` and uses that directory's run state. The current comparison reuses its completed run 0005 human baseline, verified against the current optimizer panel, rather than generating new human logs.

## Generate tables

The saved script reproducing the compact tables is `generate_fairness_tables.py`:

```powershell
.venv/Scripts/python.exe generate_fairness_tables.py
```

Defaults: latest run in the configured simulation output directory, human baseline run 0005, and high-priority value 10. All discovered variants, including `iforest-high`, are included. The script refuses mismatched panels or runs that do not cover the configured period.

To select sources explicitly:

```powershell
.venv/Scripts/python.exe generate_fairness_tables.py --log-dir data/analysis_iforest_client_day_logs_optimal --run-id 0001 --human-baseline data/analysis_client_day_logs/client_day_log_0005_human-baseline.csv --output-dir data/client_day_log_evaluations_iforest --high-priority 10
```

Outputs under `data/client_day_log_evaluations_iforest/run_0001/`:

- `full_scope.csv` and `high_priority_10.csv`: the seven-column comparisons below.
- `*_client_variant.csv` and `*_fairness_summary.csv`: per-client metrics and detailed fairness summaries for auditing.
- `sources_and_definitions.json`: source paths, date window, definitions and panel validation.

CSV coverage values and shares are fractions; displayed tables use percentages. Gini is unitless. Regenerating the script updates the CSV files; the results below are a snapshot of the completed run.

For the broader evaluation pipeline, including plots:

```powershell
.venv/Scripts/python.exe run_client_day_log_analysis.py --log-dir data/analysis_iforest_client_day_logs_optimal --run-id 0001 --output-dir data/client_day_log_evaluations_iforest_detailed
.venv/Scripts/python.exe run_client_day_log_analysis.py --log-dir data/analysis_iforest_client_day_logs_optimal --run-id 0001 --output-dir data/client_day_log_evaluations_iforest_detailed --priority 10
```

That pipeline evaluates only CSVs in its selected log directory. To include an external human baseline in the compact comparison, use `generate_fairness_tables.py` as above.

## Metric definitions

A client-day is locally eligible if `eligible_ma_count > 0`.

- **Eligible coverage:** total served client-days divided by total locally eligible client-days. This weights clients by their eligible days.
- **Client coverage:** the client's served days divided by their locally eligible days, within the selected scope.
- **10th / 25th pct:** the corresponding quantiles of client coverage, using pandas' linear interpolation.
- **Gini:** inequality of client coverage across all clients with at least one locally eligible day. Lower values indicate a more equal distribution.
- **Zero cov:** share of those clients whose coverage is zero.
- **Cov < 0.5:** share of those clients whose coverage is strictly below 50%.

Percentiles, Gini and client shares weight clients equally. High-priority metrics first filter client-days to priority 10, then recompute each client's denominators. The detailed evaluation also reports raw coverage, consecutive unserved streaks and Gini restricted to clients with at least 5 or 10 eligible days.

## Results: full scope

| Variant | Eligible coverage | 10th pct | 25th pct | Gini | Zero cov | Cov < 0.5 |
|---|---:|---:|---:|---:|---:|---:|
| human-baseline | 28.50% | 0.00% | 0.00% | 0.727 | 63.52% | 75.08% |
| baseline | 78.23% | 31.00% | 63.29% | 0.197 | 6.51% | 14.33% |
| default | 78.23% | 20.67% | 50.00% | 0.219 | 8.31% | 20.03% |
| default-iforest | 78.23% | 20.00% | 57.14% | 0.216 | 8.63% | 19.22% |
| iforest-high | 78.23% | 20.00% | 57.14% | 0.217 | 8.96% | 18.40% |
| default-low-exp | 78.23% | 25.00% | 57.14% | 0.205 | 7.33% | 18.24% |
| default-high-dist | 78.23% | 20.00% | 60.00% | 0.213 | 8.31% | 18.08% |
| no-dist | 78.23% | 20.00% | 54.80% | 0.218 | 8.63% | 19.06% |
| no-exp | 78.23% | 25.39% | 64.39% | 0.190 | 6.51% | 15.96% |

## Results: high priority (10)

| Variant | Eligible coverage | 10th pct | 25th pct | Gini | Zero cov | Cov < 0.5 |
|---|---:|---:|---:|---:|---:|---:|
| human-baseline | 59.31% | 0.00% | 0.00% | 0.459 | 31.46% | 49.44% |
| baseline | 72.07% | 25.00% | 50.00% | 0.254 | 8.99% | 22.47% |
| default | 94.14% | 66.67% | 94.74% | 0.091 | 4.49% | 6.74% |
| default-iforest | 95.20% | 73.33% | 100.00% | 0.093 | 5.62% | 7.87% |
| iforest-high | 94.59% | 63.33% | 95.00% | 0.110 | 6.74% | 8.99% |
| default-low-exp | 95.80% | 79.00% | 100.00% | 0.073 | 3.37% | 5.62% |
| default-high-dist | 95.35% | 66.67% | 100.00% | 0.104 | 5.62% | 8.99% |
| no-dist | 94.14% | 65.83% | 91.30% | 0.109 | 5.62% | 8.99% |
| no-exp | 95.95% | 81.67% | 100.00% | 0.071 | 3.37% | 5.62% |

All optimizer variants serve the same overall fraction of eligible client-days (78.23%), but distribute coverage differently. Raising iForest from 200 to 1000 does not improve the reported high-priority metrics: eligible coverage falls from 95.20% to 94.59%, Gini rises from 0.093 to 0.110, and the zero-coverage share rises from 5.62% to 6.74%. These are descriptive results for this replay and its simulated experience histories.

All `data/` and `models/` artifacts are gitignored. To check solver and recovery regressions:

```powershell
.venv/Scripts/python.exe -m unittest discover -s tests -v
```
