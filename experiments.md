# Experiments

The fairness experiments replay historical substitution days through the optimizer under several objective-weight settings, then compare how evenly clients are covered. A separate human baseline records the assignments that were actually made in Missy.

Fairness here means the distribution of coverage across clients: the lower tail of coverage, consecutive unserved streaks, and inequality (share uncovered, share below 50%, Gini). It is not a demographic fairness measure.

## Prerequisites

Same environment as a normal run: Python 3.11, dependencies installed, and a `.env` copied from `.env_example` with `REQUEST_INFO` filled in. The scripts read live Missy data (staff, clients, schools, distances, priority assignments, and each day's `Vertretungen`).

`config.py` applies to these runs as well. In particular `solver_time_limit_seconds` (180) caps each solve, and `include_abnormality` is `False`, so the `abnormality` weight in the variant table below is stored but not applied.

## Run order

All three scripts share `data/analysis_client_day_logs`. Run them in this order.

### 1. Optimizer variants

```bash
python analysis.py
```

`analysis.py` walks every calendar day from **2026-03-03** through **2026-05-29** (both dates are hardcoded in `main()`). For each day it loads that day's substitution cases and rebuilds the planning problem:

- Open clients come from absent staff (`maabwesend` with no client already attached) plus clients who were actually accompanied that day.
- Free staff are the recorded free employees (`mafrei`), with consecutive free periods merged, plus employees who were actually assigned that day. The candidate pool therefore matches historical availability.
- Clients and employees keep their recorded `available_until` and client blacklists.

Days with no substitution cases are skipped. On every other day the optimizer is solved once per weight variant. The six variants of a day run in parallel. A solve that is infeasible or hits the time limit writes no assignments for that variant-day.

Each variant keeps its own experience log. Logs start empty: production history is not loaded (`DataProcessor` is created with an empty experience log). After a day is solved, that variant's assignments are appended to its log, so later days see only the client and school experience that variant itself created. Logs are stored in `data/analysis_client_day_logs/run_<run_id>_experience_logs.json`.

Output is one CSV per variant:

```text
data/analysis_client_day_logs/client_day_log_<run_id>_<variant>.csv
```

Each row is one client on one day: whether they were served (`versorgt`), eligible employee count, minimum and chosen distance, assigned employee, experience counts, priority, and the per-client objective terms.

Runs are resumable. `data/analysis_client_day_logs/run_state.json` stores `run_id`, `start_date`, `end_date`, and the completed `date:variant` keys. Restarting `analysis.py` with the same date window continues that run. A different date window starts a new run id (`0001`, `0002`, …), taken from existing log filenames.

### 2. Human baseline

```bash
python human_baseline_log_run.py
```

Run this after `analysis.py`. It reads the existing `run_state.json` and uses that run's id and date window. It does not call the optimizer. For each day it logs the real Missy assignment (`mavertretend` → `klientzubegleiten`) as the variant `human-baseline`, with the same eligibility fields. Objective columns are zero. It keeps a separate experience log, updated from the human assignments, and appends:

```text
data/analysis_client_day_logs/client_day_log_<run_id>_human-baseline.csv
```

### 3. Evaluation

```bash
python run_client_day_log_analysis.py
```

This loads every `client_day_log_<run_id>_*.csv` for one run (the highest run id found, unless `--run-id` is set) and writes tables and plots to `data/client_day_log_evaluations/run_<run_id>/`.

```bash
python run_client_day_log_analysis.py --run-id 0002
python run_client_day_log_analysis.py --priority 10
python run_client_day_log_analysis.py --priority 10 20 --no-plots
```

`--priority` keeps only client-days with those priority values and writes into a subfolder such as `priority_10`. `--no-plots` skips the PNGs. `--min-locally-eligible-days` (default 10) and `--max-default-coverage` (default 0.5) define the problem-case filter: clients who were locally eligible on enough days and still have low coverage under `default`.

## Weight variants

Every optimizer variant uses the same model. Only the soft-constraint weights change. `unassigned` stays at 100000, so covering a client dominates the other terms.

| Variant | unassigned | travel | time window | priority | abnormality | client exp. | school exp. | short-term exp. | availability gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | 100000 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `default` | 100000 | 30 | 10 | 1000 | 200 | 1000 | 333 | 1000 | 100 |
| `default-low-exp` | 100000 | 30 | 10 | 1000 | 200 | 100 | 33 | 100 | 100 |
| `default-high-dist` | 100000 | 120 | 10 | 1000 | 200 | 100 | 33 | 100 | 100 |
| `no-dist` | 100000 | 0 | 10 | 1000 | 200 | 1000 | 333 | 1000 | 100 |
| `no-exp` | 100000 | 30 | 10 | 1000 | 200 | 0 | 0 | 0 | 100 |

`human-baseline` is not a weight setting. It is the historical assignment, added in step 2.

What each optimizer variant isolates:

- `baseline` maximizes coverage only. Travel, time windows, priority, experience, and availability gap are off.
- `default` is the reference policy used for comparisons.
- `default-low-exp` is `default` with the three experience weights divided by 10.
- `default-high-dist` raises the travel weight from 30 to 120 and uses the reduced experience weights.
- `no-dist` is `default` with travel weight 0.
- `no-exp` is `default` with all three experience weights set to 0.

The weights live in `weights_list` at the top of `analysis.py`. Changing them and the date window, then deleting or replacing `run_state.json` for that window, starts a new run.

## What is measured

Logs from all variants are stacked. A client-day is locally eligible when `eligible_ma_count > 0`. For each client and variant:

```text
eligible-adjusted coverage = served days / locally eligible days
```

Days on which nobody was eligible do not count against the client. Raw coverage (served days / needed days) is still reported in the variant summary.

Fairness tables, one row per variant, restricted to clients with at least one locally eligible day:

- `fairness_lower_tail.csv`: number of clients, mean and median coverage, 10th percentile, 25th percentile, minimum coverage, and the mean and maximum of each client's longest consecutive unserved streak.
- `fairness_inequality.csv`: share of clients with coverage 0, share with coverage below 0.5, and Gini of coverage. Gini is repeated for all eligible clients, for clients with at least 5 eligible days, and for clients with at least 10.
- `fairness_summary.csv`: the two tables merged.

The same run also writes coverage deltas per client (`wide_with_deltas.csv`, `analysis.csv`):

- `default` minus `baseline`
- `no-dist` minus `default`
- `no-exp` minus `default`
- `default-low-exp` minus `default`

Those deltas, together with distance bins and eligible-pool bins, show whether travel or experience weights move coverage toward or away from particular clients. Plots `09_fairness_lower_tail.png`, `10_fairness_inequality.png`, and `11_gini_by_threshold.png` are the fairness figures. The evaluation also writes coverage, objective, quality, streak, and daily-coverage tables under the same output directory.

## Outputs

```text
data/analysis_client_day_logs/
  run_state.json
  run_<run_id>_experience_logs.json
  client_day_log_<run_id>_<variant>.csv

data/client_day_log_evaluations/run_<run_id>/
  fairness_summary.csv
  fairness_lower_tail.csv
  fairness_inequality.csv
  variant_summary.csv
  analysis.csv
  plots/
```

Both `data/` trees are gitignored.
