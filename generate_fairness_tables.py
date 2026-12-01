"""Export compact full-scope and high-priority fairness comparisons offline."""

import argparse
from pathlib import Path

import pandas as pd

from analysis.client_day_log_analysis.io import safe_to_csv
from analysis.client_day_log_analysis.load import discover_run_ids, filter_by_priority, load_run, sort_variants
from analysis.client_day_log_analysis.metrics import (
    build_client_variant, build_fairness_summary, build_variant_summary, validate_panel,
)
from config import simulation_output_dir, simulation_start_date, simulation_end_date
from utils.atomic_json import atomic_write_json


def validate_comparable_panels(frame):
    if frame.duplicated(["date", "client_id", "weight_variant"]).any():
        raise ValueError("Duplicate client-day rows; cannot compare variants safely.")
    reference = None
    for variant, rows in frame.groupby("weight_variant"):
        panel = rows.set_index(["date", "client_id"]).sort_index()
        if reference is None:
            reference = panel
        if not panel.index.equals(reference.index):
            raise ValueError(f"Incomplete or mismatched client-day panel: {variant}")
        for column in ["priority", "eligible_ma_count", "min_distance"]:
            if not panel[column].equals(reference[column]):
                raise ValueError(f"Mismatched {column} across variants: {variant}")


def compact_table(frame):
    clients = build_client_variant(frame)
    fairness = build_fairness_summary(clients)
    totals = build_variant_summary(frame)
    table = totals[["weight_variant", "eligible_adjusted_coverage"]].merge(
        fairness[["weight_variant", "p10_coverage", "p25_coverage", "gini_all_clients",
                  "share_zero_coverage", "share_below_50"]], on="weight_variant")
    table.columns = ["variant", "eligible_coverage", "p10_coverage", "p25_coverage",
                     "gini", "zero_coverage_share", "coverage_below_0_5_share"]
    table = table.set_index("variant").loc[sort_variants(table.variant.tolist())].reset_index()
    return table, clients, fairness


def render_table(table):
    lines = ["| Variant | Eligible coverage | 10th pct | 25th pct | Gini | Zero cov | Cov < 0.5 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for row in table.itertuples(index=False):
        lines.append(f"| {row.variant} | {100 * row.eligible_coverage:.2f}% | "
                     f"{100 * row.p10_coverage:.2f}% | {100 * row.p25_coverage:.2f}% | "
                     f"{row.gini:.3f} | {100 * row.zero_coverage_share:.2f}% | "
                     f"{100 * row.coverage_below_0_5_share:.2f}% |")
    return "\n".join(lines)


def generate(log_dir, run_id, human_source, output_dir, high_priority=10):
    frame = load_run(log_dir, run_id)
    # Compare against the same historical human panel, rather than mixing runs
    # whose client pools or date coverage differ.
    if "human-baseline" not in frame.weight_variant.unique():
        human = pd.read_csv(human_source)
        human["weight_variant"] = "human-baseline"
        human["date"] = pd.to_datetime(human.date)
        human["assigned"] = human.versorgt.astype(bool)
        human["locally_eligible"] = human.eligible_ma_count > 0
        frame = pd.concat([frame, human], ignore_index=True)
    validate_comparable_panels(frame)
    if (frame.date.min() != pd.Timestamp(simulation_start_date)
            or frame.date.max() != pd.Timestamp(simulation_end_date)):
        raise ValueError("Run does not cover the configured full simulation period.")
    output_dir.mkdir(parents=True, exist_ok=True)
    for scope, priorities in [("full_scope", None), (f"high_priority_{high_priority}", [high_priority])]:
        table, clients, fairness = compact_table(filter_by_priority(frame, priorities))
        safe_to_csv(table, output_dir / f"{scope}.csv", index=False)
        safe_to_csv(clients, output_dir / f"{scope}_client_variant.csv", index=False)
        safe_to_csv(fairness, output_dir / f"{scope}_fairness_summary.csv", index=False)
        print(f"\n{scope}\n\n{render_table(table)}")
    atomic_write_json(output_dir / "sources_and_definitions.json", dict(
        simulation_log_dir=str(log_dir), simulation_run_id=run_id,
        human_baseline_source=str(human_source),
        start_date=simulation_start_date, end_date=simulation_end_date,
        high_priority=high_priority,
        eligible_coverage_definition="Total served client-days / total locally eligible client-days",
        fairness_population="Clients with at least one locally eligible day in scope",
        client_coverage_definition="Served days / locally eligible days",
        zero_cov_and_below_50="Shares of eligible clients",
        csv_units="Coverage and shares are fractions (0 to 1); Gini is unitless",
        validation=validate_panel(frame),
    ))
    print(f"\nSaved tables and per-client audit data to: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-dir", type=Path, default=Path(simulation_output_dir))
    parser.add_argument("--run-id", default=None, help="Defaults to the latest run in --log-dir.")
    parser.add_argument("--human-baseline", type=Path,
                        default=Path("data/analysis_client_day_logs/client_day_log_0005_human-baseline.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/client_day_log_evaluations_iforest"))
    parser.add_argument("--high-priority", type=int, default=10)
    args = parser.parse_args()
    run_ids = discover_run_ids(args.log_dir)
    if not run_ids:
        parser.error(f"No simulation logs in {args.log_dir}")
    run_id = args.run_id or run_ids[-1]
    generate(args.log_dir, run_id, args.human_baseline,
             args.output_dir / f"run_{run_id}", args.high_priority)


if __name__ == "__main__":
    main()
