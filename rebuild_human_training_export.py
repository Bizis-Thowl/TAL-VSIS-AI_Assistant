"""Reconstruct iForest features for served rows in the full human baseline."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.log_run_shared import prepare_day_context
from config import training_features
from data_processing.data_processor import DataProcessor
from fetching.missy_fetching import filter_records_w_date


def load_cache(name):
    with open(Path("data") / f"{name}.json", encoding="utf-8") as stream:
        records = json.load(stream)
    if records and isinstance(records[0], list):
        records = [record for group in records for record in group]
    return records


def rebuild():
    source = Path("data/analysis_client_day_logs/client_day_log_0005_human-baseline.csv")
    baseline = pd.read_csv(source)
    served = baseline[baseline["versorgt"].astype(bool)].copy()
    if served["assigned_ma_id"].isna().any():
        raise ValueError("Served baseline rows must have an assigned employee.")
    if served.duplicated(["date", "client_id"]).any():
        raise ValueError("Duplicate human client-day assignments.")
    mas, clients, schools, distances, records = [
        load_cache(name) for name in ("ma", "klient", "school", "dist_ma_sch", "vertretungsfall_all")
    ]
    processor = DataProcessor(mas, clients, [], distances, [],
                              {school["id"]: school.get("systemuebergreifendeid") for school in schools})
    rows = []
    for date, day in served.groupby("date", sort=True):
        day_records = filter_records_w_date(records, date)
        context = prepare_day_context(day_records, mas)
        clients_df, employees_df = processor.create_day_dataset(
            day.client_id.tolist(), day.assigned_ma_id.unique().tolist(), pd.Timestamp(date).to_pydatetime()
        )
        employees = {row["id"]: row for row in employees_df.to_dict("records")}
        client_features = {row["id"]: row for row in clients_df.to_dict("records")}
        employee_ends = {item["id"]: item["until"] for item in reversed(context["free_mas"])}
        client_ends = {item["id"]: item["until"] for item in reversed(context["open_clients"])}
        for assignment in day.to_dict("records"):
            ma_id, client_id = assignment["assigned_ma_id"], assignment["client_id"]
            employee, client = employees.get(ma_id), client_features[client_id]
            matches = [record for record in day_records
                       if (record.get("mavertretend") or {}).get("id") == ma_id
                       and (record.get("klientzubegleiten") or {}).get("id") == client_id]
            if not matches:
                raise ValueError(f"Baseline assignment missing from source records on {date}")
            # Assigned clients may have no separate absence record. Their actual
            # substitution end supplies the end of the represented client need.
            assignment_end = pd.Timestamp(matches[0]["enddatum"])
            employee_end = pd.Timestamp(employee_ends.get(ma_id, assignment_end))
            client_end = pd.Timestamp(client_ends.get(client_id, assignment_end))
            distance = assignment["chosen_distance"]
            if pd.isna(distance):
                raw_distance = processor.distances.get(ma_id, {}).get(client["school"], {})
                distance = raw_distance.get("einfachdistanzluft", np.nan)
            rows.append(dict(
                ma_id=ma_id, client_id=client_id, date=date,
                timeToSchool=distance,
                cl_experience=assignment["client_experience"],
                short_term_cl_experience=assignment["short_term_client_experience"],
                school_experience=assignment["school_experience"],
                priority=assignment["priority"],
                ma_availability=(np.nan if employee is None else
                                 employee["availability"][1] > client["timeWindow"][1]
                                 if client["timeWindow"] is not None else False),
                mobility=employee["hasCar"] if employee is not None else np.nan,
                geschlecht_relevant=client["requiredSex"] is not None,
                qualifications_met=(all(q in employee["qualifications"] for q in client["neededQualifications"])
                                    if employee is not None else np.nan),
                availability_gap=(employee_end - client_end).days,
            ))
    export = pd.DataFrame(rows, columns=["ma_id", "client_id", "date", *training_features])
    if len(export) != len(served):
        raise AssertionError("Export must represent every served human client-day.")
    output = Path("data/final_dataset.csv")
    backup = Path("data/final_dataset_before_full_human_baseline.csv")
    if output.exists() and not backup.exists():
        backup.write_bytes(output.read_bytes())
    temporary = output.with_suffix(".csv.tmp")
    export.to_csv(temporary, index=False)
    temporary.replace(output)
    complete = export[training_features].replace([np.inf, -np.inf], np.nan).dropna()
    print(f"Exported {len(export)} human assignments ({export.date.min()} through {export.date.max()}).")
    print(f"Complete training rows: {len(complete)}; missing features: {export[training_features].isna().sum().to_dict()}")
    return export


if __name__ == "__main__":
    rebuild()
