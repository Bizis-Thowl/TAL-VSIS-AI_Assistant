import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from utils.atomic_json import atomic_write_json
from analysis.experience_simulation import initialize_variant_experience_logs
from analysis.log_run_shared import reconcile_run_state


class ResumeTests(unittest.TestCase):
    def test_new_variant_runs_only_missing_days_with_independent_history(self):
        with tempfile.TemporaryDirectory() as directory:
            old_path = Path(directory) / "client_day_log_0001_default-iforest.csv"
            rows = [dict(date=date, client_id="c", assigned_ma_id="old", versorgt=True)
                    for date in ["2026-03-03", "2026-03-04"]]
            pd.DataFrame(rows).to_csv(old_path, index=False)
            original = old_path.read_bytes()
            names = ["default-iforest", "iforest-high"]
            state = reconcile_run_state(directory, {"run_id": "0001", "completed": []}, names)
            history = initialize_variant_experience_logs(directory, "0001", names, {"c": {"schule": {"id": "s"}}})
            self.assertEqual(history["iforest-high"], [])
            for date in ["2026-03-03", "2026-03-04"]:
                pending = [name for name in names if f"{date}:{name}" not in state["completed"]]
                self.assertEqual(pending, ["iforest-high"])
            # An interrupted high-weight run resumes only its remaining day.
            pd.DataFrame([{**rows[0], "assigned_ma_id": "new"}]).to_csv(
                Path(directory) / "client_day_log_0001_iforest-high.csv", index=False)
            state = reconcile_run_state(directory, state, names)
            self.assertIn("2026-03-03:iforest-high", state["completed"])
            self.assertNotIn("2026-03-04:iforest-high", state["completed"])
            history = initialize_variant_experience_logs(directory, "0001", names, {"c": {"schule": {"id": "s"}}})
            self.assertEqual(history["iforest-high"][0]["ma"], "new")
            self.assertEqual(history["default-iforest"][0]["ma"], "old")
            self.assertEqual(old_path.read_bytes(), original)

    def test_temporary_windows_lock_is_retried(self):
        import os
        real_replace = os.replace
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.json"
            path.write_text('{"old": true}')
            failures = [PermissionError("file locked"), PermissionError("file locked")]

            def replace(source, destination):
                if failures:
                    raise failures.pop()
                real_replace(source, destination)

            with patch("utils.atomic_json.os.replace", side_effect=replace) as mocked, patch("utils.atomic_json.time.sleep"):
                atomic_write_json(path, {"new": True})
            self.assertEqual(mocked.call_count, 3)
            self.assertEqual(json.loads(path.read_text()), {"new": True})
            self.assertEqual(list(Path(directory).glob("*.tmp")), [])

    def test_permanent_lock_preserves_previous_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.json"
            path.write_text('{"old": true}')
            with patch("utils.atomic_json.os.replace", side_effect=PermissionError("locked")), patch("utils.atomic_json.time.sleep"):
                with self.assertRaises(PermissionError):
                    atomic_write_json(path, {"new": True}, attempts=2)
            self.assertEqual(json.loads(path.read_text()), {"old": True})
            self.assertEqual(list(Path(directory).glob("*.tmp")), [])

    def test_saved_csv_recovers_marker_and_stale_history(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "client_day_log_0001_default.csv"
            pd.DataFrame([dict(date="2026-05-01", client_id="c", assigned_ma_id="e", versorgt=True)]).to_csv(path, index=False)
            atomic_write_json(Path(directory) / "run_0001_experience_logs.json", {"default": []})
            state = reconcile_run_state(directory, {"run_id": "0001", "completed": ["2026-05-02:default"]}, ["default"])
            self.assertEqual(state["completed"], ["2026-05-01:default"])
            history = initialize_variant_experience_logs(directory, "0001", ["default"], {"c": {"schule": {"id": "s"}}})
            self.assertEqual(history["default"][0]["client_experience"], {"c": ["2026-05-01"]})
            second = initialize_variant_experience_logs(directory, "0001", ["default"], {"c": {"schule": {"id": "s"}}})
            self.assertEqual(history, second)
            self.assertEqual(len(pd.read_csv(path)), 1)

    def test_duplicate_or_partial_csv_panels_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "client_day_log_0001_default.csv"
            row = dict(date="2026-05-01", client_id="c", assigned_ma_id="e", versorgt=True)
            pd.DataFrame([row, row]).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                reconcile_run_state(directory, {"run_id": "0001"}, ["default"])
            pd.DataFrame([row]).to_csv(path, index=False)
            pd.DataFrame([row, {**row, "client_id": "c2"}]).to_csv(Path(directory) / "client_day_log_0001_other.csv", index=False)
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                reconcile_run_state(directory, {"run_id": "0001"}, ["default", "other"])

    def test_saved_unserved_day_restores_empty_history(self):
        with tempfile.TemporaryDirectory() as directory:
            pd.DataFrame([dict(date="2026-05-01", client_id="c", assigned_ma_id=None, versorgt=False)]).to_csv(Path(directory) / "client_day_log_0001_default.csv", index=False)
            atomic_write_json(Path(directory) / "run_0001_experience_logs.json", {"default": [{"ma": "wrong"}]})
            history = initialize_variant_experience_logs(directory, "0001", ["default"], {})
            self.assertEqual(history, {"default": []})


if __name__ == "__main__":
    unittest.main()
