import itertools
import unittest
from datetime import datetime

import numpy as np
import pandas as pd

from config import training_features
from optimize.optimize import Optimizer
from analysis.experience_simulation import record_assignment, record_optimizer_assignments
from data_processing.data_processor import DataProcessor
from data_processing.features_retrieval.ma_features import create_commute_info
from optimize.soft_constraint_handling.stat_computations import compute_availability_gap_stats, compute_time_window_stats, compute_travel_time_stats


class RecordingForest:
    def __init__(self):
        self.calls = []

    def score_samples(self, features):
        self.calls.append(features.copy())
        return -features[:, 0] / 100


def scenario():
    employees = pd.DataFrame([
        dict(id=f"e{i}", timeToSchool='{"s0": 10, "s1": 90}' if i == 0 else '{"s0": 80, "s1": 20}',
             cl_experience={"c0": 2}, short_term_cl_experience={"c0": 3},
             school_experience={"s0": 4}, qualifications=[], hasCar=True,
             availability=[0, 100], available_until=datetime(2026, 1, 5))
        for i in range(2)
    ], index=[10, 20])
    clients = pd.DataFrame([
        dict(id=f"c{j}", school=f"s{j}", priority=1, neededQualifications=[],
             requiredSex=None, ma_blacklist=[], timeWindow=[0, 90],
             available_until=datetime(2026, 1, 4))
        for j in range(2)
    ], index=[30, 40])
    weights = dict.fromkeys(["unassigned", "travel_time", "time_window", "priority",
                             "abnormality", "client_experience", "school_experience",
                             "short_term_client_experience", "availability_gap"], 0)
    weights.update(unassigned=100000, abnormality=200)
    return employees, clients, weights


class OptimizationTests(unittest.TestCase):
    def test_flow_matches_cp_sat_random_costs_and_ineligible_pairs(self):
        rng = np.random.default_rng(42)
        for iteration in range(20):
            employees, clients, weights = scenario()
            # Exercise negative pair costs, leaving expensive pairs unassigned,
            # and clients with no eligible employee.
            weights["unassigned"] = 1
            weights["abnormality"] = 0
            if iteration % 2:
                clients.at[30, "ma_blacklist"] = [{"id": "e0"}, {"id": "e1"}]
            optimizer = Optimizer(employees, clients)
            optimizer.create_model(weights)
            costs = {pair: int(rng.integers(-2000000, 3000000)) for pair in optimizer.assignments}
            handler = optimizer.soft_constrained_handler
            handler.assignment_costs = costs
            optimizer.model.minimize(sum(optimizer.unassigned_clients) * 1000000 +
                                     sum(optimizer.assignments[pair] * cost for pair, cost in costs.items()))
            optimizer._assignment_objective = optimizer.model.objective_
            exact = optimizer.solve_model(backend="min-cost-flow")
            self.assertTrue(all(constraint.value() for constraint in optimizer.model.constraints))
            self.assertEqual(exact, optimizer.model.objective_value())
            cp_objective = optimizer.solve_model()
            self.assertEqual(exact, cp_objective)

    def test_flow_logging_and_extra_constraint_guard(self):
        employees, clients, weights = scenario()
        optimizer = Optimizer(employees, clients, RecordingForest())
        optimizer.create_model(weights)
        objective = optimizer.solve_model(backend="min-cost-flow")
        self.assertEqual(str(optimizer.model.status().exitstatus), "ExitStatus.OPTIMAL")
        contributions = optimizer.soft_constrained_handler.compute_per_client_objective_contributions()
        self.assertEqual(objective, sum(sum(row.values()) for row in contributions))
        optimizer.model += optimizer.assignments[0, 0] == 0
        with self.assertRaisesRegex(ValueError, "Modified constraints"):
            optimizer.solve_model(backend="min-cost-flow")

    def test_flow_empty_and_no_eligible_employees(self):
        employees, clients, weights = scenario()
        weights["abnormality"] = 0
        for employee_df, client_df, expected in [
            (employees.iloc[:0], clients, 200000000000),
            (employees, clients.iloc[:0], 0),
        ]:
            optimizer = Optimizer(employee_df, client_df)
            optimizer.create_model(weights)
            self.assertEqual(optimizer.solve_model(backend="min-cost-flow"), expected)

    def test_batch_order_choice_and_logged_objective(self):
        employees, clients, weights = scenario()
        forest = RecordingForest()
        optimizer = Optimizer(employees, clients, forest)
        optimizer.create_model(weights)
        objective = optimizer.solve_model()
        self.assertEqual(optimizer.get_solution_assignments()[0],
                         [{"ma": "e0", "klient": "c0"}, {"ma": "e1", "klient": "c1"}])
        contributions = optimizer.soft_constrained_handler.compute_per_client_objective_contributions()
        self.assertEqual(objective, sum(sum(row.values()) for row in contributions))
        self.assertEqual(len(forest.calls), 1)
        self.assertEqual(forest.calls[0].shape, (4, len(training_features)))
        np.testing.assert_array_equal(forest.calls[0][0, :4], [10, 2, 3, 4])
        # Exhaustive independent minimum over both complete matchings.
        expected = min(sum(weights["abnormality"] * round(float(forest.calls[0][i * 2 + j, 0]) / 100 * 1000000)
                           for i, j in enumerate(permutation))
                       for permutation in itertools.permutations(range(2)))
        self.assertEqual(objective, expected)

    def test_zero_weight_needs_no_forest_or_features(self):
        employees, clients, weights = scenario()
        weights["abnormality"] = 0
        optimizer = Optimizer(employees, clients)
        optimizer.create_model(weights)
        self.assertEqual(optimizer.learner_dataset, {})
        self.assertEqual(optimizer.solve_model(), 0)

    def test_missing_forest_fails_clearly(self):
        employees, clients, weights = scenario()
        with self.assertRaisesRegex(ValueError, "trained isolation forest"):
            Optimizer(employees, clients).create_model(weights)

    def test_batched_history_matches_single_updates(self):
        pairs = [{"ma": "e0", "klient": "c0"}, {"ma": "e0", "klient": "c1"}]
        clients = {"c0": {"schule": {"id": "s0"}}, "c1": {"schule": {"id": "s0"}}}
        expected = []
        for pair in pairs:
            expected = record_assignment(expected, pair["ma"], pair["klient"], "s0", "2026-01-01")
        actual = record_optimizer_assignments([], pairs, clients, "2026-01-01")
        self.assertEqual(actual, expected)
        self.assertEqual(record_optimizer_assignments(actual, pairs, clients, "2026-01-01"), expected)

    def test_indexed_distances_preserve_first_record_and_cutoff(self):
        distances = [dict(mitarbeiterin={"id": "e0"}, schule={"id": "local"}, einfachdistanzluft=value)
                     for value in [123, 456]]
        mapping = {"local": "s0"}
        processor = DataProcessor([], [], [], distances, [], mapping)
        clients = {"school": ["s0", "s0", "missing"]}
        self.assertEqual(create_commute_info("e0", clients, processor.distances, mapping),
                         create_commute_info("e0", clients, distances, mapping))

    def test_pairwise_statistics_and_empty_inputs(self):
        employees, clients, _ = scenario()
        employees.loc[20, "available_until"] = datetime(2026, 1, 9)
        clients.loc[40, "available_until"] = datetime(2026, 1, 2)
        gaps = [(e - c).days for e in employees.available_until for c in clients.available_until]
        np.testing.assert_allclose(compute_availability_gap_stats(employees, clients), [np.mean(gaps), np.std(gaps)])
        for function in [compute_availability_gap_stats, compute_time_window_stats, compute_travel_time_stats]:
            self.assertEqual(function(employees.iloc[:0], clients.iloc[:0]), (0, 1))


if __name__ == "__main__":
    unittest.main()
