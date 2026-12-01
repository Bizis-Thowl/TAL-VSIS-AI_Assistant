import numpy as np
import json
from learning.model import AbnormalityModel

# To ensure that the minimized value is high and can be converted to ints for using it to set constraints
scaling_factor = 1000000

from config import include_abnormality, training_features

from optimize.soft_constraint_handling.stat_computations import (
    compute_travel_time_stats,
    compute_time_window_stats,
    compute_priority_stats,
    compute_availability_gap_stats,
    compute_short_term_client_experience_stats,
    compute_client_experience_stats,
    compute_school_experience_stats,
)


class SoftConstrainedHandler:
    def __init__(
        self,
        employees,
        clients,
        assignments,
        unassigned_clients,
        model,
        abnormality_model: AbnormalityModel,
        learner_dataset=None,
        weights=None,
    ):
        self.employees = employees
        self.clients = clients
        self._employees = employees.to_dict("records")
        self._clients = clients.to_dict("records")
        self._travel_times = [json.loads(emp["timeToSchool"]) if isinstance(emp["timeToSchool"], str) else emp["timeToSchool"] for emp in self._employees]
        self.assignments = assignments
        self.unassigned_clients = unassigned_clients
        self.model = model
        self.learner_dataset = learner_dataset
        self.abnormality_model = abnormality_model

        # Compute feature statistics for standardization
        self.travel_time_mean, self.travel_time_std = compute_travel_time_stats(
            self.employees, self.clients
        )
        self.time_window_mean, self.time_window_std = compute_time_window_stats(
            self.employees, self.clients
        )
        self.priority_mean, self.priority_std = compute_priority_stats(self.clients)
        self.availability_gap_mean, self.availability_gap_std = (
            compute_availability_gap_stats(self.employees, self.clients)
        )
        (
            self.short_term_client_experience_mean,
            self.short_term_client_experience_std,
        ) = compute_short_term_client_experience_stats(self.employees)
        self.client_experience_mean, self.client_experience_std = (
            compute_client_experience_stats(self.employees)
        )
        self.school_experience_mean, self.school_experience_std = (
            compute_school_experience_stats(self.employees)
        )

        # Weights for each objective (default values if not provided)
        self.weights = weights or {
            "unassigned": 1000,
            "travel_time": 30,
            "time_window": 10,
            "priority": 1000,
            "abnormality": 200,
            # "client_experience": 1000,
            # "school_experience": 333,
            # "short_term_client_experience": 1000,
            "client_experience": 300,
            "school_experience": 100,
            "short_term_client_experience": 300,
            "availability_gap": 100,
        }
        self.include_abnormality = include_abnormality and bool(self.weights.get("abnormality", 0))
        self._abnormality_scores = {}
        if self.include_abnormality and self.assignments:
            if self.abnormality_model is None:
                raise ValueError("An active abnormality weight requires a trained isolation forest.")
            pairs = list(self.assignments)
            # Explicit feature order must match training, regardless of dict order.
            features = np.asarray([
                [self.learner_dataset[pair][name] for name in training_features]
                for pair in pairs
            ], dtype=np.float32)
            scores = self.abnormality_model.score_samples(features)
            self._abnormality_scores = {
                pair: -int(round(float(score) * scaling_factor))
                for pair, score in zip(pairs, scores)
            }

    def _compute_abnormality(self, i, j):
        """Compute abnormality of employee-client pair."""
        return self._abnormality_scores[(i, j)]

    def _compute_short_term_client_experience(self, i, j):
        """Compute short term client experience score for assignment (i,j)."""
        employee = self._employees[i]
        client_id = self._clients[j]["id"]
        short_term_experience = employee["short_term_cl_experience"].get(
            client_id, 0
        )
        normalized_experience = self._normalize(
            short_term_experience,
            self.short_term_client_experience_mean,
            self.short_term_client_experience_std,
        )
        scaled_experience = int(round(-normalized_experience * scaling_factor))
        return self.assignments[(i, j)] * scaled_experience

    def _compute_client_experience(self, i, j):
        """Compute client experience score for assignment (i,j)."""
        employee = self._employees[i]
        client_id = self._clients[j]["id"]
        client_experience = employee["cl_experience"].get(client_id, 0)
        normalized_experience = self._normalize(
            client_experience, self.client_experience_mean, self.client_experience_std
        )
        scaled_experience = int(round(-normalized_experience * scaling_factor))
        return self.assignments[(i, j)] * scaled_experience

    def _compute_school_experience(self, i, j):
        """Compute school experience score for assignment (i,j)."""
        employee = self._employees[i]
        client_school = self._clients[j]["school"]
        school_experience = employee["school_experience"].get(
            client_school, 0
        )
        normalized_experience = self._normalize(
            school_experience, self.school_experience_mean, self.school_experience_std
        )
        scaled_experience = int(round(-normalized_experience * scaling_factor))
        return self.assignments[(i, j)] * scaled_experience

    def _normalize(self, value, mean, std):
        """Normalize value using z-score normalization."""
        return (value - mean) / std if std > 0 else 0

    def _get_travel_time_term(self, i, j):
        """Normalized travel time term for assignment (i,j)."""
        employee = self._employees[i]
        client_school = self._clients[j]["school"]
        time_to_school = self._travel_times[i].get(client_school, 0)
        normalized_time = self._normalize(
            time_to_school, self.travel_time_mean, self.travel_time_std
        )

        # Scale and round to integer
        scaled_time = int(round(normalized_time * scaling_factor))

        return self.assignments[(i, j)] * scaled_time

    def _get_time_window_diff_term(self, i, j):
        """Normalized time window difference term for assignment (i,j)."""
        employee_avail_end = self._employees[i]["availability"][1]
        client_time_window = self._clients[j]["timeWindow"]

        if client_time_window is None:
            return 0  # No penalty if client has no time window

        client_time_end = client_time_window[1]
        time_diff = employee_avail_end - client_time_end
        normalized_diff = self._normalize(
            time_diff, self.time_window_mean, self.time_window_std
        )

        # Scale and round to integer
        scaled_diff = int(round(normalized_diff * scaling_factor))

        return self.assignments[(i, j)] * scaled_diff

    def _get_priority_term(self, i, j):
        """Normalized priority term for assignment (i,j)."""
        client_priority = self._clients[j]["priority"]
        normalized_priority = self._normalize(
            client_priority, self.priority_mean, self.priority_std
        )

        # Scale and round to integer
        scaled_priority = int(round(normalized_priority * scaling_factor))

        return self.assignments[(i, j)] * scaled_priority

    def _compute_availability_gap(self, i, j):
        """Availability gap term for assignment (i,j)."""
        employee = self._employees[i]
        client = self._clients[j]
        availability_gap = employee["available_until"] - client["available_until"]
        normalized_gap = self._normalize(
            availability_gap.days, self.availability_gap_mean, self.availability_gap_std
        )
        scaled_gap = int(round(-normalized_gap * scaling_factor))
        return self.assignments[(i, j)] * scaled_gap

    def _compute_unassigned_objective(self):
        """Objective 1: Minimize unassigned clients."""
        return (
            self.weights["unassigned"] * sum(self.unassigned_clients) * scaling_factor
        )

    def _compute_travel_time_objective(self):
        """Objective 2: Minimize total normalized travel time."""
        return self.weights["travel_time"] * sum(
            self._get_travel_time_term(i, j) for (i, j) in self.assignments
        )

    def _compute_time_window_objective(self):
        """Objective 3: Minimize total time window differences."""
        return self.weights["time_window"] * sum(
            self._get_time_window_diff_term(i, j) for (i, j) in self.assignments
        )

    def _compute_priority_objective(self):
        """Objective 4: Minimize total priority scores of assigned clients."""
        return self.weights["priority"] * sum(
            self._get_priority_term(i, j) for (i, j) in self.assignments
        )

    def _compute_abnormality_objective(self):
        """Objective 5: Minimize total abnormality scores of assigned clients."""
        return self.weights["abnormality"] * sum(
            self.assignments[(i, j)] * self._compute_abnormality(i, j)
            for (i, j) in self.assignments
        )

    def _compute_client_experience_objective(self):
        """Objective 6: Minimize total client experience scores."""
        return self.weights["client_experience"] * sum(
            self._compute_client_experience(i, j) for (i, j) in self.assignments
        )

    def _compute_school_experience_objective(self):
        """Objective 7: Minimize total school experience scores."""
        return self.weights["school_experience"] * sum(
            self._compute_school_experience(i, j) for (i, j) in self.assignments
        )

    def _compute_short_term_client_experience_objective(self):
        """Objective 8: Minimize total short term client experience scores."""
        return self.weights["short_term_client_experience"] * sum(
            self._compute_short_term_client_experience(i, j)
            for (i, j) in self.assignments
        )

    def _compute_availability_gap_objective(self):
        """Objective 9: Minimize total availability gaps."""
        return self.weights["availability_gap"] * sum(
            self._compute_availability_gap(i, j) for (i, j) in self.assignments
        )

    def _scaled_travel_time(self, i, j):
        employee = self._employees[i]
        client_school = self._clients[j]["school"]
        time_to_school = self._travel_times[i].get(client_school, 0)
        normalized_time = self._normalize(
            time_to_school, self.travel_time_mean, self.travel_time_std
        )
        return int(round(normalized_time * scaling_factor))

    def _scaled_time_window_diff(self, i, j):
        employee_avail_end = self._employees[i]["availability"][1]
        client_time_window = self._clients[j]["timeWindow"]
        if client_time_window is None:
            return 0
        client_time_end = client_time_window[1]
        time_diff = employee_avail_end - client_time_end
        normalized_diff = self._normalize(
            time_diff, self.time_window_mean, self.time_window_std
        )
        return int(round(normalized_diff * scaling_factor))

    def _scaled_priority(self, i, j):
        client_priority = self._clients[j]["priority"]
        normalized_priority = self._normalize(
            client_priority, self.priority_mean, self.priority_std
        )
        return int(round(normalized_priority * scaling_factor))

    def _scaled_client_experience(self, i, j):
        employee = self._employees[i]
        client_id = self._clients[j]["id"]
        client_experience = employee["cl_experience"].get(client_id, 0)
        normalized_experience = self._normalize(
            client_experience, self.client_experience_mean, self.client_experience_std
        )
        return int(round(-normalized_experience * scaling_factor))

    def _scaled_school_experience(self, i, j):
        employee = self._employees[i]
        client_school = self._clients[j]["school"]
        school_experience = employee["school_experience"].get(client_school, 0)
        normalized_experience = self._normalize(
            school_experience, self.school_experience_mean, self.school_experience_std
        )
        return int(round(-normalized_experience * scaling_factor))

    def _scaled_short_term_client_experience(self, i, j):
        employee = self._employees[i]
        client_id = self._clients[j]["id"]
        short_term_experience = employee["short_term_cl_experience"].get(client_id, 0)
        normalized_experience = self._normalize(
            short_term_experience,
            self.short_term_client_experience_mean,
            self.short_term_client_experience_std,
        )
        return int(round(-normalized_experience * scaling_factor))

    def _scaled_availability_gap(self, i, j):
        employee = self._employees[i]
        client = self._clients[j]
        availability_gap = employee["available_until"] - client["available_until"]
        normalized_gap = self._normalize(
            availability_gap.days, self.availability_gap_mean, self.availability_gap_std
        )
        return int(round(-normalized_gap * scaling_factor))

    def _scaled_abnormality(self, i, j):
        return self._compute_abnormality(i, j)

    def _find_assigned_employee_index(self, client_idx):
        for i in range(len(self.employees)):
            if (i, client_idx) in self.assignments:
                if self.assignments[(i, client_idx)].value() == 1:
                    return i
        return None

    def _objective_keys(self):
        keys = [
            "unassigned",
            "travel_time",
            "time_window",
            "priority",
            "client_experience",
            "school_experience",
            "short_term_client_experience",
            "availability_gap",
        ]
        if self.include_abnormality:
            keys.append("abnormality")
        return keys

    def _soft_contributions_for_pair(self, i, j):
        client_contrib = {key: 0 for key in self._objective_keys()}
        client_contrib["travel_time"] = (
            self.weights["travel_time"] * self._scaled_travel_time(i, j)
        )
        client_contrib["time_window"] = (
            self.weights["time_window"] * self._scaled_time_window_diff(i, j)
        )
        client_contrib["priority"] = (
            self.weights["priority"] * self._scaled_priority(i, j)
        )
        client_contrib["client_experience"] = (
            self.weights["client_experience"] * self._scaled_client_experience(i, j)
        )
        client_contrib["school_experience"] = (
            self.weights["school_experience"] * self._scaled_school_experience(i, j)
        )
        client_contrib["short_term_client_experience"] = (
            self.weights["short_term_client_experience"]
            * self._scaled_short_term_client_experience(i, j)
        )
        client_contrib["availability_gap"] = (
            self.weights["availability_gap"] * self._scaled_availability_gap(i, j)
        )
        if self.include_abnormality:
            client_contrib["abnormality"] = (
                self.weights["abnormality"] * self._scaled_abnormality(i, j)
            )
        return client_contrib

    def compute_per_client_objective_contributions_for_pairs(
        self, assigned_pairs
    ):
        assignment_by_client = {pair["klient"]: pair["ma"] for pair in assigned_pairs}
        ma_id_to_idx = {
            self._employees[i]["id"]: i for i in range(len(self.employees))
        }

        contributions = []
        for j in range(len(self.clients)):
            client_contrib = {key: 0 for key in self._objective_keys()}
            client_id = self._clients[j]["id"]
            assigned_ma_id = assignment_by_client.get(client_id)
            if assigned_ma_id is None:
                client_contrib["unassigned"] = (
                    self.weights["unassigned"] * scaling_factor
                )
            else:
                employee_idx = ma_id_to_idx.get(assigned_ma_id)
                if employee_idx is not None and (employee_idx, j) in self.assignments:
                    pair_contrib = self._soft_contributions_for_pair(employee_idx, j)
                    client_contrib.update(pair_contrib)
            contributions.append(client_contrib)
        return contributions

    def compute_per_client_objective_contributions(self):
        contributions = []
        for j in range(len(self.clients)):
            client_contrib = {key: 0 for key in self._objective_keys()}
            if self.unassigned_clients[j].value() == 1:
                client_contrib["unassigned"] = (
                    self.weights["unassigned"] * scaling_factor
                )
            else:
                employee_idx = self._find_assigned_employee_index(j)
                if employee_idx is not None:
                    client_contrib.update(
                        self._soft_contributions_for_pair(employee_idx, j)
                    )
            contributions.append(client_contrib)
        return contributions

    def set_up_objectives(self):
        """Combine and set all optimization objectives in the model."""
        # One linear coefficient per assignment; omit inactive objectives entirely.
        total_objective = self._compute_unassigned_objective()
        scalers = {
            "travel_time": self._scaled_travel_time,
            "time_window": self._scaled_time_window_diff,
            "priority": self._scaled_priority,
            "client_experience": self._scaled_client_experience,
            "school_experience": self._scaled_school_experience,
            "short_term_client_experience": self._scaled_short_term_client_experience,
            "availability_gap": self._scaled_availability_gap,
        }
        if self.include_abnormality:
            scalers["abnormality"] = self._scaled_abnormality
        active = [(self.weights[key], scaler) for key, scaler in scalers.items()
                  if self.weights.get(key, 0)]
        self.assignment_costs = {}
        for (i, j), variable in self.assignments.items():
            coefficient = sum(weight * scaler(i, j) for weight, scaler in active)
            self.assignment_costs[(i, j)] = coefficient
            if coefficient:
                total_objective += variable * coefficient
        self.model.minimize(total_objective)
        return self.model
