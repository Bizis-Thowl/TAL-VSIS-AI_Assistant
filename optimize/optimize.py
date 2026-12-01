import cpmpy as cp
import pandas as pd
import json
from optimize.utils.is_eligible_pair import is_eligible_pair
from optimize.SoftConstraintHandler import SoftConstrainedHandler, scaling_factor
import logging
from utils.append_to_json_file import append_to_json_file
from utils.add_comment import add_ai_comment, add_employee_comment, add_customer_comment
import uuid
from time import perf_counter
from ortools.graph.python import min_cost_flow
from cpmpy.solvers.solver_interface import SolverStatus, ExitStatus
from typing import Dict
from datetime import datetime
from utils.base_availability import base_availability
from config import solver_time_limit_seconds, solver_num_workers, include_abnormality

logger = logging.getLogger(__name__)


class Optimizer:

    def __init__(
        self, employees: pd.DataFrame, clients: pd.DataFrame, abnormality_model=None
    ):
        # Define variables for employee self.assignments and client unassignment indicators
        self.assignments = {}
        self.unassigned_clients = []
        # Model instance
        self.model = cp.Model()
        self.abnormality_model = abnormality_model
        self.employees = employees.reset_index(drop=True)
        self.clients = clients.reset_index(drop=True)
        self._employees = self.employees.to_dict("records")
        self._clients = self.clients.to_dict("records")
        self._travel_times = [json.loads(emp["timeToSchool"]) for emp in self._employees]
        self.soft_constrained_handler = None

    def create_model(self, weights=None):

        self.learner_dataset = {}

        # Create decision variables and filter based on eligibility
        employee_vars = [[] for _ in self._employees]
        client_vars = [[] for _ in self._clients]
        needs_features = include_abnormality and (weights is None or weights.get("abnormality", 0))
        for i, emp in enumerate(self._employees):
            for j, client in enumerate(self._clients):
                if is_eligible_pair(emp, client, self._travel_times[i]):
                    # Define a binary variable for this assignment
                    self.assignments[(i, j)] = cp.boolvar(name=f"assign_E{i}_C{j}")
                    self.assignments[(i, j)].set_description(
                        f"E{i} is assigned to C{j}"
                    )
                    employee_vars[i].append(self.assignments[(i, j)])
                    client_vars[j].append(self.assignments[(i, j)])
                    if needs_features:
                        self.learner_dataset[(i, j)] = self.process_employee_client_pair(i, j)

        # print("learner_dataset: ", self.learner_dataset)

        # Create binary variables to represent unassigned clients
        for j in range(len(self.clients)):
            unassigned_var = cp.boolvar(name=f"unassigned_C{j}")
            unassigned_var.set_description(f"C{j} is not assigned")
            self.unassigned_clients.append(unassigned_var)

        # Primary Objective: Minimize the number of unassigned clients
        for j in range(len(self.clients)):
            self.model += [
                self.unassigned_clients[j]
                == 1
                - sum(client_vars[j])
            ]

        soft_constrained_handler = SoftConstrainedHandler(
            self.employees,
            self.clients,
            self.assignments,
            self.unassigned_clients,
            self.model,
            self.abnormality_model,
            self.learner_dataset,
            weights=weights
        )
        self.soft_constrained_handler = soft_constrained_handler
        self.model = soft_constrained_handler.set_up_objectives()

        # Constraints: Each employee and client can only be assigned once
        # Each employee can only be assigned to one client
        for i in range(len(self.employees)):
            self.model += [
                sum(employee_vars[i])
                <= 1
            ]

        # Client exclusivity already follows from its binary unassigned equation.
        self._assignment_constraints = tuple(self.model.constraints)
        self._assignment_objective = self.model.objective_

    def solve_model(self, min_objective_value=None, backend="cp-sat"):
        if backend == "min-cost-flow":
            if min_objective_value is not None:
                raise ValueError("Objective bounds require the cp-sat backend.")
            return self._solve_assignment_flow()
        if backend != "cp-sat":
            raise ValueError(f"Unknown optimization backend: {backend}")
        print(f"min objective: {min_objective_value}")
        if min_objective_value != None:
            # self.model = cp.Model(self.model.constraints)
            # print(f"objective value: {self.model.objective_value()}")
            # print(f"objective: {self.model.objective_}")
            self.model += self.model.objective_ > min_objective_value
        if self.model.solve(solver="ortools", time_limit=solver_time_limit_seconds,
                            num_search_workers=solver_num_workers):
            logger.info("Solution found: %s", self.model.status())
            print(f"Solution found: {self.model.status()}")
            try:
                print(f"new min objective value try: {self.model.objective_value()}")
            except:
                print(f"new min objective value except: {self.model.objective_}")
        else:
            logger.info("No feasible solution found.")
            print("No feasible solution found.")
            return None
        try:
            return self.model.objective_value()
        except Exception as e:
            print(f"Error: {e}")
            return self.model.objective_

    def _solve_assignment_flow(self):
        """Exact integer-cost solver for the unmodified one-to-one model.

        One unit of flow per client either follows an eligible employee edge
        or a direct unassigned edge. Capacities enforce the same hard constraints.
        """
        if (len(self.model.constraints) != len(self._assignment_constraints)
                or any(current is not original for current, original in
                       zip(self.model.constraints, self._assignment_constraints))
                or self.model.objective_ is not self._assignment_objective):
            raise ValueError("Modified constraints/objectives require the cp-sat backend.")
        started = perf_counter()
        flow = min_cost_flow.SimpleMinCostFlow()
        employee_count, client_count = len(self.employees), len(self.clients)
        source = employee_count + client_count
        sink = source + 1
        for i in range(employee_count):
            flow.add_arc_with_capacity_and_unit_cost(source, i, 1, 0)
        pair_arcs = {}
        for pair, cost in self.soft_constrained_handler.assignment_costs.items():
            if int(cost) != cost:
                raise ValueError("Minimum-cost flow requires integer weighted costs.")
            i, j = pair
            pair_arcs[pair] = flow.add_arc_with_capacity_and_unit_cost(
                i, employee_count + j, 1, int(cost))
        unassigned_cost = self.soft_constrained_handler.weights["unassigned"] * scaling_factor
        if int(unassigned_cost) != unassigned_cost:
            raise ValueError("Minimum-cost flow requires integer weighted costs.")
        unassigned_arcs = []
        for j in range(client_count):
            node = employee_count + j
            unassigned_arcs.append(flow.add_arc_with_capacity_and_unit_cost(
                source, node, 1, int(unassigned_cost)))
            flow.add_arc_with_capacity_and_unit_cost(node, sink, 1, 0)
        flow.set_node_supply(source, client_count)
        flow.set_node_supply(sink, -client_count)
        status = flow.solve()
        if status != flow.OPTIMAL:
            raise RuntimeError(f"Minimum-cost flow failed: {status}")
        # Populate the same CPMpy variables read by assignment and fairness logging.
        for pair, variable in self.assignments.items():
            variable._value = bool(flow.flow(pair_arcs[pair]))
        for j, variable in enumerate(self.unassigned_clients):
            variable._value = bool(flow.flow(unassigned_arcs[j]))
        objective = int(flow.optimal_cost())
        self.solution_backend = "min-cost-flow"
        self.model.cpm_status = SolverStatus("min-cost-flow")
        self.model.cpm_status.exitstatus = ExitStatus.OPTIMAL
        self.model.cpm_status.runtime = perf_counter() - started
        print(f"Solution found: {self.model.status()} (min-cost-flow)")
        return objective

    def get_solution_assignments(self):
        assigned_pairs = []
        for (i, j), var in self.assignments.items():
            if var.value() == 1:
                assigned_pairs.append(
                    {
                        "ma": self.employees.iloc[i]["id"],
                        "klient": self.clients.iloc[j]["id"],
                    }
                )

        unassigned_clients_list = [
            self.clients.iloc[j]["id"]
            for j in range(len(self.clients))
            if self.unassigned_clients[j].value() == 1
        ]
        return assigned_pairs, unassigned_clients_list

    def process_results(self):
        store_dict = {
            "assigned_pairs": None,
            "unassigned_clients": None,
            "avg_travel_time": None,
            "avg_priority": None,
        }
        assigned_pairs, unassigned_clients_list = self.get_solution_assignments()
        for pair in assigned_pairs:
            print(
                f"Employee {pair['ma']} assigned to Client {pair['klient']}"
            )

        print("\nUnassigned Clients:")
        print(unassigned_clients_list)
        store_dict["assigned_pairs"] = assigned_pairs
        store_dict["unassigned_clients"] = unassigned_clients_list

        # Display total travel time and time window difference for the optimal solution
        total_travel_time = [
            var.value()
            * json.loads(self.employees.iloc[i]["timeToSchool"])[
                self.clients.iloc[j]["school"]
            ]
            for (i, j), var in self.assignments.items()
            if var.value() == 1
        ]
        # total_priority = [var.value() * self.clients.iloc[j]["priority"] for (i, j), var in self.assignments.items() if var.value() == 1]
        total_priority = [
            self.clients.to_dict()["priority"][j]
            for (i, j), var in self.assignments.items()
            if var.value() == 1
        ]
        total_time_window_diff = []

        for (i, j), var in self.assignments.items():
            if var.value() == 1:
                availability_end = self.employees.iloc[i]["availability"][1]
                kl_time_window = self.clients.iloc[j]["timeWindow"]
                if kl_time_window is None:
                    time_window_end = availability_end
                else:
                    time_window_end = kl_time_window[1]
                diff = var.value() * availability_end - time_window_end
                total_time_window_diff.append(diff)

        print(f"travel times: {total_travel_time}")
        # print(f"window diff times: {total_time_window_diff}")
        print("\nTotal Travel Time:", sum(total_travel_time))
        # print("Total Time Window Difference:", sum(total_time_window_diff))

        if len(assigned_pairs) > 0:
            store_dict["avg_travel_time"] = sum(total_travel_time) / len(assigned_pairs)
            print(total_priority)
            store_dict["avg_priority"] = sum(total_priority) / len(assigned_pairs)

        recommendation_id = self._calculate_unique_recommendation_id()

        if len(assigned_pairs) > 0:
            add_ai_comment(
                recommendation_id,
                f"Ø Luftlinie: {(store_dict['avg_travel_time'] / 1000):.2f} km",
            )
            # add_ai_comment(recommendation_id, f"Ø Prio: {store_dict['avg_priority']:.2f}")
        else:
            add_ai_comment(recommendation_id, "Keine Zuordnungen gefunden.")

        append_to_json_file(store_dict, "recommendations.json")

        return assigned_pairs, recommendation_id

    def _calculate_unique_recommendation_id(self):

        return uuid.uuid4()

    def process_employee_client_pair(self, emp_idx: int, client_idx: int) -> Dict:
        """
        Process a single employee-client pair and store their features if they are a valid match.

        Args:
            emp_idx: Index of the employee in the employees DataFrame
            client_idx: Index of the client in the clients DataFrame
        """
        emp = self._employees[emp_idx]
        client = self._clients[client_idx]

        # convert emp["available_until"] to a human readable format, such as 01.01.2025
        available_until_ma = (
            emp["available_until"]
            if emp["available_until"] is not None
            else "unbekannt"
        )
        available_until_client = (
            client["available_until"]
            if client["available_until"] is not None
            else "unbekannt"
        )

        if available_until_ma is not None and available_until_client is not None:
            availability_gap = (available_until_ma - available_until_client)
        else:
            availability_gap = None

        return {
            "timeToSchool": self._travel_times[emp_idx].get(client["school"]),
            "cl_experience": emp["cl_experience"].get(client["id"], 0),
            "short_term_cl_experience": emp["short_term_cl_experience"].get(client["id"], 0),
            "school_experience": emp["school_experience"].get(client["school"], 0),
            "priority": client["priority"],
            "ma_availability": emp["availability"][1] > client["timeWindow"][1] if client["timeWindow"] is not None else False,
            "mobility": emp["hasCar"],
            "geschlecht_relevant": client["requiredSex"] != None,
            "qualifications_met": all(
                e in emp["qualifications"] for e in client["neededQualifications"]
            ),
            "availability_gap": availability_gap.days,
        }
