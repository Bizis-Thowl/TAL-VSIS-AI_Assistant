import numpy as np
import json

def _stats(values):
    return (float(np.mean(values)), float(np.std(values))) if len(values) else (0, 1)


def compute_availability_gap_stats(employees, clients):
    # Variance of all pairwise differences: Var(E-C) = Var(E) + Var(C).
    if employees.empty or clients.empty:
        return 0, 1
    employee_days = employees["available_until"].to_numpy(dtype="datetime64[D]").astype(float)
    client_days = clients["available_until"].to_numpy(dtype="datetime64[D]").astype(float)
    return float(employee_days.mean() - client_days.mean()), float(np.sqrt(employee_days.var() + client_days.var()))


def compute_travel_time_stats(employees, clients):
    schools = clients["school"].tolist()
    travel_times = []
    for encoded in employees["timeToSchool"]:
        distances = json.loads(encoded) if isinstance(encoded, str) else encoded
        travel_times.extend(distances.get(school, 0) for school in schools)
    return _stats(travel_times)


def compute_short_term_client_experience_stats(employees):
    """Compute mean and standard deviation of short term client experience scores."""
    short_term_client_experience_scores = []
    for i, ma in employees.iterrows():
        short_term_client_experience_scores.extend(ma["short_term_cl_experience"].values())
    
    return (np.mean(short_term_client_experience_scores), (
        np.std(short_term_client_experience_scores))) if short_term_client_experience_scores else (0, 1)
    
def compute_client_experience_stats(employees):
    """Compute mean and standard deviation of client experience scores."""
    client_experience_scores = []
    for i, ma in employees.iterrows():
        client_experience_scores.extend(ma["cl_experience"].values())
    return (np.mean(client_experience_scores), (
        np.std(client_experience_scores))) if client_experience_scores else (0, 1)
    
def compute_school_experience_stats(employees):
    """Compute mean and standard deviation of school experience scores."""
    school_experience_scores = []
    for i, ma in employees.iterrows():
        school_experience_scores.extend(ma["school_experience"].values())
    return (np.mean(school_experience_scores), (
        np.std(school_experience_scores))) if school_experience_scores else (0, 1)

def compute_time_window_stats(employees, clients):
    employee_ends = [availability[1] for availability in employees["availability"]]
    client_ends = [window[1] for window in clients["timeWindow"] if window is not None]
    if not employee_ends or not client_ends:
        return 0, 1
    return float(np.mean(employee_ends) - np.mean(client_ends)), float(np.sqrt(np.var(employee_ends) + np.var(client_ends)))


def compute_priority_stats(clients):
    return _stats(clients["priority"].tolist())
