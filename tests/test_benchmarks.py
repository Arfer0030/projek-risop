"""Automated unit and benchmark validation tests for Cloud-Fog Hungarian solver."""

from __future__ import annotations

import ast
from pathlib import Path
import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment

from solver import (
    dynamic_queue_hungarian,
    explicit_hungarian_solver,
    fcfs_dispatcher,
    generate_random_workload,
    get_scenario_1_3x3,
    get_scenario_2_20x20,
    min_min_heuristic,
)


def test_no_black_box_solver_in_production_modules() -> None:
    """Ensure production solver modules do not import scipy or other black-box solvers."""
    solver_dir = Path(__file__).resolve().parent.parent / "solver"
    forbidden = ("scipy", "ortools", "pulp", "cvxpy")
    for py_file in solver_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not any(f in alias.name.lower() for f in forbidden), (
                        f"Black-box import {alias.name} ditemukan di {py_file.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not any(f in node.module.lower() for f in forbidden), (
                    f"Black-box import {node.module} ditemukan di {py_file.name}"
                )


def test_scenario_1_3x3_exact_benchmark() -> None:
    """Validate Scenario 1 (3x3) from Akintoye & Bagula (2019), Tables 1-7."""
    tasks, vms = get_scenario_1_3x3()
    res = dynamic_queue_hungarian(tasks, vms)

    expected_pt = np.array(
        [
            [100.0, 40.0, 80.0],
            [200.0, 80.0, 160.0],
            [300.0, 120.0, 240.0],
        ]
    )
    assert len(res.batch_traces) == 1
    assert np.allclose(res.batch_traces[0].hungarian_trace.initial_pt, expected_pt)
    assert res.total_execution_time == pytest.approx(380.0, abs=1e-9)
    assert res.total_execution_time_rounded == 380
    assert res.makespan == pytest.approx(160.0, abs=1e-9)

    mapping = {rec["task_id"]: (rec["vm_id"], rec["exec_time_sec"]) for rec in res.assignment_records}
    assert mapping["C0"] == ("VM1", pytest.approx(100.0))
    assert mapping["C1"] == ("VM3", pytest.approx(160.0))
    assert mapping["C2"] == ("VM2", pytest.approx(120.0))


def test_scenario_2_20x20_job1_exact_benchmark() -> None:
    """Validate Scenario 2 (20x20 Job 1) from Akintoye & Bagula (2019), Tables 13-14."""
    tasks, vms = get_scenario_2_20x20("Job 1")
    hung_res = dynamic_queue_hungarian(tasks, vms)
    fcfs_res = fcfs_dispatcher(tasks, vms)

    assert hung_res.total_execution_time_rounded == 3201
    assert fcfs_res.total_execution_time_rounded == 7356
    assert hung_res.total_execution_time == pytest.approx(3201.9285289873524, abs=1e-6)
    assert fcfs_res.total_execution_time == pytest.approx(7357.556022408963, abs=1e-6)

    expected_vm_indices = [5, 9, 15, 2, 16, 18, 1, 13, 19, 6, 0, 10, 4, 7, 17, 8, 3, 11, 12, 14]
    actual_vm_indices = [int(rec["vm_index"]) for rec in hung_res.assignment_records]
    assert actual_vm_indices == expected_vm_indices


@pytest.mark.parametrize(
    "job_name,expected_rounded",
    [
        ("Job 1", 3201),
        ("Job 2", 2783),
        ("Job 3", 3759),
        ("Job 4", 4425),
        ("Job 5", 3146),
    ],
)
def test_scenario_2_all_jobs_match_oracle_and_paper(job_name: str, expected_rounded: int) -> None:
    """Verify Jobs 1-5 match both Akintoye & Bagula Table 14 and scipy oracle."""
    tasks, vms = get_scenario_2_20x20(job_name)
    res = dynamic_queue_hungarian(tasks, vms)

    pt = np.array([[t.length_mi / vm.mips for vm in vms] for t in tasks], dtype=float)
    r_ref, c_ref = linear_sum_assignment(pt)
    oracle_sum = float(pt[r_ref, c_ref].sum())

    assert res.total_execution_time == pytest.approx(oracle_sum, abs=1e-6)
    assert res.total_execution_time_rounded == expected_rounded


def test_explicit_hungarian_random_and_degenerate_matrices() -> None:
    """Cross-check explicit solver on random, all-zero, tied, and non-square-padded matrices."""
    rng = np.random.default_rng(12345)
    for size in [1, 2, 4, 7, 12, 20]:
        for _ in range(5):
            mat = rng.uniform(0.1, 500.0, size=(size, size))
            assignments, trace = explicit_hungarian_solver(mat)
            rows = [r for r, _ in assignments]
            cols = [c for _, c in assignments]
            assert sorted(rows) == list(range(size))
            assert sorted(cols) == list(range(size))

            explicit_cost = sum(mat[r, c] for r, c in assignments)
            r_ref, c_ref = linear_sum_assignment(mat)
            oracle_cost = float(mat[r_ref, c_ref].sum())
            assert explicit_cost == pytest.approx(oracle_cost, abs=1e-6)
            assert trace.iterations[-1].is_optimal is True
            assert trace.iterations[-1].num_lines == size

    # Degenerate all-equal matrix
    equal_mat = np.full((5, 5), 42.0)
    assignments, trace = explicit_hungarian_solver(equal_mat)
    assert len(assignments) == 5
    assert sum(equal_mat[r, c] for r, c in assignments) == pytest.approx(210.0)
    assert trace.iterations[-1].num_lines == 5


def test_multi_batch_and_dummy_padding_invariants() -> None:
    """Verify LBCC-Hung, Min-Min, and FCFS allocate all tasks cleanly when T > V and T < V."""
    # Case T > V with partial last batch (14 tasks, 4 VMs -> 4 batches, last has 2 dummy rows)
    tasks_gt, vms_4 = generate_random_workload(
        num_tasks=14,
        vm_speeds=[10.0, 15.0, 20.0, 25.0],
        seed=7,
    )
    for algo in (dynamic_queue_hungarian, min_min_heuristic, fcfs_dispatcher):
        res = algo(tasks_gt, vms_4)
        assigned_ids = [t.task_id for tlist in res.assigned_tasks.values() for t in tlist]
        assert sorted(assigned_ids) == sorted(t.task_id for t in tasks_gt)
        assert res.makespan == pytest.approx(float(np.max(res.busy_times)))
        assert res.throughput == pytest.approx(sum(t.length_mi for t in tasks_gt) / res.makespan)
        assert 0.0 <= res.vmud <= 1.0

    hung_res = dynamic_queue_hungarian(tasks_gt, vms_4)
    assert len(hung_res.batch_traces) == 4
    assert len(hung_res.batch_traces[-1].real_assignments) == 2

    # Case T < V (3 tasks, 5 VMs -> 2 dummy rows in single batch)
    tasks_lt, vms_5 = generate_random_workload(
        num_tasks=3,
        vm_speeds=[10.0, 15.0, 20.0, 25.0, 30.0],
        seed=9,
    )
    res_lt = dynamic_queue_hungarian(tasks_lt, vms_5)
    assigned_lt = [t.task_id for tlist in res_lt.assigned_tasks.values() for t in tlist]
    assert sorted(assigned_lt) == sorted(t.task_id for t in tasks_lt)
    assert len(res_lt.batch_traces) == 1
    assert len(res_lt.batch_traces[0].real_assignments) == 3
