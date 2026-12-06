"""Performance metric evaluator for Cloud-Fog task scheduling."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
import numpy as np
from .models import BatchTrace, SimulationResult, Task, VirtualMachine


def _round_half_up(value: float) -> int:
    """Round half up to match standard CloudSim/Java integer table reporting."""
    return int(Decimal(str(value)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def evaluate_schedule(
    algorithm_name: str,
    tasks: list[Task],
    vms: list[VirtualMachine],
    assigned_tasks: dict[int, list[Task]],
    assignment_records: list[dict[str, object]],
    batch_traces: list[BatchTrace] | None = None,
) -> SimulationResult:
    """Compute Busy_Time_v, Makespan, Throughput, VMUD, and total processing times."""
    n = len(vms)
    busy_times = np.array(
        [
            sum(task.length_mi for task in assigned_tasks[v_idx]) / vms[v_idx].mips
            for v_idx in range(n)
        ],
        dtype=float,
    )
    makespan = float(np.max(busy_times)) if n > 0 else 0.0
    total_mi = float(sum(task.length_mi for task in tasks))
    throughput = float(total_mi / makespan) if makespan > 0.0 else 0.0

    if makespan > 0.0:
        vm_utilizations = busy_times / makespan
    else:
        vm_utilizations = np.zeros(n, dtype=float)

    u_mean = float(np.mean(vm_utilizations)) if n > 0 else 0.0
    vmud = float(np.sqrt(np.mean((vm_utilizations - u_mean) ** 2))) if n > 0 else 0.0

    total_exec_float = float(
        sum(float(rec["exec_time_sec"]) for rec in assignment_records)
    )
    total_exec_rounded = int(
        sum(_round_half_up(float(rec["exec_time_sec"])) for rec in assignment_records)
    )

    return SimulationResult(
        algorithm_name=algorithm_name,
        vms=vms,
        tasks=tasks,
        assigned_tasks=assigned_tasks,
        busy_times=busy_times,
        makespan=makespan,
        throughput=throughput,
        vm_utilizations=vm_utilizations,
        vmud=vmud,
        total_execution_time=total_exec_float,
        total_execution_time_rounded=total_exec_rounded,
        assignment_records=assignment_records,
        batch_traces=batch_traces or [],
    )
