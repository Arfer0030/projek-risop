"""Baseline scheduling algorithms: FCFS and Min-Min Heuristic."""

from __future__ import annotations

import numpy as np

from .metrics import evaluate_schedule
from .models import SimulationResult, Task, VirtualMachine


def fcfs_dispatcher(
    tasks: list[Task],
    vms: list[VirtualMachine],
) -> SimulationResult:
    """Assign tasks sequentially in arrival order using modulo round-robin."""
    if not tasks:
        raise ValueError("Daftar tugas tidak boleh kosong.")
    if not vms:
        raise ValueError("Daftar VM tidak boleh kosong.")

    n = len(vms)
    q_load = np.zeros(n, dtype=float)
    assigned_tasks: dict[int, list[Task]] = {v_idx: [] for v_idx in range(n)}
    assignment_records: list[dict[str, object]] = []

    for i, task in enumerate(tasks):
        v_idx = i % n
        vm = vms[v_idx]
        q_prev = float(q_load[v_idx])
        ct_val = (q_prev + task.length_mi) / vm.mips
        exec_only = task.length_mi / vm.mips

        assigned_tasks[v_idx].append(task)
        q_load[v_idx] += task.length_mi

        assignment_records.append(
            {
                "batch": (i // n) + 1,
                "task_id": task.task_id,
                "task_length_mi": task.length_mi,
                "vm_id": vm.vm_id,
                "vm_index": v_idx,
                "vm_mips": vm.mips,
                "q_before_mi": q_prev,
                "completion_time_sec": ct_val,
                "exec_time_sec": exec_only,
            }
        )

    return evaluate_schedule(
        algorithm_name="FCFS",
        tasks=tasks,
        vms=vms,
        assigned_tasks=assigned_tasks,
        assignment_records=assignment_records,
    )


def min_min_heuristic(
    tasks: list[Task],
    vms: list[VirtualMachine],
) -> SimulationResult:
    """Iteratively assign the (task, VM) pair with global minimum completion time."""
    if not tasks:
        raise ValueError("Daftar tugas tidak boleh kosong.")
    if not vms:
        raise ValueError("Daftar VM tidak boleh kosong.")

    n = len(vms)
    vm_mips = np.array([vm.mips for vm in vms], dtype=float)
    q_load = np.zeros(n, dtype=float)
    assigned_tasks: dict[int, list[Task]] = {v_idx: [] for v_idx in range(n)}
    remaining = list(tasks)
    assignment_records: list[dict[str, object]] = []
    step = 0

    while remaining:
        step += 1
        task_lengths = np.array([t.length_mi for t in remaining], dtype=float)
        ct_matrix = (q_load[None, :] + task_lengths[:, None]) / vm_mips[None, :]
        flat_idx = int(np.argmin(ct_matrix))
        t_idx, v_idx = divmod(flat_idx, n)

        chosen_task = remaining.pop(t_idx)
        chosen_vm = vms[v_idx]
        q_prev = float(q_load[v_idx])
        ct_val = float(ct_matrix[t_idx, v_idx])
        exec_only = chosen_task.length_mi / chosen_vm.mips

        assigned_tasks[v_idx].append(chosen_task)
        q_load[v_idx] += chosen_task.length_mi

        assignment_records.append(
            {
                "batch": step,
                "task_id": chosen_task.task_id,
                "task_length_mi": chosen_task.length_mi,
                "vm_id": chosen_vm.vm_id,
                "vm_index": v_idx,
                "vm_mips": chosen_vm.mips,
                "q_before_mi": q_prev,
                "completion_time_sec": ct_val,
                "exec_time_sec": exec_only,
            }
        )

    return evaluate_schedule(
        algorithm_name="Min-Min",
        tasks=tasks,
        vms=vms,
        assigned_tasks=assigned_tasks,
        assignment_records=assignment_records,
    )


# Aliases matching Chapter 3 & 4 report pseudocode naming
FCFS_Dispatcher = fcfs_dispatcher
Min_Min_Heuristic = min_min_heuristic
