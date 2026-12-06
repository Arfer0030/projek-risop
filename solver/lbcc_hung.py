"""Dynamic Queue-Based Hungarian (LBCC-Hung) multi-batch scheduler."""

from __future__ import annotations

import numpy as np

from .hungarian_explicit import explicit_hungarian_solver
from .metrics import evaluate_schedule
from .models import (
    BatchAssignmentDetail,
    BatchTrace,
    SimulationResult,
    Task,
    VirtualMachine,
)


def dynamic_queue_hungarian(
    tasks: list[Task],
    vms: list[VirtualMachine],
) -> SimulationResult:
    """Run LBCC-Hung multi-batch assignment with dynamic queue load updates Q[v]."""
    if not tasks:
        raise ValueError("Daftar tugas tidak boleh kosong.")
    if not vms:
        raise ValueError("Daftar VM tidak boleh kosong.")

    n = len(vms)
    q_load = np.zeros(n, dtype=float)
    assigned_tasks: dict[int, list[Task]] = {v_idx: [] for v_idx in range(n)}
    remaining_tasks = list(tasks)

    batch_traces: list[BatchTrace] = []
    assignment_records: list[dict[str, object]] = []
    batch_num = 0

    while remaining_tasks:
        batch_num += 1
        batch_tasks = remaining_tasks[:n]
        remaining_tasks = remaining_tasks[n:]
        m_batch = len(batch_tasks)
        x_size = max(m_batch, n)

        pt = np.zeros((x_size, x_size), dtype=float)
        for t_idx in range(m_batch):
            for v_idx in range(n):
                pt[t_idx, v_idx] = (q_load[v_idx] + batch_tasks[t_idx].length_mi) / vms[v_idx].mips

        q_before = q_load.copy()
        assignments, hungarian_trace = explicit_hungarian_solver(pt)

        real_assignments: list[BatchAssignmentDetail] = []
        for t_idx, v_idx in assignments:
            if t_idx < m_batch and v_idx < n:
                task = batch_tasks[t_idx]
                vm = vms[v_idx]
                q_prev = float(q_load[v_idx])
                pt_val = float(pt[t_idx, v_idx])
                exec_only = task.length_mi / vm.mips

                assigned_tasks[v_idx].append(task)
                q_load[v_idx] += task.length_mi

                detail = BatchAssignmentDetail(
                    task=task,
                    vm_index=v_idx,
                    vm=vm,
                    q_before_mi=q_prev,
                    processing_time_sec=pt_val,
                    exec_time_only_sec=exec_only,
                )
                real_assignments.append(detail)
                assignment_records.append(
                    {
                        "batch": batch_num,
                        "task_id": task.task_id,
                        "task_length_mi": task.length_mi,
                        "vm_id": vm.vm_id,
                        "vm_index": v_idx,
                        "vm_mips": vm.mips,
                        "q_before_mi": q_prev,
                        "completion_time_sec": pt_val,
                        "exec_time_sec": exec_only,
                    }
                )

        batch_traces.append(
            BatchTrace(
                batch_number=batch_num,
                batch_tasks=batch_tasks,
                q_before=q_before,
                q_after=q_load.copy(),
                hungarian_trace=hungarian_trace,
                real_assignments=real_assignments,
            )
        )

    return evaluate_schedule(
        algorithm_name="Dynamic Hungarian (LBCC-Hung)",
        tasks=tasks,
        vms=vms,
        assigned_tasks=assigned_tasks,
        assignment_records=assignment_records,
        batch_traces=batch_traces,
    )


# Alias matching Chapter 3 & 4 report pseudocode naming
Dynamic_Queue_Hungarian = dynamic_queue_hungarian
