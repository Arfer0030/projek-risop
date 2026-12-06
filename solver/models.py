"""Data models and trace structures for Cloud-Fog task allocation simulation."""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np


@dataclass(frozen=True)
class Task:
    """Represents an independent computational task (cloudlet)."""

    task_id: str
    length_mi: float


@dataclass(frozen=True)
class VirtualMachine:
    """Represents a Virtual Machine (VM) in a Cloud-Fog node."""

    vm_id: str
    mips: float


@dataclass
class HungarianIterationTrace:
    """Stores one iteration of minimum line covering and matrix adjustment."""

    iteration: int
    matrix_before_adjust: np.ndarray
    covered_rows: list[int]
    covered_cols: list[int]
    num_lines: int
    is_optimal: bool
    k_min_uncovered: float | None
    matrix_after_adjust: np.ndarray | None


@dataclass
class HungarianTrace:
    """Complete step-by-step audit trace of Explicit_Hungarian_Solver."""

    initial_pt: np.ndarray
    row_minima: np.ndarray
    row_reduced: np.ndarray
    col_minima: np.ndarray
    col_reduced: np.ndarray
    iterations: list[HungarianIterationTrace]
    final_matrix: np.ndarray
    assignments: list[tuple[int, int]]


@dataclass
class BatchAssignmentDetail:
    """Stores one task-to-VM mapping decision within a batch."""

    task: Task
    vm_index: int
    vm: VirtualMachine
    q_before_mi: float
    processing_time_sec: float
    exec_time_only_sec: float


@dataclass
class BatchTrace:
    """Trace record for one batch in Dynamic Queue-Based Hungarian."""

    batch_number: int
    batch_tasks: list[Task]
    q_before: np.ndarray
    q_after: np.ndarray
    hungarian_trace: HungarianTrace
    real_assignments: list[BatchAssignmentDetail]


@dataclass
class SimulationResult:
    """Aggregated schedule and performance metrics for an algorithm run."""

    algorithm_name: str
    vms: list[VirtualMachine]
    tasks: list[Task]
    assigned_tasks: dict[int, list[Task]]
    busy_times: np.ndarray
    makespan: float
    throughput: float
    vm_utilizations: np.ndarray
    vmud: float
    total_execution_time: float
    total_execution_time_rounded: int
    assignment_records: list[dict[str, object]] = field(default_factory=list)
    batch_traces: list[BatchTrace] = field(default_factory=list)
