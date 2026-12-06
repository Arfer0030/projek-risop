"""Benchmark datasets and deterministic random workload generators."""

from __future__ import annotations

import numpy as np
from .models import Task, VirtualMachine


def build_vms(vm_speeds: list[float]) -> list[VirtualMachine]:
    """Create VirtualMachine objects labeled VM1..VMn."""
    if not vm_speeds:
        raise ValueError("Daftar kecepatan VM tidak boleh kosong.")
    for idx, speed in enumerate(vm_speeds):
        if speed <= 0:
            raise ValueError(f"Kecepatan VM{idx + 1} harus > 0 MIPS, ditemukan {speed}.")
    return [VirtualMachine(vm_id=f"VM{i + 1}", mips=float(s)) for i, s in enumerate(vm_speeds)]


def build_tasks(task_lengths: list[float], prefix: str = "C") -> list[Task]:
    """Create Task objects labeled C0..Cm-1 (or T0..Tm-1)."""
    if not task_lengths:
        raise ValueError("Daftar panjang tugas tidak boleh kosong.")
    for idx, length in enumerate(task_lengths):
        if length <= 0:
            raise ValueError(f"Panjang tugas {prefix}{idx} harus > 0 MI, ditemukan {length}.")
    return [Task(task_id=f"{prefix}{i}", length_mi=float(l)) for i, l in enumerate(task_lengths)]


def get_scenario_1_3x3() -> tuple[list[Task], list[VirtualMachine]]:
    """Return Scenario 1 (3x3 exact benchmark) from Akintoye & Bagula (2019), Tables 1-7."""
    vm_speeds = [400.0, 1000.0, 500.0]
    task_lengths = [40_000.0, 80_000.0, 120_000.0]
    return build_tasks(task_lengths, prefix="C"), build_vms(vm_speeds)


def get_scenario_2_20x20(job_name: str = "Job 1") -> tuple[list[Task], list[VirtualMachine]]:
    """Return Scenario 2 (20x20 benchmark) from Akintoye & Bagula (2019), Tables 11-12."""
    vm_speeds = [
        1000, 500, 200, 2000, 250,
        100, 50, 125, 150, 400,
        1500, 350, 450, 600, 700,
        850, 900, 550, 1200, 300,
    ]
    jobs: dict[str, list[int]] = {
        "Job 1": [
            20000, 60000, 90000, 40000, 120000,
            200000, 70000, 80000, 50000, 10000,
            150000, 250000, 45000, 25000, 75000,
            30000, 300000, 55000, 65000, 85000,
        ],
        "Job 2": [
            30000, 50000, 110000, 10000, 70000,
            20000, 80000, 40000, 160000, 90000,
            350000, 250000, 100000, 95000, 25000,
            85000, 180000, 35000, 15000, 9000,
        ],
        "Job 3": [
            150000, 80000, 130000, 90000, 10000,
            40000, 120000, 60000, 20000, 70000,
            45000, 250000, 85000, 140000, 100000,
            35000, 130000, 75000, 95000, 200000,
        ],
        "Job 4": [
            40000, 20000, 80000, 30000, 10000,
            90000, 110000, 60000, 150000, 200000,
            75000, 300000, 450000, 87000, 250000,
            50000, 100000, 130000, 95000, 400000,
        ],
        "Job 5": [
            200000, 80000, 160000, 20000, 40000,
            90000, 120000, 10000, 130000, 100000,
            5000, 25000, 155000, 95000, 4000,
            110000, 210000, 55000, 85000, 350000,
        ],
    }
    if job_name not in jobs:
        raise ValueError(f"Job '{job_name}' tidak ditemukan. Pilihan: {list(jobs.keys())}")
    return build_tasks([float(x) for x in jobs[job_name]], prefix="C"), build_vms(
        [float(x) for x in vm_speeds]
    )


def generate_random_workload(
    num_tasks: int,
    mi_min: int = 1000,
    mi_max: int = 1_000_000,
    vm_speeds: list[float] | None = None,
    num_vms: int = 4,
    mips_min: int = 10,
    mips_max: int = 25,
    seed: int = 42,
) -> tuple[list[Task], list[VirtualMachine]]:
    """Generate a deterministic random workload for T > V experiments."""
    if num_tasks <= 0:
        raise ValueError("num_tasks harus > 0.")
    if mi_min > mi_max:
        raise ValueError("mi_min tidak boleh lebih besar dari mi_max.")

    rng = np.random.default_rng(seed)
    task_lengths = rng.integers(mi_min, mi_max + 1, size=num_tasks).astype(float).tolist()

    if vm_speeds is None:
        if num_vms <= 0:
            raise ValueError("num_vms harus > 0.")
        if mips_min == mips_max:
            vm_speeds = [float(mips_min)] * num_vms
        else:
            vm_speeds = rng.integers(mips_min, mips_max + 1, size=num_vms).astype(float).tolist()

    return build_tasks(task_lengths, prefix="T"), build_vms([float(s) for s in vm_speeds])
