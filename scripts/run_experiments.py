"""Batch experiment runner to generate Chapter 4 tables and 300 DPI figures."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from solver import (
    dynamic_queue_hungarian,
    fcfs_dispatcher,
    generate_random_workload,
    get_scenario_1_3x3,
    get_scenario_2_20x20,
    min_min_heuristic,
)

OUTPUT_DIR = ROOT_DIR / "outputs"
SEEDS = [42, 43, 44, 45, 46]
ALGO_ORDER = ["Dynamic Hungarian (LBCC-Hung)", "Min-Min", "FCFS"]
ALGO_SHORT = {
    "Dynamic Hungarian (LBCC-Hung)": "LBCC-Hung",
    "Min-Min": "Min-Min",
    "FCFS": "FCFS",
}
COLORS = {
    "LBCC-Hung": "#1f77b4",
    "Min-Min": "#ff7f0e",
    "FCFS": "#7f7f7f",
}


def run_three_algos(tasks, vms) -> dict[str, dict[str, float]]:
    """Run all three schedulers and return key performance metrics."""
    results = {}
    for fn in (dynamic_queue_hungarian, min_min_heuristic, fcfs_dispatcher):
        res = fn(tasks, vms)
        results[ALGO_SHORT[res.algorithm_name]] = {
            "makespan": res.makespan,
            "throughput": res.throughput,
            "vmud": res.vmud,
            "total_exec_float": res.total_execution_time,
            "total_exec_rounded": float(res.total_execution_time_rounded),
        }
    return results


def export_scenario_1_and_2() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Export Scenario 1 (3x3) and Scenario 2 (20x20) validation artifacts."""
    # Scenario 1
    t1, v1 = get_scenario_1_3x3()
    res1 = dynamic_queue_hungarian(t1, v1)
    df1 = pd.DataFrame(res1.assignment_records)
    df1.to_csv(OUTPUT_DIR / "scenario1_3x3_mapping.csv", index=False)

    # Scenario 2
    t2, v2 = get_scenario_2_20x20("Job 1")
    h2 = dynamic_queue_hungarian(t2, v2)
    m2 = min_min_heuristic(t2, v2)
    f2 = fcfs_dispatcher(t2, v2)

    df2_map = pd.DataFrame(
        [
            {
                "cloudlet_id": h_rec["task_id"],
                "length_mi": h_rec["task_length_mi"],
                "hungarian_vm": h_rec["vm_id"],
                "hungarian_mips": h_rec["vm_mips"],
                "hungarian_time_s": round(float(h_rec["exec_time_sec"]), 2),
                "hungarian_time_rounded_s": round(float(h_rec["exec_time_sec"])),
                "fcfs_vm": f_rec["vm_id"],
                "fcfs_time_s": round(float(f_rec["exec_time_sec"]), 2),
                "fcfs_time_rounded_s": round(float(f_rec["exec_time_sec"])),
            }
            for h_rec, f_rec in zip(h2.assignment_records, f2.assignment_records)
        ]
    )
    df2_map.to_csv(OUTPUT_DIR / "scenario2_20x20_job1_mapping.csv", index=False)

    df2_summary = pd.DataFrame(
        [
            {
                "algorithm": r.algorithm_name,
                "total_proc_time_rounded_s": r.total_execution_time_rounded,
                "total_proc_time_exact_s": round(r.total_execution_time, 4),
                "makespan_s": round(r.makespan, 4),
                "throughput_mips": round(r.throughput, 4),
                "vmud": round(r.vmud, 6),
            }
            for r in (h2, m2, f2)
        ]
    )
    df2_summary.to_csv(OUTPUT_DIR / "scenario2_20x20_summary.csv", index=False)

    # Bar plot Scenario 2
    fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=300)
    names = ["LBCC-Hung (HABBP)", "Min-Min", "FCFS (Sekuensial)"]
    vals = [
        h2.total_execution_time_rounded,
        m2.total_execution_time_rounded,
        f2.total_execution_time_rounded,
    ]
    bars = ax.bar(names, vals, color=[COLORS["LBCC-Hung"], COLORS["Min-Min"], COLORS["FCFS"]], width=0.52)
    ax.set_ylabel("Total Processing Time (detik)")
    ax.set_title("Validasi Benchmark 20×20 Job 1 (Akintoye & Bagula, 2019)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 120, f"{val} s", ha="center", va="bottom", fontweight="bold")
    ax.set_ylim(0, max(vals) * 1.15)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "fig_scenario2_20x20.png", dpi=300)
    plt.close(fig)

    return df1, df2_summary


def run_sensitivity_sweep(
    param_name: str,
    param_values: list,
    workload_builder,
    csv_name: str,
    fig_name: str,
    title_prefix: str,
    xlabel: str,
) -> pd.DataFrame:
    """Run multi-seed sensitivity sweep, save CSV, and generate 3-panel 300 DPI PNG."""
    rows: list[dict[str, object]] = []
    for val in param_values:
        agg: dict[str, dict[str, list[float]]] = {
            short: {"makespan": [], "throughput": [], "vmud": []}
            for short in ("LBCC-Hung", "Min-Min", "FCFS")
        }
        for seed in SEEDS:
            tasks, vms = workload_builder(val, seed)
            res = run_three_algos(tasks, vms)
            for short, metrics in res.items():
                agg[short]["makespan"].append(metrics["makespan"])
                agg[short]["throughput"].append(metrics["throughput"])
                agg[short]["vmud"].append(metrics["vmud"])

        row: dict[str, object] = {param_name: val}
        for short in ("LBCC-Hung", "Min-Min", "FCFS"):
            row[f"{short}_makespan"] = float(np.mean(agg[short]["makespan"]))
            row[f"{short}_throughput"] = float(np.mean(agg[short]["throughput"]))
            row[f"{short}_vmud"] = float(np.mean(agg[short]["vmud"]))
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_DIR / csv_name, index=False)

    # 3-panel grouped bar chart (Makespan, Throughput, VMUD)
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3), dpi=300)
    x = np.arange(len(param_values))
    width = 0.25
    metrics_meta = [
        ("makespan", "Makespan (detik) — Lebih Kecil Lebih Baik", "(a) Makespan"),
        ("throughput", "Throughput (MIPS) — Lebih Besar Lebih Baik", "(b) Throughput"),
        ("vmud", "VMUD — Mendekati 0 Lebih Seimbang", "(c) VM Utilization Deviation"),
    ]
    for ax, (m_key, ylabel, subtitle) in zip(axes, metrics_meta):
        for idx, short in enumerate(("FCFS", "Min-Min", "LBCC-Hung")):
            offset = (idx - 1) * width
            ax.bar(
                x + offset,
                df[f"{short}_{m_key}"],
                width=width,
                label=short,
                color=COLORS[short],
            )
        ax.set_xticks(x)
        ax.set_xticklabels([str(v) for v in param_values])
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(subtitle)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)

    fig.suptitle(title_prefix, fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / fig_name, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return df


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df1, df2 = export_scenario_1_and_2()

    hetero_pool = [10.0, 15.0, 20.0, 25.0, 30.0, 35.0]
    hetero_4 = [10.0, 15.0, 20.0, 25.0]

    # Mode A: Heterogeneous VMs
    df3_h_tasks = run_sensitivity_sweep(
        param_name="num_tasks",
        param_values=[20, 30, 40, 50, 60],
        workload_builder=lambda m, seed: generate_random_workload(
            num_tasks=m, vm_speeds=hetero_4, seed=seed
        ),
        csv_name="scenario3_hetero_task_count.csv",
        fig_name="fig_scenario3_hetero_tasks.png",
        title_prefix="Skenario 3 (Mode Heterogen [10,15,20,25] MIPS) — Variasi Jumlah Tugas",
        xlabel="Jumlah Tugas (m)",
    )
    df3_h_vms = run_sensitivity_sweep(
        param_name="num_vms",
        param_values=[2, 3, 4, 5, 6],
        workload_builder=lambda n, seed: generate_random_workload(
            num_tasks=30, vm_speeds=hetero_pool[:n], seed=seed
        ),
        csv_name="scenario3_hetero_vm_count.csv",
        fig_name="fig_scenario3_hetero_vms.png",
        title_prefix="Skenario 3 (Mode Heterogen, m=30 Tugas) — Variasi Jumlah VM",
        xlabel="Jumlah VM (n)",
    )
    df3_h_speed = run_sensitivity_sweep(
        param_name="base_speed_mips",
        param_values=[5, 10, 15],
        workload_builder=lambda s, seed: generate_random_workload(
            num_tasks=30,
            vm_speeds=[s * 1.0, s * 1.5, s * 2.0, s * 2.5],
            seed=seed,
        ),
        csv_name="scenario3_hetero_vm_speed.csv",
        fig_name="fig_scenario3_hetero_speed.png",
        title_prefix="Skenario 3 (Mode Heterogen 1x–2.5x Basis, m=30, n=4) — Variasi Kecepatan Basis VM",
        xlabel="Kecepatan Basis VM (MIPS)",
    )

    # Mode B: Homogeneous VMs (Saroit & Tarek 2023 uniform MIPS)
    df3_u_tasks = run_sensitivity_sweep(
        param_name="num_tasks",
        param_values=[20, 30, 40, 50, 60],
        workload_builder=lambda m, seed: generate_random_workload(
            num_tasks=m, vm_speeds=[10.0, 10.0, 10.0, 10.0], seed=seed
        ),
        csv_name="scenario3_homo_task_count.csv",
        fig_name="fig_scenario3_homo_tasks.png",
        title_prefix="Skenario 3 (Mode Homogen 4×10 MIPS) — Variasi Jumlah Tugas",
        xlabel="Jumlah Tugas (m)",
    )
    df3_u_vms = run_sensitivity_sweep(
        param_name="num_vms",
        param_values=[2, 3, 4, 5, 6],
        workload_builder=lambda n, seed: generate_random_workload(
            num_tasks=30, vm_speeds=[10.0] * n, seed=seed
        ),
        csv_name="scenario3_homo_vm_count.csv",
        fig_name="fig_scenario3_homo_vms.png",
        title_prefix="Skenario 3 (Mode Homogen 10 MIPS, m=30 Tugas) — Variasi Jumlah VM",
        xlabel="Jumlah VM (n)",
    )
    df3_u_speed = run_sensitivity_sweep(
        param_name="vm_speed_mips",
        param_values=[5, 10, 15],
        workload_builder=lambda s, seed: generate_random_workload(
            num_tasks=30, vm_speeds=[float(s)] * 4, seed=seed
        ),
        csv_name="scenario3_homo_vm_speed.csv",
        fig_name="fig_scenario3_homo_speed.png",
        title_prefix="Skenario 3 (Mode Homogen n=4 VM, m=30 Tugas) — Variasi Kecepatan VM",
        xlabel="Kecepatan VM (MIPS)",
    )

    summary_path = OUTPUT_DIR / "summary_bab4.md"
    with summary_path.open("w", encoding="utf-8") as f:
        f.write("# Ringkasan Hasil Eksperimen untuk Bab 4\n\n")
        f.write(f"Seeds deterministik: `{SEEDS}` (panjang tugas acak `1.000 - 1.000.000` MI).\n\n")
        f.write("## Skenario 1: Validasi 3×3\n\n")
        f.write(df1.to_markdown(index=False) + "\n\n")
        f.write("## Skenario 2: Validasi 20×20 (Job 1)\n\n")
        f.write(df2.to_markdown(index=False) + "\n\n")
        for title, df in [
            ("Skenario 3A (Heterogen) — Variasi Jumlah Tugas", df3_h_tasks),
            ("Skenario 3A (Heterogen) — Variasi Jumlah VM", df3_h_vms),
            ("Skenario 3A (Heterogen) — Variasi Kecepatan Basis VM", df3_h_speed),
            ("Skenario 3B (Homogen) — Variasi Jumlah Tugas", df3_u_tasks),
            ("Skenario 3B (Homogen) — Variasi Jumlah VM", df3_u_vms),
            ("Skenario 3B (Homogen) — Variasi Kecepatan VM", df3_u_speed),
        ]:
            f.write(f"## {title}\n\n")
            f.write(df.round(4).to_markdown(index=False) + "\n\n")

    print(f"Selesai! Seluruh hasil tersimpan di: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
