"""Streamlit interactive simulator for Cloud-Fog Task Allocation & Load Balancing."""

from __future__ import annotations

import math
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from solver import (
    SimulationResult,
    Task,
    VirtualMachine,
    build_tasks,
    build_vms,
    dynamic_queue_hungarian,
    fcfs_dispatcher,
    generate_random_workload,
    get_scenario_1_3x3,
    get_scenario_2_20x20,
    min_min_heuristic,
)

st.set_page_config(
    page_title="Simulator LBCC-Hung | Riset Operasi B",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

ALGO_SHORT = {
    "Dynamic Hungarian (LBCC-Hung)": "LBCC-Hung",
    "Min-Min": "Min-Min",
    "FCFS": "FCFS",
}

SHORT_COLORS = {
    "LBCC-Hung": "#1d4ed8",
    "Min-Min": "#d97706",
    "FCFS": "#64748b",
}

ALGO_COLORS = {
    "Dynamic Hungarian (LBCC-Hung)": "#1d4ed8",
    "Min-Min": "#d97706",
    "FCFS": "#64748b",
}


def _inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1380px;
        }
        h1 {
            font-size: 1.95rem !important;
            line-height: 1.25 !important;
            letter-spacing: -0.01em;
        }
        [data-testid="stMetricValue"] {
            font-variant-numeric: tabular-nums;
            font-size: 1.65rem;
            font-weight: 700;
        }
        [data-testid="stMetricLabel"] p {
            font-size: 0.85rem;
            font-weight: 600;
            color: #475569;
        }
        .status-strip {
            display: flex;
            flex-wrap: wrap;
            gap: 0.65rem;
            align-items: center;
            padding: 0.65rem 1rem;
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 0.6rem;
            margin-bottom: 1rem;
            font-size: 0.9rem;
            color: #1e293b;
        }
        .status-pill {
            display: inline-block;
            padding: 0.15rem 0.55rem;
            border-radius: 999px;
            background: #dbeafe;
            color: #1e40af;
            font-weight: 600;
            font-size: 0.82rem;
            font-variant-numeric: tabular-nums;
        }
        .step-badge-ok {
            display: inline-block;
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
            background: #dcfce7;
            color: #166534;
            font-weight: 600;
            font-size: 0.82rem;
        }
        .step-badge-warn {
            display: inline-block;
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
            background: #fef3c7;
            color: #92400e;
            font-weight: 600;
            font-size: 0.82rem;
        }
        div[data-testid="stDataFrame"] {
            font-variant-numeric: tabular-nums;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _parse_float_list(raw_text: str) -> list[float]:
    parts = [p.strip() for p in raw_text.replace("\n", ",").split(",") if p.strip()]
    return [float(p) for p in parts]


def _matrix_to_dataframe(
    mat: np.ndarray,
    batch_tasks: list[Task],
    vms: list[VirtualMachine],
) -> pd.DataFrame:
    x_size = mat.shape[0]
    row_labels = [
        f"{batch_tasks[i].task_id} ({int(batch_tasks[i].length_mi):,} MI)"
        if i < len(batch_tasks)
        else f"Dummy_T{i + 1}"
        for i in range(x_size)
    ]
    col_labels = [
        f"{vms[j].vm_id} ({vms[j].mips:g} MIPS)"
        if j < len(vms)
        else f"Dummy_V{j + 1}"
        for j in range(x_size)
    ]
    return pd.DataFrame(np.round(mat, 4), index=row_labels, columns=col_labels)


def _style_matrix(
    df: pd.DataFrame,
    highlight_zeros: bool = True,
    covered_rows: list[int] | None = None,
    covered_cols: list[int] | None = None,
    assignments: list[tuple[int, int]] | None = None,
) -> "pd.io.formats.style.Styler":
    covered_row_set = set(covered_rows or [])
    covered_col_set = set(covered_cols or [])
    assigned_set = set(assignments or [])

    styles = pd.DataFrame("", index=df.index, columns=df.columns)
    for r_idx in range(df.shape[0]):
        for c_idx in range(df.shape[1]):
            val = float(df.iat[r_idx, c_idx])
            if (r_idx, c_idx) in assigned_set:
                styles.iat[r_idx, c_idx] = (
                    "background-color: #bbf7d0; color: #14532d; font-weight: 700;"
                )
            elif r_idx in covered_row_set and c_idx in covered_col_set:
                styles.iat[r_idx, c_idx] = (
                    "background-color: #dbeafe; color: #1e3a8a;"
                )
            elif r_idx in covered_row_set or c_idx in covered_col_set:
                styles.iat[r_idx, c_idx] = (
                    "background-color: #eff6ff; color: #1e293b;"
                )
            elif highlight_zeros and abs(val) <= 1e-6:
                styles.iat[r_idx, c_idx] = (
                    "background-color: #dcfce7; color: #166534; font-weight: 700;"
                )

    return df.style.format("{:,.2f}").apply(lambda _: styles, axis=None)


def _style_plotly_bar(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    title: str,
    y_title: str,
    text_fmt: str,
) -> go.Figure:
    fig = px.bar(
        df,
        x=x_col,
        y=y_col,
        color=x_col,
        color_discrete_map=SHORT_COLORS,
        title=title,
        text=df[y_col].map(lambda v: format(v, text_fmt)),
    )
    y_max = float(df[y_col].max()) if len(df) else 1.0
    fig.update_traces(
        textposition="outside",
        cliponaxis=False,
        marker_line_width=0,
        width=0.52,
    )
    fig.update_layout(
        template="plotly_white",
        showlegend=False,
        height=330,
        margin=dict(t=48, b=28, l=48, r=16),
        title=dict(font=dict(size=14, color="#0f172a"), x=0.0, xanchor="left"),
        xaxis=dict(title="", tickfont=dict(size=12)),
        yaxis=dict(
            title=y_title,
            range=[0, y_max * 1.22 if y_max > 0 else 1.0],
            gridcolor="#e2e8f0",
        ),
    )
    return fig


def _render_sidebar() -> tuple[list[Task], list[VirtualMachine], str]:
    st.sidebar.header("Konfigurasi Beban Kerja")
    mode = st.sidebar.radio(
        "Sumber Data Simulasi:",
        [
            "Benchmark 3×3",
            "Benchmark 20×20",
            "Generator Acak (T > V)",
            "Input Manual (Custom)",
        ],
    )

    if mode == "Benchmark 3×3":
        tasks, vms = get_scenario_1_3x3()
        st.sidebar.info("Target validasi eksak: Total Processing Time = **380 s**.")
        label = "Benchmark 3×3 (Akintoye & Bagula, 2019)"

    elif mode == "Benchmark 20×20":
        job_name = st.sidebar.selectbox(
            "Pilih Job Benchmark:",
            ["Job 1", "Job 2", "Job 3", "Job 4", "Job 5"],
        )
        tasks, vms = get_scenario_2_20x20(job_name)
        targets = {
            "Job 1": "3201 s (vs FCFS 7356 s)",
            "Job 2": "2783 s",
            "Job 3": "3759 s",
            "Job 4": "4425 s",
            "Job 5": "3146 s",
        }
        st.sidebar.info(f"Target {job_name}: **{targets[job_name]}**.")
        label = f"Benchmark 20×20 — {job_name}"

    elif mode == "Generator Acak (T > V)":
        num_tasks = st.sidebar.slider("Jumlah Tugas (m)", min_value=4, max_value=100, value=30, step=2)
        c_mi1, c_mi2 = st.sidebar.columns(2)
        mi_min = c_mi1.number_input("MI Min", min_value=100, max_value=500_000, value=1000, step=500)
        mi_max = c_mi2.number_input("MI Max", min_value=1000, max_value=5_000_000, value=1_000_000, step=10_000)

        vm_mode = st.sidebar.radio("Profil Kecepatan VM:", ["Heterogen", "Homogen"], horizontal=True)
        num_vms = st.sidebar.slider("Jumlah VM (n)", min_value=2, max_value=10, value=4, step=1)
        if vm_mode == "Homogen":
            homo_mips = st.sidebar.number_input("Kecepatan VM (MIPS)", min_value=1, max_value=5000, value=10, step=5)
            vm_speeds = [float(homo_mips)] * num_vms
            mips_min, mips_max = int(homo_mips), int(homo_mips)
        else:
            use_default_hetero = st.sidebar.checkbox("Pola [10, 15, 20, 25, ...] MIPS", value=True)
            if use_default_hetero:
                vm_speeds = [10.0 + 5.0 * i for i in range(num_vms)]
                mips_min, mips_max = 10, 10 + 5 * (num_vms - 1)
            else:
                vm_speeds = None
                c_v1, c_v2 = st.sidebar.columns(2)
                mips_min = int(c_v1.number_input("MIPS Min", min_value=1, max_value=5000, value=10))
                mips_max = int(c_v2.number_input("MIPS Max", min_value=1, max_value=5000, value=25))

        seed = int(st.sidebar.number_input("Random Seed", min_value=0, max_value=99999, value=42, step=1))
        tasks, vms = generate_random_workload(
            num_tasks=int(num_tasks),
            mi_min=int(mi_min),
            mi_max=int(max(mi_min, mi_max)),
            vm_speeds=vm_speeds,
            num_vms=int(num_vms),
            mips_min=mips_min,
            mips_max=max(mips_min, mips_max),
            seed=seed,
        )
        label = f"Acak ({vm_mode}, m={num_tasks}, n={num_vms}, seed={seed})"

    else:
        vm_raw = st.sidebar.text_area(
            "Kecepatan VM (MIPS, pisahkan koma)",
            value="400, 1000, 500",
            placeholder="400, 1000, 500…",
            height=78,
        )
        task_raw = st.sidebar.text_area(
            "Panjang Tugas (MI, pisahkan koma)",
            value="40000, 80000, 120000",
            placeholder="40000, 80000, 120000…",
            height=96,
        )
        try:
            vms = build_vms(_parse_float_list(vm_raw))
            tasks = build_tasks(_parse_float_list(task_raw), prefix="C")
        except Exception as exc:
            st.sidebar.error(f"Input manual tidak valid: {exc}. Periksa format angka dipisahkan koma.")
            st.stop()
        label = "Input Manual"

    with st.sidebar.expander(f"Pratinjau Data ({len(tasks)} Tugas, {len(vms)} VM)"):
        st.caption("Daftar VM:")
        st.dataframe(
            pd.DataFrame([{"VM": v.vm_id, "MIPS": v.mips} for v in vms]),
            width="stretch",
            hide_index=True,
            height=min(180, 38 + 35 * len(vms)),
        )
        st.caption("Daftar Tugas (25 teratas):")
        st.dataframe(
            pd.DataFrame([{"Tugas": t.task_id, "Panjang (MI)": t.length_mi} for t in tasks[:25]]),
            width="stretch",
            hide_index=True,
            height=min(220, 38 + 35 * min(len(tasks), 25)),
        )

    return tasks, vms, label


def _render_dashboard_tab(
    vms: list[VirtualMachine],
    results: list[SimulationResult],
) -> None:
    hung_res, minmin_res, fcfs_res = results

    st.subheader("Ringkasan Metrik Utama (LBCC-Hung)")
    makespan_gain = (
        ((fcfs_res.makespan - hung_res.makespan) / fcfs_res.makespan) * 100.0
        if fcfs_res.makespan > 0
        else 0.0
    )
    tp_gain = (
        ((hung_res.throughput - fcfs_res.throughput) / fcfs_res.throughput) * 100.0
        if fcfs_res.throughput > 0
        else 0.0
    )
    vmud_gain = (
        ((fcfs_res.vmud - hung_res.vmud) / fcfs_res.vmud) * 100.0
        if fcfs_res.vmud > 0
        else 0.0
    )
    tpt_gain = (
        ((fcfs_res.total_execution_time - hung_res.total_execution_time) / fcfs_res.total_execution_time) * 100.0
        if fcfs_res.total_execution_time > 0
        else 0.0
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1.container(border=True):
        st.metric(
            "Makespan",
            f"{hung_res.makespan:,.2f} s",
            f"{-makespan_gain:+.2f}% vs FCFS",
            delta_color="inverse",
        )
    with c2.container(border=True):
        st.metric(
            "Throughput",
            f"{hung_res.throughput:,.2f} MIPS",
            f"{tp_gain:+.2f}% vs FCFS",
        )
    with c3.container(border=True):
        st.metric(
            "VMUD (Ketimpangan)",
            f"{hung_res.vmud:.5f}",
            f"{-vmud_gain:+.2f}% vs FCFS",
            delta_color="inverse",
        )
    with c4.container(border=True):
        st.metric(
            "Total Processing Time",
            f"{hung_res.total_execution_time:,.2f} s",
            f"Bulat: {hung_res.total_execution_time_rounded:,} s ({tpt_gain:+.2f}% hemat)",
        )

    st.markdown("#### Tabel Komparasi Ketiga Metode")
    summary_df = pd.DataFrame(
        [
            {
                "Metode": ALGO_SHORT[r.algorithm_name],
                "Algoritma": r.algorithm_name,
                "Makespan (s)": r.makespan,
                "Throughput (MIPS)": r.throughput,
                "VMUD": r.vmud,
                "Total Proc. Time (s)": r.total_execution_time,
                "Total Bulat/Sel (s)": r.total_execution_time_rounded,
            }
            for r in results
        ]
    )
    st.dataframe(
        summary_df.drop(columns=["Metode"]),
        width="stretch",
        hide_index=True,
        column_config={
            "Makespan (s)": st.column_config.NumberColumn(format="%.2f"),
            "Throughput (MIPS)": st.column_config.NumberColumn(format="%.2f"),
            "VMUD": st.column_config.NumberColumn(format="%.5f"),
            "Total Proc. Time (s)": st.column_config.NumberColumn(format="%.2f"),
            "Total Bulat/Sel (s)": st.column_config.NumberColumn(format="%d"),
        },
    )

    st.subheader("Visualisasi Perbandingan Kinerja")
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.plotly_chart(
            _style_plotly_bar(
                summary_df, "Metode", "Makespan (s)", "Makespan (Lebih Kecil Lebih Baik)", "Detik (s)", ",.1f"
            ),
            width="stretch",
        )
    with col_b:
        st.plotly_chart(
            _style_plotly_bar(
                summary_df, "Metode", "Throughput (MIPS)", "Throughput (Lebih Besar Lebih Baik)", "MIPS", ",.1f"
            ),
            width="stretch",
        )
    with col_c:
        st.plotly_chart(
            _style_plotly_bar(
                summary_df, "Metode", "VMUD", "VMUD (Mendekati 0 Lebih Seimbang)", "Simpangan Baku", ".4f"
            ),
            width="stretch",
        )

    st.subheader("Distribusi Beban & Waktu Sibuk per VM")
    vm_rows = []
    for r in results:
        for v_idx, vm in enumerate(vms):
            vm_rows.append(
                {
                    "Algoritma": r.algorithm_name,
                    "Metode": ALGO_SHORT[r.algorithm_name],
                    "VM": vm.vm_id,
                    "Kecepatan (MIPS)": vm.mips,
                    "Jml Tugas": len(r.assigned_tasks[v_idx]),
                    "Total Beban (MI)": sum(t.length_mi for t in r.assigned_tasks[v_idx]),
                    "Busy Time (s)": float(r.busy_times[v_idx]),
                    "Utilisasi (U_v)": float(r.vm_utilizations[v_idx]),
                    "Daftar Tugas": ", ".join(t.task_id for t in r.assigned_tasks[v_idx]) or "-",
                }
            )
    vm_df = pd.DataFrame(vm_rows)

    fig_bt = px.bar(
        vm_df,
        x="VM",
        y="Busy Time (s)",
        color="Metode",
        barmode="group",
        color_discrete_map=SHORT_COLORS,
        title="Perbandingan Busy Time Antar-VM",
    )
    fig_bt.update_layout(
        template="plotly_white",
        height=350,
        margin=dict(t=65, b=30, l=48, r=16),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0, title=""),
        yaxis=dict(gridcolor="#e2e8f0"),
    )
    st.plotly_chart(fig_bt, width="stretch")

    selected_algo = st.radio(
        "Rincian Distribusi Tugas per VM:",
        [r.algorithm_name for r in results],
        horizontal=True,
    )
    filtered_vm = vm_df[vm_df["Algoritma"] == selected_algo].drop(columns=["Algoritma", "Metode"])
    st.dataframe(
        filtered_vm,
        width="stretch",
        hide_index=True,
        column_config={
            "Kecepatan (MIPS)": st.column_config.NumberColumn(format="%.0f"),
            "Total Beban (MI)": st.column_config.NumberColumn(format="localized"),
            "Busy Time (s)": st.column_config.NumberColumn(format="%.2f"),
            "Utilisasi (U_v)": st.column_config.NumberColumn(format="%.4f"),
        },
    )

    with st.expander("Lihat Log Pemetaan Tugas-ke-VM Lengkap (LBCC-Hung)"):
        rec_df = pd.DataFrame(hung_res.assignment_records)
        st.dataframe(
            rec_df,
            width="stretch",
            hide_index=True,
            column_config={
                "task_length_mi": st.column_config.NumberColumn("Panjang (MI)", format="localized"),
                "vm_mips": st.column_config.NumberColumn("MIPS", format="%.0f"),
                "q_before_mi": st.column_config.NumberColumn("Q Sebelum (MI)", format="localized"),
                "completion_time_sec": st.column_config.NumberColumn("PT[t,v] (s)", format="%.2f"),
                "exec_time_sec": st.column_config.NumberColumn("Exec Tugas (s)", format="%.2f"),
            },
        )


def _render_inspector_tab(hung_res: SimulationResult, vms: list[VirtualMachine]) -> None:
    st.subheader("Inspektor Matriks Hungarian (Step-by-Step per Batch)")
    st.caption(
        "Sel hijau menandai posisi nol kandidat (`0.00`), biru muda menandai baris/kolom tertutup garis minimum, "
        "dan hijau tua menandai penugasan optimal terpilih."
    )

    traces = hung_res.batch_traces
    if not traces:
        st.warning("Tidak ada trace batch.")
        return

    batch_labels = [
        f"Batch {bt.batch_number} — {len(bt.batch_tasks)} tugas nyata (matriks {bt.hungarian_trace.initial_pt.shape[0]}×{bt.hungarian_trace.initial_pt.shape[0]})"
        for bt in traces
    ]
    selected_idx = st.selectbox("Pilih Siklus Batch:", range(len(traces)), format_func=lambda i: batch_labels[i])
    bt = traces[selected_idx]
    ht = bt.hungarian_trace
    x_size = ht.initial_pt.shape[0]

    # Unified Q_v Before / Delta / After Table
    added_mi = bt.q_after - bt.q_before
    q_df = pd.DataFrame(
        {
            "VM": [v.vm_id for v in vms],
            "Kecepatan (MIPS)": [v.mips for v in vms],
            "Q Sebelum (MI)": bt.q_before,
            "Tambahan Batch (MI)": added_mi,
            "Q Sesudah (MI)": bt.q_after,
        }
    )
    with st.container(border=True):
        st.markdown("**Status Akumulasi Antrean VM ($Q_v$) pada Batch Ini**")
        st.dataframe(
            q_df,
            width="stretch",
            hide_index=True,
            column_config={
                "Kecepatan (MIPS)": st.column_config.NumberColumn(format="%.0f"),
                "Q Sebelum (MI)": st.column_config.NumberColumn(format="localized"),
                "Tambahan Batch (MI)": st.column_config.NumberColumn(format="localized"),
                "Q Sesudah (MI)": st.column_config.NumberColumn(format="localized"),
            },
        )

    st.markdown("#### Langkah 0 — Matriks Biaya Awal PT(b)")
    df_pt = _matrix_to_dataframe(ht.initial_pt, bt.batch_tasks, vms)
    st.dataframe(_style_matrix(df_pt, highlight_zeros=False), width="stretch")

    df_row = _matrix_to_dataframe(ht.row_reduced, bt.batch_tasks, vms)
    df_col = _matrix_to_dataframe(ht.col_reduced, bt.batch_tasks, vms)

    if x_size <= 8:
        col_r, col_c = st.columns(2)
        with col_r:
            st.markdown("#### Langkah 1 — Pasca-Reduksi Baris")
            st.caption(f"Min baris ($u_t$): `{np.round(ht.row_minima, 2).tolist()}`")
            st.dataframe(_style_matrix(df_row), width="stretch")
        with col_c:
            st.markdown("#### Langkah 2 — Pasca-Reduksi Kolom")
            st.caption(f"Min kolom ($w_v$): `{np.round(ht.col_minima, 2).tolist()}`")
            st.dataframe(_style_matrix(df_col), width="stretch")
    else:
        st.markdown("#### Langkah 1 — Pasca-Reduksi Baris")
        st.caption(f"Min baris ($u_t$): `{np.round(ht.row_minima, 2).tolist()}`")
        st.dataframe(_style_matrix(df_row), width="stretch")
        st.markdown("#### Langkah 2 — Pasca-Reduksi Kolom")
        st.caption(f"Min kolom ($w_v$): `{np.round(ht.col_minima, 2).tolist()}`")
        st.dataframe(_style_matrix(df_col), width="stretch")

    st.markdown("#### Langkah 3 & 4 — Minimum Line Covering (Teorema König) & Penyesuaian")
    for it in ht.iterations:
        badge = (
            f'<span class="step-badge-ok">OPTIMAL: L = {it.num_lines} == X = {x_size}</span>'
            if it.is_optimal
            else f'<span class="step-badge-warn">Penyesuaian: L = {it.num_lines} &lt; X = {x_size}</span>'
        )
        title_str = (
            f"Iterasi {it.iteration} — Optimal (L = {it.num_lines})"
            if it.is_optimal
            else f"Iterasi {it.iteration} — Belum Optimal (L = {it.num_lines} < {x_size}, k = {it.k_min_uncovered:.4g})"
        )
        with st.expander(title_str, expanded=it.is_optimal or len(ht.iterations) <= 3):
            st.markdown(badge, unsafe_allow_html=True)
            row_names = [f"Baris {r} ({bt.batch_tasks[r].task_id if r < len(bt.batch_tasks) else f'Dummy_T{r+1}'})" for r in it.covered_rows]
            col_names = [f"Kolom {c} ({vms[c].vm_id if c < len(vms) else f'Dummy_V{c+1}'})" for c in it.covered_cols]
            st.write(f"- **Garis Baris Tertutup:** {', '.join(row_names) or 'Tidak ada'}")
            st.write(f"- **Garis Kolom Tertutup:** {', '.join(col_names) or 'Tidak ada'}")

            if not it.is_optimal and it.matrix_after_adjust is not None:
                st.write(f"- **Elemen tak tertutup terkecil ($k$):** `{it.k_min_uncovered:,.4f}`")
                df_adj = _matrix_to_dataframe(it.matrix_after_adjust, bt.batch_tasks, vms)
                st.dataframe(
                    _style_matrix(df_adj, covered_rows=it.covered_rows, covered_cols=it.covered_cols),
                    width="stretch",
                )
            else:
                df_fin = _matrix_to_dataframe(it.matrix_before_adjust, bt.batch_tasks, vms)
                st.dataframe(
                    _style_matrix(df_fin, assignments=ht.assignments),
                    width="stretch",
                )

    st.markdown("#### Langkah 5 — Pemetaan Optimal pada Batch Ini")
    map_df = pd.DataFrame(
        [
            {
                "Tugas": d.task.task_id,
                "Panjang (MI)": d.task.length_mi,
                "VM Terpilih": d.vm.vm_id,
                "Kecepatan (MIPS)": d.vm.mips,
                "Q Sebelum (MI)": d.q_before_mi,
                "PT[t, v] (s)": d.processing_time_sec,
                "Eksekusi Tugas (s)": d.exec_time_only_sec,
            }
            for d in bt.real_assignments
        ]
    )
    st.dataframe(
        map_df,
        width="stretch",
        hide_index=True,
        column_config={
            "Panjang (MI)": st.column_config.NumberColumn(format="localized"),
            "Kecepatan (MIPS)": st.column_config.NumberColumn(format="%.0f"),
            "Q Sebelum (MI)": st.column_config.NumberColumn(format="localized"),
            "PT[t, v] (s)": st.column_config.NumberColumn(format="%.2f"),
            "Eksekusi Tugas (s)": st.column_config.NumberColumn(format="%.2f"),
        },
    )


def _render_sensitivity_tab() -> None:
    st.subheader("Simulasi Uji Sensitivitas Skenario 3 (T > V)")
    st.caption("Mengacu pada protokol Saroit & Tarek (2023) dengan panjang tugas acak 1.000–1.000.000 MI.")

    with st.container(border=True):
        c1, c2, c3, c4 = st.columns([2.2, 1.3, 1.1, 1.1])
        sweep_type = c1.selectbox(
            "Parameter Variasi:",
            [
                "Variasi Jumlah Tugas (m ∈ {20, 30, 40, 50, 60})",
                "Variasi Jumlah VM (n ∈ {2, 3, 4, 5, 6})",
                "Variasi Kecepatan VM (s_v ∈ {5, 10, 15} MIPS)",
            ],
        )
        vm_profile = c2.radio("Mode VM:", ["Heterogen", "Homogen"], horizontal=True)
        num_seeds = c3.slider("Jumlah Seed", min_value=1, max_value=10, value=5)
        run_clicked = c4.button("Jalankan Sweep", type="primary", width="stretch")

    if run_clicked:
        with st.spinner("Menjalankan simulasi multi-seed…"):
            seeds = [42 + i for i in range(num_seeds)]
            hetero_pool = [10.0, 15.0, 20.0, 25.0, 30.0, 35.0]
            if sweep_type.startswith("Variasi Jumlah Tugas"):
                param_name, values = "Jumlah Tugas (m)", [20, 30, 40, 50, 60]
                builder = lambda v, s: generate_random_workload(
                    num_tasks=v,
                    vm_speeds=[10.0, 15.0, 20.0, 25.0] if vm_profile == "Heterogen" else [10.0] * 4,
                    seed=s,
                )
            elif sweep_type.startswith("Variasi Jumlah VM"):
                param_name, values = "Jumlah VM (n)", [2, 3, 4, 5, 6]
                builder = lambda v, s: generate_random_workload(
                    num_tasks=30,
                    vm_speeds=hetero_pool[:v] if vm_profile == "Heterogen" else [10.0] * v,
                    seed=s,
                )
            else:
                param_name, values = "Kecepatan Basis VM (MIPS)", [5, 10, 15]
                builder = lambda v, s: generate_random_workload(
                    num_tasks=30,
                    vm_speeds=[v * 1.0, v * 1.5, v * 2.0, v * 2.5] if vm_profile == "Heterogen" else [float(v)] * 4,
                    seed=s,
                )

            rows = []
            for val in values:
                bucket: dict[str, dict[str, list[float]]] = {
                    name: {"Makespan": [], "Throughput": [], "VMUD": []}
                    for name in ("Dynamic Hungarian (LBCC-Hung)", "Min-Min", "FCFS")
                }
                for seed in seeds:
                    t_set, v_set = builder(val, seed)
                    for fn in (dynamic_queue_hungarian, min_min_heuristic, fcfs_dispatcher):
                        r = fn(t_set, v_set)
                        bucket[r.algorithm_name]["Makespan"].append(r.makespan)
                        bucket[r.algorithm_name]["Throughput"].append(r.throughput)
                        bucket[r.algorithm_name]["VMUD"].append(r.vmud)
                for name, mdict in bucket.items():
                    rows.append(
                        {
                            param_name: str(val),
                            "Metode": ALGO_SHORT[name],
                            "Algoritma": name,
                            "Makespan (s)": float(np.mean(mdict["Makespan"])),
                            "Throughput (MIPS)": float(np.mean(mdict["Throughput"])),
                            "VMUD": float(np.mean(mdict["VMUD"])),
                        }
                    )

            st.session_state["sweep_result"] = {
                "df": pd.DataFrame(rows),
                "param_name": param_name,
                "vm_profile": vm_profile,
            }

    saved = st.session_state.get("sweep_result")
    if saved is None:
        st.info("Pilih parameter di atas lalu klik **Jalankan Sweep** untuk melihat tabel dan grafik sensitivitas.")
        return

    df_sweep = saved["df"]
    param_name = saved["param_name"]
    saved_profile = saved["vm_profile"]

    st.dataframe(
        df_sweep.drop(columns=["Metode"]),
        width="stretch",
        hide_index=True,
        column_config={
            "Algoritma": st.column_config.TextColumn(width="medium"),
            "Makespan (s)": st.column_config.NumberColumn(format="%.2f"),
            "Throughput (MIPS)": st.column_config.NumberColumn(format="%.2f"),
            "VMUD": st.column_config.NumberColumn(format="%.5f"),
        },
    )

    col_m1, col_m2, col_m3 = st.columns(3)
    for col, metric_col, title_txt in zip(
        (col_m1, col_m2, col_m3),
        ("Makespan (s)", "Throughput (MIPS)", "VMUD"),
        ("Makespan (s)", "Throughput (MIPS)", "VMUD (Deviasi Utilisasi)"),
    ):
        fig = px.bar(
            df_sweep,
            x=param_name,
            y=metric_col,
            color="Metode",
            barmode="group",
            color_discrete_map=SHORT_COLORS,
            title=f"{title_txt} — {saved_profile}",
        )
        fig.update_layout(
            template="plotly_white",
            height=380,
            margin=dict(t=48, b=75, l=48, r=12),
            title=dict(font=dict(size=13, color="#0f172a")),
            legend=dict(
                orientation="h",
                yanchor="top",
                y=-0.24,
                xanchor="center",
                x=0.5,
                title="",
            ),
            yaxis=dict(gridcolor="#e2e8f0"),
        )
        col.plotly_chart(fig, width="stretch")

    csv_bytes = df_sweep.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Unduh Hasil Sweep (CSV)",
        data=csv_bytes,
        file_name=f"sweep_{saved_profile.lower()}.csv",
        mime="text/csv",
    )


def main() -> None:
    _inject_custom_css()
    st.title("Optimasi Alokasi Tugas & Load Balancing Cloud-Fog")
    st.caption(
        "Simulator Dynamic Queue-Based Hungarian (LBCC-Hung) Eksplisit vs. Min-Min & FCFS — Riset Operasi Kelas B"
    )

    tasks, vms, active_label = _render_sidebar()
    num_batches = math.ceil(len(tasks) / len(vms))

    st.markdown(
        f"""
        <div class="status-strip">
            <span><strong>Skenario Aktif:</strong> {active_label}</span>
            <span class="status-pill">Tugas (m): {len(tasks)}</span>
            <span class="status-pill">VM (n): {len(vms)}</span>
            <span class="status-pill">Siklus Batch: {num_batches}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    hung_res = dynamic_queue_hungarian(tasks, vms)
    minmin_res = min_min_heuristic(tasks, vms)
    fcfs_res = fcfs_dispatcher(tasks, vms)

    tab_dash, tab_insp, tab_sens = st.tabs(
        [
            "📊 Dashboard Komparasi",
            "🔍 Inspektor Matriks Hungarian",
            "📈 Uji Sensitivitas (T > V)",
        ]
    )
    with tab_dash:
        _render_dashboard_tab(vms, [hung_res, minmin_res, fcfs_res])
    with tab_insp:
        _render_inspector_tab(hung_res, vms)
    with tab_sens:
        _render_sensitivity_tab()


if __name__ == "__main__":
    main()
