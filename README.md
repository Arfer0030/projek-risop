# Simulator LBCC-Hung — Alokasi Tugas dan *Load Balancing* pada Komputasi *Cloud-Fog*

Kode simulasi untuk projek mata kuliah **Riset Operasi Kelas B (Kode: 0953132036)**, Program Studi S-1 Informatika, Fakultas Teknologi Informasi dan Sains Data (FATISDA), Universitas Sebelas Maret.

Repositori kode ini mengimplementasikan algoritma **Dynamic Queue-Based Hungarian (`LBCC-Hung`)** menggunakan **solver Hungarian eksplisit (non-*black-box*)** berbasis NumPy dan Teorema König, beserta algoritma pembanding (**Min-Min Heuristic** dan **FCFS**), antarmuka interaktif **Streamlit**, suite pengujian **Pytest**, dan skrip generator eksperimen **Bab IV**.

---

## Fitur Utama

- **Solver Hungarian Eksplisit (Non-*Black-Box*):** Modul produksi di [`solver/`](solver/) tidak mengimpor solver instan seperti `scipy.optimize.linear_sum_assignment`, `ortools`, `pulp`, maupun `cvxpy`. Seluruh tahapan reduksi baris/kolom, *minimum line covering* (Teorema König), penyesuaian matriks ($\theta$), dan pencocokan nol terekam lengkap di `HungarianTrace` dan `HungarianIterationTrace`.
- **Penjadwalan Multi-Batch (`LBCC-Hung`):** Mendukung kasus $T = V$, $T < V$, maupun $T > V$ melalui pemecahan antrean ke dalam siklus *batch* berukuran $n = |V|$, pembaruan akumulasi beban antrean $Q[v]$ antar-*batch*, serta *zero-padding* matriks persegi berukuran $x \times x$ saat sisa tugas pada *batch* terakhir lebih sedikit dari jumlah VM.
- **Pembanding Baseline & Evaluasi Matematis:** Membandingkan `LBCC-Hung` terhadap `Min-Min` dan `FCFS` berdasarkan `Makespan`, `Throughput` (MIPS), `VMUD` (*Virtual Machine Utilization Deviation*), dan `Total Processing Time` (beserta pembulatan *half-up* sesuai pelaporan CloudSim).
- **Dashboard Interaktif & Reproduksi Eksperimen:** Tersedia UI web Streamlit untuk inspeksi langkah demi langkah serta skrip CLI untuk menghasilkan seluruh berkas CSV, ringkasan Markdown, dan grafik 300 DPI.

---

## Struktur Direktori

```text
kode-risop/
├── app.py                        # Aplikasi web interaktif Streamlit (Dashboard, Inspektor, Sensitivitas)
├── requirements.txt              # Daftar dependensi Python
├── pytest.ini                    # Konfigurasi Pytest (pythonpath = ., testpaths = tests)
├── solver/
│   ├── __init__.py               # Ekspor API publik paket solver
│   ├── models.py                 # Dataclass: Task, VirtualMachine, trace Hungarian/Batch, SimulationResult
│   ├── hungarian_explicit.py     # explicit_hungarian_solver / Explicit_Hungarian_Solver & minimum_line_cover
│   ├── lbcc_hung.py              # dynamic_queue_hungarian / Dynamic_Queue_Hungarian (multi-batch + Q[v])
│   ├── baselines.py              # fcfs_dispatcher / FCFS_Dispatcher & min_min_heuristic / Min_Min_Heuristic
│   ├── metrics.py                # evaluate_schedule (Busy Time, Makespan, Throughput, VMUD, pembulatan)
│   └── presets.py                # Dataset benchmark (Skenario 1 & 2) dan generate_random_workload (Skenario 3)
├── scripts/
│   └── run_experiments.py        # Runner eksperimen batch untuk menghasilkan CSV, ringkasan, dan PNG 300 DPI
├── tests/
│   └── test_benchmarks.py        # 10 unit/benchmark test validasi matematis & integritas non-black-box
└── outputs/                      # Keluaran eksperimen (9 CSV, 7 PNG 300 DPI, dan summary_bab4.md)
```

---

## Prasyarat dan Instalasi

Direkomendasikan menggunakan Python 3.11+ (telah diuji pada Python 3.13) dengan lingkungan virtual (*virtual environment*).

```bash
# Masuk ke direktori kode
cd kode-risop

# Instal seluruh dependensi
pip install -r requirements.txt
```

Daftar paket pada [`requirements.txt`](requirements.txt):
- `streamlit>=1.35.0`
- `numpy>=2.0.0`
- `pandas>=2.2.0`
- `plotly>=5.20.0`
- `matplotlib>=3.9.0`
- `pytest>=8.0.0`

---

## Cara Menjalankan

### 1. Aplikasi Web Interaktif (Streamlit)

```bash
streamlit run app.py
```

Pada *sidebar*, tersedia 4 sumber data simulasi:
1. **Benchmark 3×3** — Verifikasi manual Skenario 1 (target *Total Processing Time* = `380 s`).
2. **Benchmark 20×20** — Pengujian `Job 1` sampai `Job 5` dari Akintoye & Bagula (2019).
3. **Generator Acak (T > V)** — Generator beban kerja deterministik dengan pilihan profil VM **Heterogen** maupun **Homogen**, jumlah tugas, jumlah VM, rentang MI, dan *seed*.
4. **Input Manual (Custom)** — Masukan daftar kecepatan VM (MIPS) dan panjang tugas (MI) secara bebas.

Antarmuka utama terbagi menjadi 3 tab:
- **`📊 Dashboard Komparasi`**: Ringkasan metrik (`Total Exec Time`, `Makespan`, `Throughput`, `VMUD`), diagram batang komparasi, *Gantt-style busy time*, utilitas per VM, serta tabel alokasi detail.
- **`🔍 Inspektor Matriks Hungarian`**: Penelusuran audit tiap siklus *batch* (beban antrean awal $Q[v]$, matriks awal, hasil reduksi baris/kolom, jumlah garis König & nilai $\theta$ tiap iterasi, dan pemetaan final).
- **`📈 Uji Sensitivitas (T > V)`**: *Parameter sweep* interaktif (variasi jumlah tugas, jumlah VM, atau kecepatan VM) dirata-ratakan pada multi-*seed* untuk mode **Heterogen** dan **Homogen**.

### 2. Pengujian Otomatis (`pytest`)

```bash
pytest -v tests/test_benchmarks.py
```

Pengujian mencakup:
- Pemeriksaan AST untuk memastikan seluruh berkas di [`solver/`](solver/) bebas dari impor *black-box solver* (`scipy`, `ortools`, `pulp`, `cvxpy`).
- Validasi eksak Skenario 1 ($3 \times 3$, total waktu `380 s`, makespan `160 s`).
- Validasi eksak Skenario 2 ($20 \times 20$ `Job 1`–`Job 5` terhadap tabel referensi dan *oracle* `scipy` pada kode uji).
- Uji matriks acak berbagai ukuran ($1, 2, 4, 7, 12, 20$), matriks seragam/degeneratif, serta skenario *multi-batch* & *dummy padding* ($T > V$ dan $T < V$).

### 3. Reproduksi Dataset CSV dan Grafik Laporan (`scripts/run_experiments.py`)

```bash
python scripts/run_experiments.py
```

Skrip ini menjalankan Skenario 1, Skenario 2, serta Skenario 3 mode **Heterogen** dan **Homogen** pada 5 *seed* deterministik (`[42, 43, 44, 45, 46]`), lalu menyimpan seluruh keluaran ke [`outputs/`](outputs/):
- Ringkasan terstruktur: [`outputs/summary_bab4.md`](outputs/summary_bab4.md)
- Data tabel CSV: `scenario1_3x3_mapping.csv`, `scenario2_20x20_job1_mapping.csv`, `scenario2_20x20_summary.csv`, `scenario3_hetero_*.csv`, dan `scenario3_homo_*.csv`
- 7 grafik PNG 300 DPI: `fig_scenario2_20x20.png`, `fig_scenario3_hetero_*.png`, dan `fig_scenario3_homo_*.png`

---

## Contoh Pemakaian sebagai Pustaka Python

```python
from solver import (
    dynamic_queue_hungarian,
    fcfs_dispatcher,
    get_scenario_1_3x3,
    min_min_heuristic,
)

tasks, vms = get_scenario_1_3x3()
res_hung = dynamic_queue_hungarian(tasks, vms)
res_minmin = min_min_heuristic(tasks, vms)
res_fcfs = fcfs_dispatcher(tasks, vms)

print(
    f"LBCC-Hung -> Total: {res_hung.total_execution_time_rounded} s, "
    f"Makespan: {res_hung.makespan:.2f} s, VMUD: {res_hung.vmud:.5f}"
)
```

---

## Rujukan Utama

1. Akintoye, S. B., & Bagula, A. (2019). *Improving Quality-of-Service in Cloud/Fog Computing through Efficient Resource Allocation*. Sensors, 19(6), 1267.
2. Saroit, I. A., & Tarek, D. (2023). *LBCC-Hung: Load Balancing Algorithm for Cloud Computing Based on Hungarian Method*. Indonesian Journal of Electrical Engineering and Computer Science (IJEECS).

Dokumen laporan Bab IV & Bab V yang memakai keluaran simulasi ini tersedia pada [`../laporan-bab4-5/bab4_5.typ`](../laporan-bab4-5/bab4_5.typ).
