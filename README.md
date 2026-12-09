# Optimasi Penjadwalan Kuliah dengan Algoritma Genetika (UAS)

Proyek Kelompok Algoritma Genetika, Tahap **UAS** (lanjutan dari tahap UTS). Program ini menyusun jadwal kuliah otomatis (hari × unit 50 menit × ruang) menggunakan Algoritma Genetika (AG) yang seluruh operator genetika dan perbaikannya ditulis sendiri dari nol tanpa library AG siap pakai (DEAP, PyGAD, dan sejenisnya). Library pendukung yang dipakai: NumPy, Pandas, Matplotlib, SciPy, openpyxl, dan Streamlit.

**Program Studi Teknik Informatika, Universitas Palangka Raya — Kelompok 8**

## Anggota dan Peran

| Nama                   | NIM           | Peran                         |
| ---------------------- | ------------- | ----------------------------- |
| Muhammad Rasmi Baihaqi | 2430205030008 | Ketua / Analis Masalah        |
| Erwin Bernianto        | 2430105030027 | Programmer Inti AG            |
| Moris Nedik            | 2430105030022 | Programmer Fitness & Validasi |
| Diki Adriyan           | 2430205030007 | Analis Eksperimen             |
| Ahmad Faris Al Porisi  | 2430205030009 | Penulis & Presenter           |

## Struktur Repository

```text
UTS_AG_PenjadwalanKuliah_kel_8/
├── data/
│   ├── blokir.csv           slot terblokir (Jumat 10.20–12.50 / unit 5–7 untuk Sholat Jumat)
│   ├── dosen.csv            21 dosen dan unit waktu yang tidak disukai
│   ├── kelas.csv            14 kelas (TI-1A..TI-6B, TI-7, TI-8) dan jumlah mahasiswa
│   ├── mata_kuliah.csv      82 sesi kuliah (kelas A & B Prodi TI dari jadwal Ganjil & Genap)
│   ├── ruang.csv            10 ruang Fakultas Teknik UPR dan kapasitasnya
│   └── slot.csv             12 unit waktu per hari (@50 menit, 07.00–17.00)
├── output_uas/
│   ├── eksperimen_ablasi/   perbandingan AG dasar (UTS) vs perbaikan operator
│   ├── eksperimen_tuning/   penyetelan parameter terkontrol (pop, pc, pm, seleksi)
│   ├── eksperimen_banding/  perbandingan 30 run (AG UTS vs AG UAS) + uji statistik Wilcoxon & t-test
│   ├── jadwal_terbaik.csv   jadwal terbaik hasil AG UAS (lolos verifikator.py)
│   ├── jadwal_terbaik.xlsx  jadwal terbaik (Daftar, Grid Semua, Grid per Kelas, Ringkasan, Pelanggaran)
│   └── konvergensi.png      grafik konvergensi biaya & pelanggaran keras
├── src/
│   ├── __init__.py
│   ├── data_loader.py       membaca CSV, validasi, dan pra-proses indeks integer
│   ├── fitness.py           fungsi fitness berbobot (6 kendala keras + 4 kendala lunak)
│   ├── ga.py                loop evolusi AG (elitisme, mutasi adaptif, repair, random immigrants)
│   ├── operators.py         operator dasar + repair operator + random immigrants (ditulis manual)
│   └── output.py            tabel jadwal, ekspor CSV/Excel, grafik konvergensi
├── tests/
│   ├── conftest.py
│   ├── helpers.py
│   ├── test_data_loader.py  unit test pemuatan data, SKS, sesi gabungan, dan blokir
│   ├── test_fitness.py      unit test kendala keras, kendala lunak, dan fitness berbobot
│   ├── test_ga.py           uji integrasi AG & verifikator independen
│   └── test_operators.py    unit test seluruh operator genetika & repair
├── app.py                   aplikasi web interaktif berbasis Streamlit
├── eksperimen.py            skrip eksperimen terkontrol (ablasi, tuning, grid, banding 30 run)
├── main.py                  menjalankan AG satu kali dan mengekspor jadwal terbaik
├── verifikator.py           pemeriksa independen jadwal (tanpa memakai kode src/)
├── README.md
└── requirements.txt
```

## Persyaratan dan Instalasi

Membutuhkan Python 3.10 atau lebih baru dan `pip`:

```bash
git clone https://github.com/Rasm1Statsok/UTS_AG_PenjadwalanKuliah_kel_8.git
cd UTS_AG_PenjadwalanKuliah_kel_8
pip install -r requirements.txt
```

## Data Skala UAS

Data disusun dari Jadwal Kuliah Fakultas Teknik UPR (Prodi S-1 Teknik Informatika, gabungan semester ganjil dan genap termasuk kelas A dan kelas B) agar memenuhi target skala UAS (~60+ mata kuliah, ~20 dosen, 10 ruang):

- **82 sesi kuliah** (total 241 unit kuliah @50 menit; mendukung sesi kelas tunggal maupun kelas gabungan seperti `TI-1A;TI-1B` dan `TI-6A;TI-6B`)
- **21 dosen** (`data/dosen.csv`) beserta preferensi waktu tidak disukai
- **10 ruang** (`data/ruang.csv`: `GKT-A-LT4`, `GKT-A-LT5`, `FT4`–`FT9`, `AUDIT`, `AULA-FT`)
- **14 kelas** (`data/kelas.csv`: `TI-1A`, `TI-1B`, ..., `TI-6B`, `TI-7`, `TI-8`)
- **5 hari × 12 unit/hari** (`data/slot.csv`, @50 menit dari `07.00` hingga `17.00`; 2 SKS = 2 unit berurutan, 3 SKS = 3 unit berurutan)
- **Blokir Sholat Jumat** (`data/blokir.csv`): Jumat unit 5, 6, dan 7 (`10.20–12.50`) dikosongkan sebagai kendala keras.

## Rancangan AG (Pengembangan UAS)

### 1. Representasi Kromosom

Array integer berukuran `(82, 2)`. Gen ke-_i_ berisi `(unit_awal_global, indeks_ruang)` dengan `unit_awal_global` $\in [0, 59]$ dan `indeks_ruang` $\in [0, 9]$. Sesi dengan durasi $d$ SKS menempati unit berurutan $[u, u + d - 1]$.

### 2. Fungsi Fitness Berbobot (Kendala Keras & Lunak)

$$\text{biaya} = 1000 \times (\text{total pelanggaran keras}) + \sum_j w_j \cdot \text{pelanggaran lunak}_j$$
$$\text{fitness} = \frac{1}{1 + \text{biaya}}$$

- **Kendala keras** (bobot `1000.0` — jauh lebih besar dari kendala lunak agar AG memprioritaskan solusi valid sebelum mengoptimalkan kualitas):
  1. `dosen_bentrok`: dosen mengajar lebih dari 1 sesi pada unit yang sama
  2. `ruang_bentrok`: ruang dipakai lebih dari 1 sesi pada unit yang sama
  3. `kelas_bentrok`: kelas mahasiswa memiliki lebih dari 1 sesi pada unit yang sama
  4. `kapasitas`: jumlah mahasiswa sesi melebihi kapasitas ruang
  5. `unit_terblokir`: sesi menempati unit terblokir (Jumat `10.20–12.50`)
  6. `lintas_hari`: sesi melewati batas akhir hari
- **Kendala lunak**:
  1. `preferensi_dosen` (bobot `3.0`): unit kuliah jatuh pada slot yang tidak disukai dosen
  2. `padat_kelas` (bobot `2.0`): kuliah mahasiswa berturut-turut melebihi 6 unit (300 menit) tanpa jeda
  3. `padat_dosen` (bobot `2.0`): jadwal mengajar dosen berturut-turut melebihi 6 unit
  4. `jeda_kelas` (bobot `1.0`): unit kosong antar kuliah pada hari yang sama melebihi batas wajar (2 unit)

### 3. Perbaikan Operator (UAS)

Selain operator dasar UTS (inisialisasi acak, seleksi roulette wheel & turnamen, crossover satu titik & uniform, mutasi acak, elitisme), tahap UAS menambahkan 3 perbaikan operator yang seluruhnya ditulis sendiri:

1. **Repair operator** (`perbaiki()` di `src/operators.py`): memindahkan sesi yang bentrok atau melanggar preferensi dosen ke pasangan `(unit, ruang)` sah dengan konflik minimum.
2. **Mutasi adaptif** (`mutasi_adaptif` di `src/ga.py`): menaikkan probabilitas mutasi `pm` secara bertahap hingga `pm_maks` saat populasi stagnan, lalu menurunkannya kembali saat ditemukan perbaikan.
3. **Random immigrants** (`imigran_acak()` di `src/operators.py`): mengganti sebagian kecil populasi anak tiap generasi dengan individu acak baru untuk menjaga diversitas.

## Cara Menjalankan

### 1. Aplikasi Web Interaktif (Streamlit)

```bash
streamlit run app.py
```

Fitur aplikasi: unggah data CSV (atau gunakan data bawaan), atur parameter AG & bobot fitness, jalankan AG, lihat grafik konvergensi & tabel jadwal (semua / per kelas / per dosen), serta unduh jadwal ke CSV dan Excel (`.xlsx`).

### 2. Menjalankan AG via CLI & Verifikator Independen

```bash
python main.py --repair --adaptif --imigran 0.05 --pop 100 --gen 150 --pc 0.8 --pm 0.01 --seleksi roulette --seed 42 --out output_uas
python verifikator.py --data data --jadwal output_uas/jadwal_terbaik.csv
```

### 3. Menjalankan Eksperimen Terkontrol

```bash
# 1. Penyetelan parameter terkontrol (pop: 50/100/200, pc: 0.6/0.8/0.9, pm: 0.01/0.05/0.1, seleksi)
python eksperimen.py --mode tuning --runs 5 --gen 60 --adaptif --imigran 0.05 --out output_uas/eksperimen_tuning

# 2. Ablasi perbaikan operator (vs AG dasar UTS) pada parameter terbaik
python eksperimen.py --mode ablasi --runs 5 --gen 80 --pm 0.01 --seleksi roulette --out output_uas/eksperimen_ablasi

# 3. Perbandingan 30 run (AG terbaik UAS vs AG dasar UTS) + uji statistik Wilcoxon & uji-t
python eksperimen.py --mode banding --runs 30 --gen 80 --pop 100 --pc 0.8 --pm 0.01 --seleksi roulette --adaptif --imigran 0.05 --out output_uas/eksperimen_banding
```

### 4. Menjalankan Unit Test

```bash
python -m pytest -v
```

## Ringkasan Hasil Eksperimen UAS

### 1. Jadwal Terbaik (Single Run, seed 42, 150 generasi)

- **Konfigurasi**: `pop=100`, `pc=0.8`, `pm=0.01`, `seleksi=roulette`, `repair=True`, `mutasi_adaptif=True`, `imigran=0.05`
- **Fitness terbaik**: `1.000000` (biaya `0.0`)
- **Generasi valid pertama**: `12`
- **Pelanggaran keras**: `0` (termasuk 0 bentrok dan 0 sesi pada Jumat `10.20–12.50`)
- **Pelanggaran lunak**: `0` (`preferensi_dosen = 0`, `jeda_kelas = 0`, `padat_kelas = 0`, `padat_dosen = 0`)
- **Verifikator independen (`verifikator.py`)**: `VALID` untuk seluruh 82 sesi.

### 2. Perbandingan 30 Run: AG Dasar (UTS) vs AG Terbaik (UAS)

Disimpan di `output_uas/eksperimen_banding/` (80 generasi, `pop=100`, `pc=0.8`, `pm=0.01`, `seleksi=roulette`, 30 seed identik):

| Metode           | Valid (%)  | Gen Valid Pertama (rata-rata ± std) | Pelanggaran Keras | Biaya Lunak (rata-rata ± std) | Biaya Total (rata-rata ± std) | Fitness (rata-rata ± std) | Waktu (detik) |
| ---------------- | ---------- | ----------------------------------- | ----------------- | ----------------------------- | ----------------------------- | ------------------------- | ------------- |
| AG dasar (UTS)   | 0,0%       | —                                   | 19,97 ± 7,35      | 40,70 ± 9,53                  | 20007,37 ± 7346,74            | 0,0001 ± 0,0000           | 0,59 ± 0,06   |
| AG terbaik (UAS) | **100,0%** | **7,50 ± 1,83**                     | **0,00 ± 0,00**   | **0,00 ± 0,00**               | **0,00 ± 0,00**               | **1,0000 ± 0,0000**       | 4,35 ± 0,48   |

- **Uji Wilcoxon signed-rank** (biaya total & fitness): $W = 0{,}0$, $p = 1{,}86 \times 10^{-9}$ (**signifikan** pada $\alpha = 0{,}05$).
- **Uji-t berpasangan** (biaya total): $t = 14{,}92$, $p = 3{,}88 \times 10^{-15}$ (**signifikan** pada $\alpha = 0{,}05$).

### 3. Ablasi & Penyetelan Parameter

- Hasil penyetelan parameter terkontrol (`output_uas/eksperimen_tuning/ringkasan.csv`) menunjukkan seluruh konfigurasi mencapai **100% valid**, dengan performa terbaik pada `pm = 0,01` (biaya lunak `1,20 ± 2,17`; fitness `0,7333`) dan seleksi `roulette` (biaya lunak `0,00 ± 0,00`; fitness `1,0000`).
- Hasil eksperimen ablasi (`output_uas/eksperimen_ablasi/ringkasan.csv`) pada parameter terbaik menunjukkan **repair operator** menjadi faktor paling menentukan (meningkatkan validitas dari `0%` menjadi `100%` dengan fitness `1,0000`), sementara penambahan **mutasi adaptif** dan **random immigrants** mempercepat penemuan solusi valid pertama secara bertahap (`9,40` → `9,00` → `8,00` generasi).

## Integritas Akademik

Seluruh operator AG (inisialisasi, seleksi roulette & turnamen, crossover satu titik & uniform, mutasi acak & adaptif, elitisme, repair operator, serta random immigrants) ditulis sendiri dari nol tanpa DEAP, PyGAD, atau library AG sejenis.
