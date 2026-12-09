"""Fungsi fitness dan pengecekan kendala penjadwalan kuliah (versi UAS).

Representasi kromosom
    kromosom : array (n_sesi, 2); gen ke-i = (unit_awal_global, indeks_ruang) untuk sesi ke-i
               (urutan sesi = urutan baris mata_kuliah.csv).
    populasi : array (N, n_sesi, 2).
    Sesi ke-i menempati unit awal, awal+1, ..., awal+sks-1 (sks unit berurutan, @50 menit).

Kendala KERAS (jadwal valid jika semuanya 0). Tiap kendala dihitung per (entitas, unit): bila k sesi
menempati entitas yang sama pada unit yang sama, pelanggarannya k - 1.
    1. dosen_bentrok  : dosen mengajar dua sesi pada unit yang sama
    2. ruang_bentrok  : ruang dipakai dua sesi pada unit yang sama
    3. kelas_bentrok  : kelas mahasiswa punya dua sesi pada unit yang sama (sesi gabungan dihitung
                        untuk setiap kelas yang ikut)
    4. kapasitas      : jumlah mahasiswa sesi melebihi kapasitas ruang (1 per sesi)
    5. unit_terblokir : sesi memakai unit yang diblokir (mis. Jumat 12.00-12.50), 1 per unit
    6. lintas_hari    : sesi tidak muat di sisa hari (selesai setelah unit terakhir), 1 per sesi

Kendala LUNAK (tidak membuat jadwal tidak valid, hanya menambah biaya):
    - preferensi_dosen : jumlah unit sesi yang jatuh pada waktu tidak disukai dosen
    - jeda_kelas       : unit kosong di antara kuliah satu kelas pada hari yang sama, di luar
                         JEDA_WAJAR unit (waktu istirahat/makan siang yang wajar)
    - padat_kelas      : unit kuliah berturut-turut milik satu kelas melebihi MAKS_BERUNTUN unit
    - padat_dosen      : unit mengajar berturut-turut milik satu dosen melebihi MAKS_BERUNTUN unit

Fungsi tujuan
    biaya   = BOBOT["keras"] * (jumlah pelanggaran keras) + sum(bobot_lunak * pelanggaran_lunak)
    fitness = 1 / (1 + biaya)          -> makin besar makin baik; fitness 1.0 hanya jika biaya = 0
Bobot keras (1000) jauh lebih besar daripada bobot lunak (1..3) sehingga satu pelanggaran keras
selalu lebih "mahal" daripada beberapa pelanggaran lunak: AG memprioritaskan jadwal valid lebih dulu,
baru memperbaiki kualitas.
"""
from dataclasses import dataclass

import numpy as np

from .data_loader import DataJadwal, HARI

BOBOT = {
    "keras": 1000.0,
    "preferensi_dosen": 3.0,
    "jeda_kelas": 1.0,
    "padat_kelas": 2.0,
    "padat_dosen": 2.0,
}
JEDA_WAJAR = 2        # unit kosong (100 menit) di antara dua kuliah masih dianggap wajar
MAKS_BERUNTUN = 6     # maksimum unit kuliah berturut-turut tanpa istirahat (300 menit)
NAMA_KERAS = ("dosen_bentrok", "ruang_bentrok", "kelas_bentrok", "kapasitas",
              "unit_terblokir", "lintas_hari")
NAMA_LUNAK = ("preferensi_dosen", "jeda_kelas", "padat_kelas", "padat_dosen")


# ------------------------------------------------------------------ validasi
def validasi_kromosom(krom, data: DataJadwal):
    """Pastikan bentuk, tipe, dan rentang nilai kromosom/populasi sesuai data. Raise ValueError jika tidak."""
    a = np.asarray(krom)
    if a.ndim not in (2, 3) or a.shape[-2:] != (data.n_sesi, 2):
        raise ValueError(f"Bentuk kromosom harus (n_sesi={data.n_sesi}, 2) atau (N, {data.n_sesi}, 2); "
                         f"diterima {a.shape}")
    if not np.issubdtype(a.dtype, np.integer):
        raise ValueError(f"Kromosom harus bertipe integer; diterima {a.dtype}")
    if a.size:
        if a[..., 0].min() < 0 or a[..., 0].max() >= data.n_slot:
            raise ValueError(f"Unit awal di luar rentang 0..{data.n_slot - 1}")
        if a[..., 1].min() < 0 or a[..., 1].max() >= data.n_ruang:
            raise ValueError(f"Ruang di luar rentang 0..{data.n_ruang - 1}")
    return a


def _ke_populasi(krom, data):
    a = validasi_kromosom(krom, data)
    return (a[None], True) if a.ndim == 2 else (a, False)


# ------------------------------------------------------------------ inti perhitungan (vektor)
def _cacah(entitas, unit, n_entitas, n_slot):
    """Jumlah sesi per (individu, entitas, unit). entitas: (U,) atau (N,U); unit: (N,U)."""
    N = unit.shape[0]
    ukuran = n_entitas * n_slot
    kunci = entitas * n_slot + unit + np.arange(N)[:, None] * ukuran
    return np.bincount(kunci.ravel(), minlength=N * ukuran).reshape(N, n_entitas, n_slot)


def _kelebihan(cacah):
    return np.maximum(cacah - 1, 0).sum(axis=(1, 2))


def _jeda_berlebih(hunian):
    """hunian: (N, E, H, D) bool. Unit kosong di antara kuliah pertama dan terakhir, di atas JEDA_WAJAR."""
    D = hunian.shape[-1]
    ada = hunian.any(-1)
    awal = hunian.argmax(-1)
    akhir = D - 1 - hunian[..., ::-1].argmax(-1)
    rentang = np.where(ada, akhir - awal + 1, 0)
    kosong = rentang - hunian.sum(-1)
    return np.maximum(kosong - JEDA_WAJAR, 0).sum(axis=(1, 2))


def _berturut_berlebih(hunian):
    """hunian: (N, E, H, D) bool. Jumlah unit yang melewati MAKS_BERUNTUN unit berturut-turut."""
    run = np.zeros(hunian.shape[:-1], dtype=int)
    lebih = np.zeros(hunian.shape[0], dtype=int)
    for d in range(hunian.shape[-1]):
        run = (run + 1) * hunian[..., d]
        lebih += (run > MAKS_BERUNTUN).sum(axis=(1, 2))
    return lebih


def hitung(pop, data: DataJadwal):
    """Semua komponen pelanggaran untuk populasi (N,S,2) -> (dict keras, dict lunak), nilai array (N,)."""
    awal, ruang = pop[:, :, 0], pop[:, :, 1]
    T, D = data.n_slot, data.slot_per_hari
    unit = np.minimum(awal[:, data.u_sesi] + data.u_off[None, :], T - 1)        # (N, U)
    unit_k = np.minimum(awal[:, data.uk_sesi] + data.uk_off[None, :], T - 1)    # (N, UK)

    c_dosen = _cacah(data.dosen_idx[data.u_sesi], unit, len(data.dosen), T)
    c_ruang = _cacah(ruang[:, data.u_sesi], unit, data.n_ruang, T)
    c_kelas = _cacah(data.uk_kelas, unit_k, len(data.kelas), T)

    keras = {
        "dosen_bentrok": _kelebihan(c_dosen),
        "ruang_bentrok": _kelebihan(c_ruang),
        "kelas_bentrok": _kelebihan(c_kelas),
        "kapasitas": (data.jumlah_mhs[None, :] > data.kapasitas[ruang]).sum(axis=1),
        "unit_terblokir": data.terblokir[unit].sum(axis=1),
        "lintas_hari": ((awal % D) + data.durasi[None, :] > D).sum(axis=1),
    }

    N = pop.shape[0]
    h_kelas = (c_kelas > 0).reshape(N, len(data.kelas), data.n_hari, D)
    h_dosen = (c_dosen > 0).reshape(N, len(data.dosen), data.n_hari, D)
    lunak = {
        "preferensi_dosen": data.tidak_disukai[data.dosen_idx[data.u_sesi][None, :], unit].sum(axis=1),
        "jeda_kelas": _jeda_berlebih(h_kelas),
        "padat_kelas": _berturut_berlebih(h_kelas),
        "padat_dosen": _berturut_berlebih(h_dosen),
    }
    return keras, lunak


@dataclass
class Evaluasi:
    keras: np.ndarray        # (N,) total pelanggaran keras
    lunak: np.ndarray        # (N,) total biaya lunak (sudah berbobot)
    biaya: np.ndarray        # (N,)
    fit: np.ndarray          # (N,)
    rinci_keras: dict
    rinci_lunak: dict


def evaluasi(krom, data: DataJadwal, bobot=None) -> Evaluasi:
    """Evaluasi lengkap (satu kali hitung). Menerima populasi (N,S,2) atau satu kromosom (S,2)."""
    bobot = bobot or BOBOT
    pop, _ = _ke_populasi(krom, data)
    rk, rl = hitung(pop, data)
    keras = sum(rk.values())
    lunak = sum(bobot[k] * v for k, v in rl.items())
    biaya = bobot["keras"] * keras + lunak
    return Evaluasi(keras=keras, lunak=lunak, biaya=biaya, fit=1.0 / (1.0 + biaya),
                    rinci_keras=rk, rinci_lunak=rl)


# ------------------------------------------------------------------ API ringkas
def total_pelanggaran(krom, data: DataJadwal):
    """Total pelanggaran kendala keras. Satu kromosom: (int, {nama: int}); populasi: (array, {nama: array})."""
    pop, tunggal = _ke_populasi(krom, data)
    rk, _ = hitung(pop, data)
    total = sum(rk.values())
    if tunggal:
        return int(total[0]), {k: int(v[0]) for k, v in rk.items()}
    return total, rk


def fitness(krom, data: DataJadwal, bobot=None):
    """fitness = 1 / (1 + biaya berbobot). Populasi -> array (N,), satu kromosom -> float."""
    pop, tunggal = _ke_populasi(krom, data)
    f = evaluasi(pop, data, bobot).fit
    return float(f[0]) if tunggal else f


def biaya(krom, data: DataJadwal, bobot=None):
    pop, tunggal = _ke_populasi(krom, data)
    b = evaluasi(pop, data, bobot).biaya
    return float(b[0]) if tunggal else b


def pelanggaran_lunak(krom, data: DataJadwal) -> dict:
    """Kendala lunak untuk SATU kromosom: {nama: jumlah (belum berbobot)}."""
    krom = validasi_kromosom(krom, data)
    if krom.ndim != 2:
        raise ValueError("pelanggaran_lunak hanya menerima satu kromosom")
    _, rl = hitung(krom[None], data)
    return {k: int(v[0]) for k, v in rl.items()}


# ------------------------------------------------------------------ pengecekan detail (satu kromosom)
def unit_sesi(krom, data, i):
    """Daftar unit global yang ditempati sesi i."""
    return [int(krom[i, 0]) + o for o in range(int(data.durasi[i]))]


def pelanggaran_keras(krom, data: DataJadwal) -> dict:
    """Rincian kendala keras untuk SATU kromosom: {nama: (jumlah, detail)}.

    Ditulis dengan perulangan sederhana (bukan vektor) sehingga bisa dipakai sebagai pemeriksa
    independen terhadap `hitung`. detail:
      bentrok   -> list (indeks_entitas, unit, [indeks sesi])
      kapasitas -> list (indeks sesi, indeks ruang, jumlah_mhs, kapasitas)
      terblokir -> list (indeks sesi, unit)
      lintas    -> list indeks sesi
    """
    krom = validasi_kromosom(krom, data)
    if krom.ndim != 2:
        raise ValueError("pelanggaran_keras hanya menerima satu kromosom")
    D = data.slot_per_hari
    kel = {"dosen_bentrok": {}, "ruang_bentrok": {}, "kelas_bentrok": {}}
    terblokir, lintas = [], []
    for i in range(data.n_sesi):
        awal, r = int(krom[i, 0]), int(krom[i, 1])
        if awal % D + int(data.durasi[i]) > D:
            lintas.append(i)
        for u in unit_sesi(krom, data, i):
            u = min(u, data.n_slot - 1)      # sama dengan hitung(): unit di luar pekan dijepit
            kel["dosen_bentrok"].setdefault((int(data.dosen_idx[i]), u), []).append(i)
            kel["ruang_bentrok"].setdefault((r, u), []).append(i)
            for k in data.kelas_sesi[i]:
                kel["kelas_bentrok"].setdefault((int(k), u), []).append(i)
            if data.terblokir[u]:
                terblokir.append((i, u))
    hasil = {}
    for nama, grup in kel.items():
        detail = [(e, u, idx) for (e, u), idx in sorted(grup.items()) if len(idx) > 1]
        hasil[nama] = (sum(len(idx) - 1 for _, _, idx in detail), detail)
    lebih = [(i, int(krom[i, 1]), int(data.jumlah_mhs[i]), int(data.kapasitas[krom[i, 1]]))
             for i in range(data.n_sesi) if data.jumlah_mhs[i] > data.kapasitas[krom[i, 1]]]
    hasil["kapasitas"] = (len(lebih), lebih)
    hasil["unit_terblokir"] = (len(terblokir), terblokir)
    hasil["lintas_hari"] = (len(lintas), lintas)
    return hasil


def jelaskan_pelanggaran(krom, data: DataJadwal) -> list:
    """Daftar pelanggaran keras dalam kalimat yang mudah dibaca. List kosong = jadwal valid."""
    pesan = []
    nama_entitas = {"dosen_bentrok": ("Dosen", data.dosen["nama"]),
                    "ruang_bentrok": ("Ruang", data.ruang["kode"]),
                    "kelas_bentrok": ("Kelas", data.kelas["kode"])}
    rinci = pelanggaran_keras(krom, data)
    kode = data.mata_kuliah["kode"]
    for nama, (label, daftar) in nama_entitas.items():
        for e, u, idx in rinci[nama][1]:
            h, sl = data.indeks_ke_slot(u)
            mk = ", ".join(f"{kode.iloc[i]}({data.nama_kelas_sesi(i)})" for i in idx)
            pesan.append(f"{label} {daftar.iloc[e]} bentrok pada {HARI[h]} unit {sl + 1}: {mk}")
    for i, r, mhs, kap in rinci["kapasitas"][1]:
        pesan.append(f"Kapasitas: {kode.iloc[i]} ({mhs} mhs) di ruang {data.ruang['kode'].iloc[r]} (kapasitas {kap})")
    for i, u in rinci["unit_terblokir"][1]:
        h, sl = data.indeks_ke_slot(u)
        pesan.append(f"Sesi {kode.iloc[i]} memakai unit terblokir {HARI[h]} unit {sl + 1}")
    for i in rinci["lintas_hari"][1]:
        pesan.append(f"Sesi {kode.iloc[i]} melewati akhir hari")
    return pesan
