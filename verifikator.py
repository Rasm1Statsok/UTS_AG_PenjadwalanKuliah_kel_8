"""Pemeriksa INDEPENDEN jadwal: membaca CSV keluaran + CSV data asli, tanpa memakai kode src/.

Dipakai untuk membuktikan bahwa jadwal yang dihasilkan AG benar-benar valid (bukan sekadar menurut
fungsi fitness program sendiri).

    python verifikator.py --data data --jadwal output/jadwal_terbaik.csv
"""
import argparse
import sys
from collections import defaultdict

import pandas as pd


def jam_ke_menit(t):
    j, m = t.split(".")
    return int(j) * 60 + int(m)


def verifikasi(folder_data, file_jadwal):
    mk = pd.read_csv(f"{folder_data}/mata_kuliah.csv")
    kelas = pd.read_csv(f"{folder_data}/kelas.csv").set_index("kode")["jumlah_mhs"].to_dict()
    ruang = pd.read_csv(f"{folder_data}/ruang.csv").set_index("kode")["kapasitas"].to_dict()
    slot = pd.read_csv(f"{folder_data}/slot.csv")
    dosen = pd.read_csv(f"{folder_data}/dosen.csv")
    kode_dosen = dict(zip(dosen["kode"], dosen["nama"]))
    try:
        blokir = pd.read_csv(f"{folder_data}/blokir.csv")
    except FileNotFoundError:
        blokir = pd.DataFrame(columns=["hari", "slot"])
    j = pd.read_csv(file_jadwal)

    salah = []
    # 1. setiap sesi di data muncul tepat satu kali di jadwal
    kunci_data = sorted(zip(mk["kode"], mk["kelas"]))
    kunci_jadwal = sorted(zip(j["kode_mk"], j["kelas"]))
    if kunci_data != kunci_jadwal:
        salah.append(f"Sesi di jadwal ({len(j)}) tidak sama dengan data ({len(mk)})")

    awal_unit = {int(s): jam_ke_menit(t.split("-")[0]) for s, t in zip(slot["slot"], slot["jam"])}
    akhir_unit = {int(s): jam_ke_menit(t.split("-")[1]) for s, t in zip(slot["slot"], slot["jam"])}
    blok = {(b["hari"], int(b["slot"])) for _, b in blokir.iterrows()}
    n_unit = len(slot)

    pakai = defaultdict(list)    # (jenis, entitas, hari, unit) -> list sesi
    sks = {(r.kode, r.kelas): int(r.sks) for r in mk.itertuples()}
    dosen_sesi = {(r.kode, r.kelas): kode_dosen[r.dosen] for r in mk.itertuples()}
    for r in j.itertuples():
        k = (r.kode_mk, r.kelas)
        d = sks[k]
        if r.unit_selesai - r.unit_mulai + 1 != d:
            salah.append(f"{k}: durasi {r.unit_selesai - r.unit_mulai + 1} unit != {d} sks")
        if r.unit_mulai < 1 or r.unit_selesai > n_unit:
            salah.append(f"{k}: melewati batas hari")
        menit = akhir_unit[r.unit_selesai] - awal_unit[r.unit_mulai]
        if abs(menit - 50 * d) > 0:
            salah.append(f"{k}: rentang waktu {menit} menit != {50 * d}")
        if dosen_sesi[k] != r.dosen:
            salah.append(f"{k}: dosen jadwal {r.dosen} != data {dosen_sesi[k]}")
        mhs = sum(kelas[c] for c in r.kelas.split(";"))
        if mhs > ruang[r.ruang]:
            salah.append(f"{k}: {mhs} mhs > kapasitas {r.ruang} ({ruang[r.ruang]})")
        for u in range(r.unit_mulai, r.unit_selesai + 1):
            if (r.hari, u) in blok:
                salah.append(f"{k}: memakai unit terblokir {r.hari}-{u}")
            pakai[("dosen", r.dosen, r.hari, u)].append(k)
            pakai[("ruang", r.ruang, r.hari, u)].append(k)
            for c in r.kelas.split(";"):
                pakai[("kelas", c, r.hari, u)].append(k)
    for (jenis, e, h, u), daftar in pakai.items():
        if len(daftar) > 1:
            salah.append(f"BENTROK {jenis} {e} {h} unit {u}: {daftar}")
    return salah, len(j)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--jadwal", default="output/jadwal_terbaik.csv")
    a = ap.parse_args()
    salah, n = verifikasi(a.data, a.jadwal)
    if salah:
        print(f"TIDAK VALID ({len(salah)} masalah):")
        print("\n".join(" -", *salah[:30]) if False else "\n".join(" - " + s for s in salah[:30]))
        sys.exit(1)
    print(f"VALID: {n} sesi, tidak ada bentrok dosen/ruang/kelas, kapasitas dan blokir terpenuhi, durasi sesuai SKS.")
