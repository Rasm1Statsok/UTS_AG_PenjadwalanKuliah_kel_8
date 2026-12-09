from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .data_loader import DataJadwal, HARI
from .fitness import BOBOT, evaluasi, jelaskan_pelanggaran


def tabel_daftar(krom, data: DataJadwal) -> pd.DataFrame:
    """Jadwal dalam bentuk daftar: satu baris per sesi kuliah (urut hari, jam, ruang)."""
    baris = []
    for i, (a, r) in enumerate(krom):
        a, r, d = int(a), int(r), int(data.durasi[i])
        h, u = data.indeks_ke_slot(a)
        mk = data.mata_kuliah.iloc[i]
        baris.append({
            "hari": HARI[h], "unit_mulai": u + 1, "unit_selesai": u + d,
            "jam": data.jam_sesi(a, d),
            "kode_mk": mk["kode"], "mata_kuliah": mk["nama"], "sks": d,
            "kelas": data.nama_kelas_sesi(i),
            "dosen": data.dosen["nama"].iloc[data.dosen_idx[i]],
            "ruang": data.ruang["kode"].iloc[r],
            "jumlah_mhs": int(data.jumlah_mhs[i]), "kapasitas_ruang": int(data.kapasitas[r]),
            "_urut": a,
        })
    return (pd.DataFrame(baris).sort_values(["_urut", "ruang"]).drop(columns="_urut").reset_index(drop=True))


def tabel_grid(daftar: pd.DataFrame, data: DataJadwal, kelas=None, dosen=None) -> pd.DataFrame:
    """Tabel unit x hari. Sesi 3 SKS muncul di 3 baris berurutan.

    Isi sel menampilkan nama mata kuliah, kelas (jika tidak disaring per kelas), dan ruang.
    """
    df = daftar
    if kelas is not None:
        df = df[df["kelas"].apply(lambda s: kelas in s.split(";"))]
    if dosen is not None:
        df = df[df["dosen"] == dosen]
    idx = [f"{i + 1} ({j})" for i, j in enumerate(data.jam_slot)]
    grid = pd.DataFrame("", index=idx, columns=HARI)
    for _, b in df.iterrows():
        teks = f"{b.mata_kuliah}" if kelas else f"{b.mata_kuliah} [{b.kelas}]"
        teks += f" ({b.ruang})"
        for u in range(b.unit_mulai, b.unit_selesai + 1):
            sel = grid.at[idx[u - 1], b.hari]
            grid.at[idx[u - 1], b.hari] = teks if not sel else sel + " | " + teks
    return grid


def ringkasan_pelanggaran(krom, data, bobot=None) -> dict:
    bobot = bobot or BOBOT
    ev = evaluasi(krom, data, bobot)
    keras = {k: int(v[0]) for k, v in ev.rinci_keras.items()}
    lunak = {k: int(v[0]) for k, v in ev.rinci_lunak.items()}
    return {**keras, "total_keras": int(ev.keras[0]), **lunak,
            "biaya_lunak_berbobot": float(ev.lunak[0]), "biaya_total": float(ev.biaya[0]),
            "fitness": float(ev.fit[0])}


def ekspor(krom, data: DataJadwal, folder="output", nama="jadwal_terbaik", bobot=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    daftar = tabel_daftar(krom, data)
    daftar.to_csv(folder / f"{nama}.csv", index=False)
    with pd.ExcelWriter(folder / f"{nama}.xlsx") as xw:
        daftar.to_excel(xw, sheet_name="Daftar", index=False)
        tabel_grid(daftar, data).to_excel(xw, sheet_name="Grid Semua")
        for k in data.kelas["kode"]:
            tabel_grid(daftar, data, kelas=k).to_excel(xw, sheet_name=f"Kelas {k}")
        pd.DataFrame([ringkasan_pelanggaran(krom, data, bobot)]).T.rename(columns={0: "nilai"}) \
            .to_excel(xw, sheet_name="Ringkasan")
        pd.DataFrame({"pelanggaran keras": jelaskan_pelanggaran(krom, data) or ["(tidak ada)"]}) \
            .to_excel(xw, sheet_name="Detail Pelanggaran", index=False)
    return daftar


def plot_konvergensi(hasil, path, judul="Konvergensi AG"):
    gen = range(len(hasil.riwayat_biaya))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    a1.plot(gen, hasil.riwayat_biaya, lw=2)
    a1.set_yscale("symlog", linthresh=1.0)
    a1.set_ylim(bottom=-0.1)
    a1.set_xlabel("Generasi"); a1.set_ylabel("Biaya terbaik (skala symlog)")
    a1.set_title("Biaya = 1000 x keras + lunak berbobot"); a1.grid(alpha=.3, which="both")
    a2.plot(gen, hasil.riwayat_keras, lw=2, color="tab:red")
    a2.set_xlabel("Generasi"); a2.set_ylabel("Pelanggaran keras (individu terbaik)")
    a2.set_title("Pelanggaran kendala keras"); a2.grid(alpha=.3)
    if hasil.generasi_valid_pertama is not None:
        for a in (a1, a2):
            a.axvline(hasil.generasi_valid_pertama, ls="--", c="gray")
        a2.text(hasil.generasi_valid_pertama, max(hasil.riwayat_keras) * .9,
                f" valid pertama: gen {hasil.generasi_valid_pertama}", fontsize=8)
    fig.suptitle(judul); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
