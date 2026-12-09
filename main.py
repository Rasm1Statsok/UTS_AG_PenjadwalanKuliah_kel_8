"""Menjalankan AG satu kali dan menghasilkan jadwal terbaik.

Contoh:
    python main.py                                  # AG dasar (tanpa perbaikan UAS)
    python main.py --repair --adaptif               # AG dengan repair + mutasi adaptif
    python main.py --repair --adaptif --imigran 0.05 --seed 7 --out output_uas
"""
import argparse

from src.data_loader import HARI, muat_data
from src.fitness import BOBOT
from src.ga import KonfigurasiAG, jalankan_ag
from src.output import ekspor, plot_konvergensi, ringkasan_pelanggaran


def main():
    p = argparse.ArgumentParser(description="Penjadwalan kuliah dengan Algoritma Genetika")
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="output")
    p.add_argument("--pop", type=int, default=100)
    p.add_argument("--gen", type=int, default=300)
    p.add_argument("--pc", type=float, default=0.8)
    p.add_argument("--pm", type=float, default=0.05)
    p.add_argument("--seleksi", choices=["turnamen", "roulette"], default="turnamen")
    p.add_argument("--crossover", choices=["uniform", "satu_titik"], default="uniform")
    p.add_argument("--elit", type=int, default=2)
    p.add_argument("--repair", action="store_true", help="aktifkan repair operator")
    p.add_argument("--p-repair", type=float, default=0.3)
    p.add_argument("--adaptif", action="store_true", help="aktifkan mutasi adaptif")
    p.add_argument("--imigran", type=float, default=0.0, help="fraksi random immigrants per generasi")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    data = muat_data(a.data)
    cfg = KonfigurasiAG(ukuran_populasi=a.pop, maks_generasi=a.gen, pc=a.pc, pm=a.pm,
                        seleksi=a.seleksi, crossover=a.crossover, n_elit=a.elit,
                        repair=a.repair, p_repair=a.p_repair, mutasi_adaptif=a.adaptif,
                        imigran=a.imigran, seed=a.seed)
    print(f"Data: {data.n_sesi} sesi ({int(data.durasi.sum())} unit kuliah), {len(data.dosen)} dosen, "
          f"{data.n_ruang} ruang, {len(data.kelas)} kelas, {data.n_hari} hari x {data.slot_per_hari} unit")
    print(f"Bobot: {BOBOT}\nKonfigurasi: {cfg}\n")

    hasil = jalankan_ag(data, cfg, verbose=True)
    daftar = ekspor(hasil.terbaik, data, a.out)
    plot_konvergensi(hasil, f"{a.out}/konvergensi.png")

    print("\n=== JADWAL TERBAIK (jumlah sesi per hari) ===")
    print(daftar.groupby("hari", sort=False).size().reindex(HARI).to_string())
    print("\nJadwal lengkap: lihat jadwal_terbaik.xlsx (sheet Daftar, Grid Semua, dan Kelas ...)")
    print(f"\nFitness terbaik       : {hasil.fitness_terbaik:.6f}  (biaya {hasil.biaya_terbaik:.1f})")
    print(f"Generasi valid pertama: {hasil.generasi_valid_pertama}")
    print(f"Pelanggaran           : {ringkasan_pelanggaran(hasil.terbaik, data)}")
    print(f"Waktu                 : {hasil.waktu_detik:.2f} detik ({hasil.jumlah_evaluasi} evaluasi)")
    print(f"\nFile di folder '{a.out}/': jadwal_terbaik.csv, jadwal_terbaik.xlsx, konvergensi.png")


if __name__ == "__main__":
    main()

