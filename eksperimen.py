"""Eksperimen terkontrol AG penjadwalan kuliah (UAS).

Mode:
  ablasi : membandingkan AG dasar (UTS) dengan tiap perbaikan operator (repair, mutasi adaptif, imigran)
  grid   : penyetelan parameter (populasi x pc x pm x seleksi), operator perbaikan aktif

Contoh:
  python eksperimen.py --mode ablasi --runs 10 --gen 150
  python eksperimen.py --mode grid --runs 5 --gen 100 --pop 50 100 200 --pc 0.6 0.8 0.9 --pm 0.01 0.05 0.1
  python eksperimen.py --mode grid --runs 30 --gen 150 --pop 100 --pc 0.8 --pm 0.02 --seleksi turnamen
Seed tiap run = seed_awal + indeks run, sama untuk semua konfigurasi (perbandingan adil, reproduksibel).
"""
import argparse
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data_loader import muat_data
from src.ga import KonfigurasiAG, jalankan_ag

ABLASI = {
    "AG dasar (UTS)": dict(),
    "+ repair": dict(repair=True),
    "+ mutasi adaptif": dict(mutasi_adaptif=True),
    "+ imigran acak": dict(imigran=0.05),
    "repair + adaptif": dict(repair=True, mutasi_adaptif=True),
    "repair + adaptif + imigran": dict(repair=True, mutasi_adaptif=True, imigran=0.05),
}


def satu_run(data, label, kw, seed, gen, pop):
    cfg = KonfigurasiAG(ukuran_populasi=pop, maks_generasi=gen, seed=seed, **kw)
    h = jalankan_ag(data, cfg)
    return h, {
        "konfigurasi": label, "seed": seed,
        "valid": h.generasi_valid_pertama is not None,
        "generasi_valid_pertama": h.generasi_valid_pertama,
        "pelanggaran_keras": h.pelanggaran_keras,
        "biaya_lunak": h.biaya_lunak, "biaya_total": h.biaya_terbaik,
        "fitness": h.fitness_terbaik, **h.rinci_lunak,
        "waktu_detik": round(h.waktu_detik, 2),
    }


def ringkas(df):
    return df.groupby("konfigurasi", sort=False).agg(
        n_run=("seed", "count"),
        persen_valid=("valid", lambda s: 100 * s.mean()),
        gen_valid_rata2=("generasi_valid_pertama", "mean"),
        gen_valid_std=("generasi_valid_pertama", "std"),
        keras_rata2=("pelanggaran_keras", "mean"),
        lunak_rata2=("biaya_lunak", "mean"),
        lunak_std=("biaya_lunak", "std"),
        lunak_min=("biaya_lunak", "min"),
        fitness_rata2=("fitness", "mean"),
        fitness_std=("fitness", "std"),
        waktu_rata2_detik=("waktu_detik", "mean"),
    ).round(4)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["ablasi", "grid"], default="ablasi")
    p.add_argument("--data", default="data")
    p.add_argument("--runs", type=int, default=10)
    p.add_argument("--gen", type=int, default=150)
    p.add_argument("--seed-awal", type=int, default=1000)
    p.add_argument("--out", default=None)
    p.add_argument("--pop", type=int, nargs="+", default=[100])
    p.add_argument("--pc", type=float, nargs="+", default=[0.8])
    p.add_argument("--pm", type=float, nargs="+", default=[0.02])
    p.add_argument("--seleksi", nargs="+", default=["turnamen"], choices=["turnamen", "roulette"])
    a = p.parse_args()

    out = Path(a.out or f"output/eksperimen_{a.mode}")
    out.mkdir(parents=True, exist_ok=True)
    data = muat_data(a.data)
    seeds = [a.seed_awal + i for i in range(a.runs)]

    if a.mode == "ablasi":
        konf = [(lbl, kw, 100) for lbl, kw in ABLASI.items()]
    else:
        konf = []
        for pop, pc, pm, sel in product(a.pop, a.pc, a.pm, a.seleksi):
            konf.append((f"pop={pop} pc={pc} pm={pm} {sel}",
                         dict(pc=pc, pm=pm, seleksi=sel, repair=True), pop))

    baris, kurva = [], {}
    for label, kw, pop in konf:
        kurva[label] = []
        for sd in seeds:
            h, r = satu_run(data, label, kw, sd, a.gen, pop)
            baris.append(r)
            kurva[label].append(h.riwayat_biaya)
        sub = pd.DataFrame(baris)
        sub = sub[sub.konfigurasi == label]
        print(f"{label:34s} valid={100 * sub.valid.mean():5.1f}%  keras={sub.pelanggaran_keras.mean():5.2f}  "
              f"lunak={sub.biaya_lunak.mean():6.2f}  waktu={sub.waktu_detik.mean():5.1f}s", flush=True)

    df = pd.DataFrame(baris)
    df.to_csv(out / "hasil_run.csv", index=False)
    rg = ringkas(df)
    rg.to_csv(out / "ringkasan.csv")
    print("\n=== RINGKASAN ===")
    print(rg.to_string())

    plt.figure(figsize=(9, 5))
    for label, k in kurva.items():
        plt.semilogy(np.mean(k, axis=0), label=label)
    plt.xlabel("Generasi"); plt.ylabel(f"Rata-rata biaya terbaik ({a.runs} run, skala log)")
    plt.title("Konvergensi per konfigurasi"); plt.grid(alpha=.3, which="both")
    plt.legend(fontsize=7); plt.tight_layout(); plt.savefig(out / "konvergensi_rata2.png", dpi=150); plt.close()

    plt.figure(figsize=(max(7, len(kurva) * 1.3), 5))
    plt.boxplot([df[df.konfigurasi == l]["biaya_total"] for l in kurva], tick_labels=list(kurva))
    plt.yscale("symlog"); plt.xticks(rotation=25, ha="right", fontsize=7)
    plt.ylabel("Biaya akhir (symlog)"); plt.title(f"Sebaran biaya akhir ({a.runs} seed)")
    plt.grid(alpha=.3, axis="y"); plt.tight_layout(); plt.savefig(out / "boxplot_biaya.png", dpi=150); plt.close()


if __name__ == "__main__":
    main()
