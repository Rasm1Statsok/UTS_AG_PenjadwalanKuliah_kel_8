"""Eksperimen terkontrol AG penjadwalan kuliah (UAS).

Mode:
  ablasi  : membandingkan AG dasar (UTS) dengan tiap perbaikan operator (repair, mutasi adaptif, imigran)
  tuning  : eksperimen terkontrol (OFAT) untuk pop (50/100/200), pc (0.6/0.8/0.9), pm (0.01/0.05/0.1), seleksi
  grid    : penyetelan parameter penuh (populasi x pc x pm x seleksi), operator perbaikan aktif
  banding : perbandingan 30 run antara AG terbaik (UAS) vs AG dasar (UTS) + uji statistik (Wilcoxon & t-test)

Contoh:
  python eksperimen.py --mode ablasi --runs 10 --gen 150
  python eksperimen.py --mode grid --runs 5 --gen 100 --pop 50 100 200 --pc 0.6 0.8 0.9 --pm 0.01 0.05 0.1 --seleksi turnamen roulette
  python eksperimen.py --mode banding --runs 30 --gen 150 --pop 100 --pc 0.8 --pm 0.05 --seleksi turnamen --adaptif --imigran 0.05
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
from scipy import stats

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
        "waktu_detik": round(h.waktu_detik, 3),
    }


def ringkas(df):
    return df.groupby("konfigurasi", sort=False).agg(
        n_run=("seed", "count"),
        persen_valid=("valid", lambda s: 100 * s.mean()),
        gen_valid_rata2=("generasi_valid_pertama", "mean"),
        gen_valid_std=("generasi_valid_pertama", "std"),
        keras_rata2=("pelanggaran_keras", "mean"),
        keras_std=("pelanggaran_keras", "std"),
        lunak_rata2=("biaya_lunak", "mean"),
        lunak_std=("biaya_lunak", "std"),
        lunak_min=("biaya_lunak", "min"),
        biaya_rata2=("biaya_total", "mean"),
        biaya_std=("biaya_total", "std"),
        fitness_rata2=("fitness", "mean"),
        fitness_std=("fitness", "std"),
        waktu_rata2_detik=("waktu_detik", "mean"),
        waktu_std_detik=("waktu_detik", "std"),
    ).round(4)


def uji_statistik_berpasangan(df, label_a, label_b):
    """Uji-t berpasangan dan Wilcoxon signed-rank pada biaya_total & fitness (berpasangan per seed)."""
    a = df[df["konfigurasi"] == label_a].sort_values("seed")
    b = df[df["konfigurasi"] == label_b].sort_values("seed")
    hasil = []
    for metrik in ("biaya_total", "fitness", "biaya_lunak", "waktu_detik"):
        xa, xb = a[metrik].to_numpy(dtype=float), b[metrik].to_numpy(dtype=float)
        diff = xa - xb
        if np.allclose(diff, 0.0):
            t_stat, t_p, w_stat, w_p = 0.0, 1.0, 0.0, 1.0
        else:
            t_res = stats.ttest_rel(xa, xb)
            t_stat, t_p = float(t_res.statistic), float(t_res.pvalue)
            try:
                w_res = stats.wilcoxon(xa, xb)
                w_stat, w_p = float(w_res.statistic), float(w_res.pvalue)
            except ValueError:
                w_stat, w_p = np.nan, np.nan
        hasil.append({
            "metrik": metrik,
            f"rata2_{label_a}": round(float(xa.mean()), 4),
            f"std_{label_a}": round(float(xa.std(ddof=1)), 4) if len(xa) > 1 else 0.0,
            f"rata2_{label_b}": round(float(xb.mean()), 4),
            f"std_{label_b}": round(float(xb.std(ddof=1)), 4) if len(xb) > 1 else 0.0,
            "t_stat": round(t_stat, 4),
            "t_pvalue": t_p,
            "wilcoxon_stat": round(w_stat, 4) if not np.isnan(w_stat) else np.nan,
            "wilcoxon_pvalue": w_p,
            "signifikan_0.05": bool(w_p < 0.05) if not np.isnan(w_p) else bool(t_p < 0.05),
        })
    return pd.DataFrame(hasil)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["ablasi", "tuning", "grid", "banding"], default="ablasi")
    p.add_argument("--data", default="data")
    p.add_argument("--runs", type=int, default=10)
    p.add_argument("--gen", type=int, default=150)
    p.add_argument("--seed-awal", type=int, default=1000)
    p.add_argument("--out", default=None)
    p.add_argument("--pop", type=int, nargs="+", default=[100])
    p.add_argument("--pc", type=float, nargs="+", default=[0.8])
    p.add_argument("--pm", type=float, nargs="+", default=[0.05])
    p.add_argument("--seleksi", nargs="+", default=["turnamen"], choices=["turnamen", "roulette"])
    p.add_argument("--adaptif", action="store_true", help="aktifkan mutasi adaptif pada mode tuning/grid/banding")
    p.add_argument("--imigran", type=float, default=0.0, help="fraksi random immigrants pada mode tuning/grid/banding")
    a = p.parse_args()

    out = Path(a.out or f"output_uas/eksperimen_{a.mode}")
    out.mkdir(parents=True, exist_ok=True)
    data = muat_data(a.data)
    seeds = [a.seed_awal + i for i in range(a.runs)]

    if a.mode == "ablasi":
        base = dict(pc=a.pc[0], pm=a.pm[0], seleksi=a.seleksi[0])
        konf = [(lbl, {**base, **kw}, a.pop[0]) for lbl, kw in ABLASI.items()]
    elif a.mode == "tuning":
        dasar = dict(pc=0.8, pm=0.05, seleksi="turnamen", repair=True,
                     mutasi_adaptif=a.adaptif, imigran=a.imigran)
        konf = [
            ("pop=50 (pc=0.8 pm=0.05 turnamen)", dasar, 50),
            ("pop=100 (dasar)", dasar, 100),
            ("pop=200 (pc=0.8 pm=0.05 turnamen)", dasar, 200),
            ("pc=0.6 (pop=100 pm=0.05 turnamen)", {**dasar, "pc": 0.6}, 100),
            ("pc=0.9 (pop=100 pm=0.05 turnamen)", {**dasar, "pc": 0.9}, 100),
            ("pm=0.01 (pop=100 pc=0.8 turnamen)", {**dasar, "pm": 0.01}, 100),
            ("pm=0.10 (pop=100 pc=0.8 turnamen)", {**dasar, "pm": 0.10}, 100),
            ("seleksi=roulette (pop=100)", {**dasar, "seleksi": "roulette"}, 100),
        ]
    elif a.mode == "grid":
        konf = []
        for pop, pc, pm, sel in product(a.pop, a.pc, a.pm, a.seleksi):
            konf.append((
                f"pop={pop} pc={pc} pm={pm} {sel}",
                dict(pc=pc, pm=pm, seleksi=sel, repair=True, mutasi_adaptif=a.adaptif, imigran=a.imigran),
                pop,
            ))
    else:  # banding: AG Terbaik (UAS) vs AG Dasar (UTS)
        pop, pc, pm, sel = a.pop[0], a.pc[0], a.pm[0], a.seleksi[0]
        konf = [
            ("AG dasar (UTS)", dict(pc=pc, pm=pm, seleksi=sel), pop),
            ("AG terbaik (UAS)", dict(pc=pc, pm=pm, seleksi=sel, repair=True,
                                      mutasi_adaptif=a.adaptif, imigran=a.imigran), pop),
        ]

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
              f"lunak={sub.biaya_lunak.mean():6.2f}  waktu={sub.waktu_detik.mean():5.2f}s", flush=True)

    df = pd.DataFrame(baris)
    df.to_csv(out / "hasil_run.csv", index=False)
    rg = ringkas(df)
    rg.to_csv(out / "ringkasan.csv")
    print("\n=== RINGKASAN ===")
    print(rg.to_string())

    if a.mode == "banding":
        uji = uji_statistik_berpasangan(df, "AG dasar (UTS)", "AG terbaik (UAS)")
        uji.to_csv(out / "uji_statistik.csv", index=False)
        print("\n=== UJI STATISTIK (UTS vs UAS) ===")
        print(uji.to_string(index=False))

    plt.figure(figsize=(9, 5))
    for label, k in kurva.items():
        plt.plot(np.mean(k, axis=0), label=label)
    plt.yscale("symlog", linthresh=1.0)
    plt.ylim(bottom=-0.1)
    plt.xlabel("Generasi")
    plt.ylabel(f"Rata-rata biaya terbaik ({a.runs} run, skala symlog)")
    plt.title("Konvergensi per konfigurasi")
    plt.grid(alpha=.3, which="both")
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(out / "konvergensi_rata2.png", dpi=150)
    plt.close()

    plt.figure(figsize=(max(7, len(kurva) * 1.3), 5))
    plt.boxplot([df[df.konfigurasi == l]["biaya_total"] for l in kurva], tick_labels=list(kurva))
    plt.yscale("symlog")
    plt.xticks(rotation=25, ha="right", fontsize=7)
    plt.ylabel("Biaya akhir (symlog)")
    plt.title(f"Sebaran biaya akhir ({a.runs} seed)")
    plt.grid(alpha=.3, axis="y")
    plt.tight_layout()
    plt.savefig(out / "boxplot_biaya.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
