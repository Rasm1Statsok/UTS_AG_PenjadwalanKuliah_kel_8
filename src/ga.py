"""Loop evolusi Algoritma Genetika (generational GA dengan elitisme).

Perbaikan UAS (semuanya bisa dihidupkan/dimatikan lewat KonfigurasiAG supaya bisa diuji ablasi):
    repair          : sebagian anak diperbaiki oleh operator.perbaiki (sesi bentrok dipindahkan)
    mutasi_adaptif  : pm naik saat populasi stagnan, kembali ke pm dasar saat ada perbaikan
    imigran         : sebagian anak diganti individu acak baru tiap generasi (menjaga diversitas)
"""
import time
from dataclasses import dataclass, asdict, field

import numpy as np

from .data_loader import DataJadwal
from .fitness import BOBOT, evaluasi
from . import operators as op


@dataclass
class KonfigurasiAG:
    ukuran_populasi: int = 100
    maks_generasi: int = 300
    pc: float = 0.8                   # probabilitas crossover
    pm: float = 0.05                  # probabilitas mutasi per gen (nilai dasar)
    seleksi: str = "turnamen"         # "turnamen" | "roulette"
    k_turnamen: int = 3
    crossover: str = "uniform"        # "uniform" | "satu_titik"
    n_elit: int = 2
    # --- perbaikan UAS
    repair: bool = False
    p_repair: float = 0.3             # peluang sebuah anak diperbaiki
    maks_sesi_repair: int = 10        # paling banyak sesi yang dipindahkan per perbaikan
    mutasi_adaptif: bool = False
    pm_maks: float = 0.1              # batas atas pm adaptif
    stagnasi_acuan: int = 15          # tiap kelipatan ini generasi tanpa perbaikan, pm naik sebesar pm dasar
    imigran: float = 0.0              # fraksi anak yang diganti individu acak (0 = tidak dipakai)
    sesuai_kapasitas: bool = True     # ruang acak hanya dipilih dari ruang berkapasitas cukup
    # --- penghentian
    berhenti_saat_valid: bool = False # True -> berhenti begitu ada individu tanpa pelanggaran keras
    sabar: int | None = None          # berhenti bila biaya terbaik tidak membaik selama sabar generasi
    seed: int = 42


@dataclass
class HasilAG:
    terbaik: np.ndarray
    fitness_terbaik: float
    biaya_terbaik: float
    pelanggaran_keras: int
    biaya_lunak: float
    rinci_lunak: dict
    generasi_valid_pertama: int | None   # None jika tidak pernah valid
    riwayat_terbaik: list                # fitness terbaik per generasi
    riwayat_biaya: list                  # biaya terbaik-sejauh-ini per generasi
    riwayat_keras: list                  # pelanggaran keras individu terbaik per generasi
    riwayat_rata2: list
    riwayat_terburuk: list
    riwayat_pm: list
    waktu_detik: float
    jumlah_evaluasi: int
    konfigurasi: dict = field(default_factory=dict)


def jalankan_ag(data: DataJadwal, cfg: KonfigurasiAG, bobot=None, verbose=False) -> HasilAG:
    bobot = bobot or BOBOT
    rng = np.random.default_rng(cfg.seed)
    pilih = op.SELEKSI[cfg.seleksi]
    silang = op.CROSSOVER[cfg.crossover]
    N = cfg.ukuran_populasi
    kap = cfg.sesuai_kapasitas

    mulai = time.perf_counter()
    pop = op.inisialisasi_populasi(N, data, rng, kap)
    ev = evaluasi(pop, data, bobot)

    r_fit, r_biaya, r_keras, r_rata2, r_buruk, r_pm = [], [], [], [], [], []
    gen_valid, stagnasi = None, 0
    best_krom, best_biaya = None, np.inf
    n_eval = N

    for gen in range(cfg.maks_generasi + 1):
        i = int(np.argmin(ev.biaya))
        if ev.biaya[i] < best_biaya - 1e-12:
            best_biaya, best_krom, stagnasi = float(ev.biaya[i]), pop[i].copy(), 0
        else:
            stagnasi += 1
        if gen_valid is None and ev.keras.min() == 0:
            gen_valid = gen

        pm_t = cfg.pm
        if cfg.mutasi_adaptif:
            pm_t = min(cfg.pm_maks, cfg.pm * (1 + stagnasi / cfg.stagnasi_acuan))

        r_fit.append(float(ev.fit.max()))
        r_biaya.append(best_biaya)
        r_keras.append(int(ev.keras[i]))
        r_rata2.append(float(ev.fit.mean()))
        r_buruk.append(float(ev.fit.min()))
        r_pm.append(pm_t)

        if verbose and (gen % 25 == 0 or gen == cfg.maks_generasi):
            print(f"Gen {gen:4d} | biaya_terbaik={best_biaya:9.1f} keras={int(ev.keras[i]):3d} "
                  f"lunak={ev.lunak[i]:6.1f} pm={pm_t:.3f}")
        if gen == cfg.maks_generasi:
            break
        if cfg.berhenti_saat_valid and gen_valid is not None:
            break
        if cfg.sabar is not None and stagnasi >= cfg.sabar:
            break

        # --- bentuk generasi baru
        elit = op.ambil_elit(pop, ev.fit, cfg.n_elit)
        n_anak = N - len(elit)
        n_im = int(round(cfg.imigran * n_anak))
        n_evol = n_anak - n_im

        anak = []
        if n_evol > 0:
            if cfg.seleksi == "turnamen":
                idx_induk = pilih(ev.fit, n_evol + 1, rng, k=cfg.k_turnamen)
            else:
                idx_induk = pilih(ev.fit, n_evol + 1, rng)

            for j in range(0, n_evol, 2):
                p1, p2 = pop[idx_induk[j]], pop[idx_induk[j + 1]]
                if rng.random() < cfg.pc:
                    a1, a2 = silang(p1, p2, rng)
                else:
                    a1, a2 = p1.copy(), p2.copy()
                for a in (a1, a2):
                    a = op.mutasi_acak(a, pm_t, data, rng, kap)
                    if cfg.repair and rng.random() < cfg.p_repair:
                        a = op.perbaiki(a, data, rng, cfg.maks_sesi_repair)
                    anak.append(a)
        anak = np.array(anak[:n_evol]) if n_evol > 0 else pop[:0].copy()

        if n_im > 0:
            imigran = op.imigran_acak(n_im, data, rng, kap)
            anak = np.concatenate([anak, imigran]) if len(anak) else imigran

        pop = np.concatenate([elit, anak]) if len(elit) else anak
        ev = evaluasi(pop, data, bobot)
        n_eval += N

    akhir = evaluasi(best_krom, data, bobot)
    return HasilAG(
        terbaik=best_krom,
        fitness_terbaik=float(akhir.fit[0]),
        biaya_terbaik=float(akhir.biaya[0]),
        pelanggaran_keras=int(akhir.keras[0]),
        biaya_lunak=float(akhir.lunak[0]),
        rinci_lunak={k: int(v[0]) for k, v in akhir.rinci_lunak.items()},
        generasi_valid_pertama=gen_valid,
        riwayat_terbaik=r_fit, riwayat_biaya=r_biaya, riwayat_keras=r_keras,
        riwayat_rata2=r_rata2, riwayat_terburuk=r_buruk, riwayat_pm=r_pm,
        waktu_detik=time.perf_counter() - mulai,
        jumlah_evaluasi=n_eval,
        konfigurasi=asdict(cfg),
    )
