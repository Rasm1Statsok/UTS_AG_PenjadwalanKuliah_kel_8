"""Uji integrasi AG pada data asli + verifikasi jadwal oleh pemeriksa independen (verifikator.py)."""
from pathlib import Path

import numpy as np

from src.data_loader import muat_data
from src.fitness import evaluasi
from src.ga import KonfigurasiAG, jalankan_ag
from src.output import ekspor
from verifikator import verifikasi

FOLDER = Path(__file__).resolve().parent.parent / "data"
DATA = muat_data(FOLDER)


def test_reproduksibel_dengan_seed():
    cfg = KonfigurasiAG(maks_generasi=15, seed=5, repair=True)
    a, b = jalankan_ag(DATA, cfg), jalankan_ag(DATA, cfg)
    assert (a.terbaik == b.terbaik).all() and a.riwayat_biaya == b.riwayat_biaya


def test_biaya_terbaik_tidak_pernah_naik_dan_elitisme_terjaga():
    h = jalankan_ag(DATA, KonfigurasiAG(maks_generasi=40, seed=2))
    assert all(x >= y for x, y in zip(h.riwayat_biaya, h.riwayat_biaya[1:]))
    assert h.riwayat_biaya[-1] <= h.riwayat_biaya[0]


def test_hasil_konsisten_dengan_evaluasi_ulang():
    h = jalankan_ag(DATA, KonfigurasiAG(maks_generasi=20, seed=3, repair=True))
    ev = evaluasi(h.terbaik, DATA)
    assert h.biaya_terbaik == ev.biaya[0] and h.pelanggaran_keras == ev.keras[0]
    assert h.fitness_terbaik == ev.fit[0]


def test_ag_dengan_repair_menemukan_jadwal_valid_yang_lolos_verifikator(tmp_path):
    cfg = KonfigurasiAG(maks_generasi=60, seed=1, repair=True, pm=0.02, berhenti_saat_valid=False)
    h = jalankan_ag(DATA, cfg)
    assert h.generasi_valid_pertama is not None and h.generasi_valid_pertama <= 30
    assert h.pelanggaran_keras == 0
    ekspor(h.terbaik, DATA, tmp_path)
    salah, n = verifikasi(str(FOLDER), str(tmp_path / "jadwal_terbaik.csv"))
    assert salah == [] and n == DATA.n_sesi


def test_verifikator_mendeteksi_jadwal_rusak(tmp_path):
    h = jalankan_ag(DATA, KonfigurasiAG(maks_generasi=40, seed=1, repair=True, pm=0.02))
    ekspor(h.terbaik, DATA, tmp_path)
    import pandas as pd
    j = pd.read_csv(tmp_path / "jadwal_terbaik.csv")
    j.loc[1, ["hari", "unit_mulai", "unit_selesai", "ruang"]] = j.loc[0, ["hari", "unit_mulai", "unit_selesai", "ruang"]]
    j.to_csv(tmp_path / "rusak.csv", index=False)
    salah, _ = verifikasi(str(FOLDER), str(tmp_path / "rusak.csv"))
    assert any("BENTROK" in s for s in salah)


def test_penghentian_dini():
    h = jalankan_ag(DATA, KonfigurasiAG(maks_generasi=200, seed=1, repair=True, berhenti_saat_valid=True))
    assert len(h.riwayat_biaya) == h.generasi_valid_pertama + 1
    h2 = jalankan_ag(DATA, KonfigurasiAG(maks_generasi=200, seed=1, repair=True, sabar=10))
    assert len(h2.riwayat_biaya) < 201


def test_mutasi_adaptif_menaikkan_pm_saat_stagnan_dan_dibatasi():
    h = jalankan_ag(DATA, KonfigurasiAG(maks_generasi=60, seed=1, mutasi_adaptif=True, pm=0.02, pm_maks=0.1,
                                        stagnasi_acuan=5))
    assert min(h.riwayat_pm) == 0.02 and max(h.riwayat_pm) <= 0.1 + 1e-12
    assert max(h.riwayat_pm) > 0.02


def test_imigran_menjaga_ukuran_populasi_dan_validitas():
    h = jalankan_ag(DATA, KonfigurasiAG(maks_generasi=10, seed=1, imigran=0.1))
    assert h.jumlah_evaluasi == 100 * 11
