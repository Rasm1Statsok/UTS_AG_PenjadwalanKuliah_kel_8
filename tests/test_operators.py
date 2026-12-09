"""Unit test src/operators.py."""
from pathlib import Path

import numpy as np
import pytest

from src import operators as op
from src.data_loader import muat_data
from src.fitness import evaluasi, total_pelanggaran

DATA = muat_data(Path(__file__).resolve().parent.parent / "data")


def sah(pop):
    """Semua unit awal sah (tidak lintas hari) dan ruang dalam rentang."""
    pop = np.atleast_3d(pop) if pop.ndim == 2 else pop
    for krom in pop:
        for i, (a, r) in enumerate(krom):
            assert a in DATA.awal_sah[i]
            assert 0 <= r < DATA.n_ruang


def test_inisialisasi_sah_dan_sesuai_kapasitas():
    pop = op.inisialisasi_populasi(40, DATA, np.random.default_rng(0))
    assert pop.shape == (40, DATA.n_sesi, 2)
    sah(pop)
    assert total_pelanggaran(pop, DATA)[1]["lintas_hari"].sum() == 0
    assert total_pelanggaran(pop, DATA)[1]["kapasitas"].sum() == 0


def test_inisialisasi_acak_penuh_bisa_melanggar_kapasitas():
    pop = op.inisialisasi_populasi(40, DATA, np.random.default_rng(0), sesuai_kapasitas=False)
    assert total_pelanggaran(pop, DATA)[1]["kapasitas"].sum() > 0


def test_inisialisasi_reproduksibel():
    a = op.inisialisasi_populasi(5, DATA, np.random.default_rng(9))
    b = op.inisialisasi_populasi(5, DATA, np.random.default_rng(9))
    assert (a == b).all()


def test_turnamen_memilih_yang_bagus():
    fit = np.array([0.1] * 9 + [1.0])
    idx = op.seleksi_turnamen(fit, 2000, np.random.default_rng(0), k=3)
    assert (idx == 9).mean() > 0.2          # peluang dasar 0.1, turnamen k=3 -> ~0.27


def test_roulette_sebanding_fitness():
    fit = np.array([1.0, 3.0])
    idx = op.seleksi_roulette(fit, 20000, np.random.default_rng(0))
    assert (idx == 1).mean() == pytest.approx(0.75, abs=0.02)
    assert idx.max() <= 1


@pytest.mark.parametrize("fn", [op.crossover_satu_titik, op.crossover_uniform])
def test_crossover_hanya_menukar_gen_utuh(fn):
    rng = np.random.default_rng(1)
    p1, p2 = op.inisialisasi_populasi(2, DATA, rng)
    a1, a2 = fn(p1, p2, rng)
    for i in range(DATA.n_sesi):                       # tiap gen anak = gen salah satu induk
        assert tuple(a1[i]) in (tuple(p1[i]), tuple(p2[i]))
        assert tuple(a2[i]) in (tuple(p1[i]), tuple(p2[i]))
        assert {tuple(a1[i]), tuple(a2[i])} == {tuple(p1[i]), tuple(p2[i])}
    sah(np.array([a1, a2]))


def test_mutasi_nol_tidak_mengubah_dan_tidak_memodifikasi_induk():
    rng = np.random.default_rng(2)
    k = op.inisialisasi_populasi(1, DATA, rng)[0]
    asli = k.copy()
    assert (op.mutasi_acak(k, 0.0, DATA, rng) == k).all()
    op.mutasi_acak(k, 1.0, DATA, rng)
    assert (k == asli).all()


def test_mutasi_menghasilkan_gen_sah():
    rng = np.random.default_rng(3)
    k = op.inisialisasi_populasi(1, DATA, rng)[0]
    m = op.mutasi_acak(k, 1.0, DATA, rng)
    sah(np.array([m]))
    assert (m != k).any()


def test_elit():
    pop = np.arange(5)[:, None, None] * np.ones((5, 2, 2), dtype=int)
    fit = np.array([0.1, 0.9, 0.5, 0.95, 0.2])
    assert (op.ambil_elit(pop, fit, 2)[:, 0, 0] == [3, 1]).all()
    assert len(op.ambil_elit(pop, fit, 0)) == 0


def test_repair_mengurangi_pelanggaran_keras_dan_tetap_sah():
    rng = np.random.default_rng(4)
    pop = op.inisialisasi_populasi(20, DATA, rng)
    sebelum = evaluasi(pop, DATA).keras
    sesudah_pop = np.array([op.perbaiki(k, DATA, rng, maks_sesi=1000) for k in pop])
    sesudah = evaluasi(sesudah_pop, DATA).keras
    sah(sesudah_pop)
    assert (sesudah <= sebelum).all() and sesudah.sum() < sebelum.sum() * 0.2


def test_repair_tidak_memodifikasi_masukan_dan_hasil_reproduksibel():
    k = op.inisialisasi_populasi(1, DATA, np.random.default_rng(5))[0]
    asli = k.copy()
    a = op.perbaiki(k, DATA, np.random.default_rng(7))
    b = op.perbaiki(k, DATA, np.random.default_rng(7))
    assert (k == asli).all() and (a == b).all()


def test_repair_membatasi_jumlah_sesi_yang_berpindah():
    rng = np.random.default_rng(6)
    k = op.inisialisasi_populasi(1, DATA, rng)[0]
    hasil = op.perbaiki(k, DATA, rng, maks_sesi=3)
    assert (hasil != k).any(axis=1).sum() <= 3


def test_repair_pada_jadwal_sempurna_tidak_mengubah():
    from src.ga import KonfigurasiAG, jalankan_ag
    h = jalankan_ag(DATA, KonfigurasiAG(repair=True, pm=0.02, maks_generasi=80, seed=1, sabar=None))
    ev = evaluasi(h.terbaik, DATA)
    if ev.biaya[0] == 0:
        assert (op.perbaiki(h.terbaik, DATA, np.random.default_rng(0)) == h.terbaik).all()


def test_imigran_sah():
    sah(op.imigran_acak(10, DATA, np.random.default_rng(8)))
