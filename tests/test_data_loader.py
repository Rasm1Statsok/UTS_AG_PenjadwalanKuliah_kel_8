"""Unit test src/data_loader.py."""
from pathlib import Path

import numpy as np
import pytest

from src.data_loader import muat_data
from tests.helpers import buat_data


def test_data_asli_dimuat_dan_konsisten():
    d = muat_data(Path(__file__).resolve().parent.parent / "data")
    assert (d.n_sesi, len(d.dosen), d.n_ruang, len(d.kelas)) == (82, 21, 10, 14)
    assert d.slot_per_hari == 12 and d.n_slot == 60
    assert d.durasi.sum() == sum(int(x) for x in d.mata_kuliah["sks"])
    assert d.terblokir.sum() == 3                      # Jumat unit 5, 6, 7 (10.20-12.50, Sholat Jumat)
    assert all(len(a) > 0 for a in d.awal_sah)


def test_sesi_gabungan_jumlah_mahasiswa_dan_kelas():
    d = buat_data([("D1", "K1;K2", 3), ("D2", "K3", 2)])
    assert list(d.jumlah_mhs) == [70, 25]
    assert [list(k) for k in d.kelas_sesi] == [[0, 1], [2]]
    assert d.nama_kelas_sesi(0) == "K1;K2"


def test_awal_sah_tidak_melewati_akhir_hari():
    d = buat_data([("D1", "K1", 3), ("D2", "K2", 2)])
    assert len(d.awal_sah[0]) == 5 * 10 and len(d.awal_sah[1]) == 5 * 11
    assert max(d.awal_sah[0] % 12) == 9 and max(d.awal_sah[1] % 12) == 10


def test_jam_sesi():
    d = buat_data([("D1", "K1", 3)])
    assert d.jam_sesi(0, 3) == "07.00-09.30"
    assert d.jam_sesi(12 + 3, 2) == "09.30-11.10"
    assert d.jam_sesi(9, 3) == "14.30-17.00"


def test_preferensi_dan_blokir_diparse():
    d = buat_data([("D1", "K1", 3)], tidak_disukai={"D1": "Senin-1;Jumat-12"}, blokir=[("Rabu", 7)])
    assert d.tidak_disukai[0, 0] == 1 and d.tidak_disukai[0, 4 * 12 + 11] == 1
    assert d.tidak_disukai.sum() == 2
    assert d.terblokir[2 * 12 + 6] and d.terblokir.sum() == 1


@pytest.mark.parametrize("sesi,pesan", [
    ([("D9", "K1", 3)], "dosen"),
    ([("D1", "K9", 3)], "kelas"),
    ([("D1", "K1", 0)], "sks"),
    ([("D1", "K1", 13)], "sks"),
])
def test_data_salah_ditolak(sesi, pesan):
    with pytest.raises(ValueError, match=pesan):
        buat_data(sesi)


@pytest.mark.parametrize("teks", ["Minggu-1", "Senin-13", "Senin-0", "Senin1"])
def test_format_preferensi_salah_ditolak(teks):
    with pytest.raises(ValueError):
        buat_data([("D1", "K1", 3)], tidak_disukai={"D1": teks})


def test_ruang_layak_cadangan_jika_tak_ada_yang_muat():
    d = buat_data([("D1", "K1;K2;K3", 3)])        # 95 mhs, ruang terbesar 40
    assert len(d.ruang_layak[0]) == d.n_ruang
