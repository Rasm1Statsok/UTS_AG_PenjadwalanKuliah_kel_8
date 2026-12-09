"""Unit test src/fitness.py: kendala keras, kendala lunak, bobot, dan kecocokan dengan pemeriksa naif.

Jalankan dari root repositori:  python -m pytest tests/ -v
"""
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

from src import operators as op
from src.data_loader import muat_data
from src.fitness import (BOBOT, JEDA_WAJAR, MAKS_BERUNTUN, biaya, evaluasi, fitness, jelaskan_pelanggaran,
                         pelanggaran_keras, pelanggaran_lunak, total_pelanggaran, validasi_kromosom)
from tests.helpers import buat_data

D = 12  # unit per hari


def kr(*gen):
    """kromosom dari (unit_awal, ruang)"""
    return np.array(gen, dtype=int)


# ----------------------------------------------------------------- kendala keras
def test_jadwal_valid_tanpa_pelanggaran():
    data = buat_data([("D1", "K1", 3), ("D2", "K2", 3), ("D3", "K3", 2)])
    total, rinci = total_pelanggaran(kr((0, 0), (0, 1), (0, 2)), data)
    assert total == 0 and all(v == 0 for v in rinci.values())


def test_sesi_berurutan_tidak_bentrok():
    """Sesi 1 selesai di unit 2, sesi 2 mulai di unit 3 (dosen & kelas & ruang sama): tidak bentrok."""
    data = buat_data([("D1", "K1", 3), ("D1", "K1", 3)])
    assert total_pelanggaran(kr((0, 0), (3, 0)), data)[0] == 0


def test_dosen_bentrok_tumpang_tindih_sebagian():
    """3 SKS di unit 0-2 dan 3 SKS di unit 2-4: tumpang tindih 1 unit."""
    data = buat_data([("D1", "K1", 3), ("D1", "K2", 3)])
    _, r = total_pelanggaran(kr((0, 0), (2, 1)), data)
    assert r["dosen_bentrok"] == 1 and r["ruang_bentrok"] == 0 and r["kelas_bentrok"] == 0


def test_ruang_bentrok_dihitung_per_unit():
    data = buat_data([("D1", "K1", 3), ("D2", "K2", 3)])
    _, r = total_pelanggaran(kr((0, 0), (1, 0)), data)      # tumpang tindih unit 1-2 = 2 unit
    assert r["ruang_bentrok"] == 2 and r["dosen_bentrok"] == 0


def test_kelas_bentrok():
    data = buat_data([("D1", "K1", 2), ("D2", "K1", 2)])
    _, r = total_pelanggaran(kr((4, 0), (5, 1)), data)       # unit 5 dipakai bersama
    assert r["kelas_bentrok"] == 1


def test_sesi_gabungan_memeriksa_semua_kelas():
    """Sesi K1;K2 bentrok dengan sesi K2 walau K1 bebas."""
    data = buat_data([("D1", "K1;K2", 2), ("D2", "K2", 2)])
    _, r = total_pelanggaran(kr((0, 0), (1, 1)), data)
    assert r["kelas_bentrok"] == 1


def test_sesi_gabungan_tidak_menghitung_ganda_diri_sendiri():
    data = buat_data([("D1", "K1;K2", 3)])
    _, r = total_pelanggaran(kr((0, 0)), data)
    assert r["kelas_bentrok"] == 0 and r["dosen_bentrok"] == 0 and r["ruang_bentrok"] == 0


def test_hari_berbeda_tidak_bentrok():
    data = buat_data([("D1", "K1", 3), ("D1", "K1", 3)])
    assert total_pelanggaran(kr((0, 0), (D, 0)), data)[0] == 0


def test_kapasitas_per_sesi():
    data = buat_data([("D1", "K1", 3), ("D2", "K3", 3)])      # K1=35, K3=25; R3 kapasitas 30
    _, r = total_pelanggaran(kr((0, 2), (4, 2)), data)
    assert r["kapasitas"] == 1


def test_kapasitas_sesi_gabungan_dijumlahkan():
    data = buat_data([("D1", "K1;K2", 3)])                    # 35+35 = 70 > 40
    assert total_pelanggaran(kr((0, 0)), data)[1]["kapasitas"] == 1


def test_unit_terblokir():
    data = buat_data([("D1", "K1", 3)], blokir=[("Jumat", 7)])     # Jumat unit 7 = indeks 4*12+6 = 54
    assert total_pelanggaran(kr((4 * D + 4, 0)), data)[1]["unit_terblokir"] == 1   # unit 5,6,7 -> kena 1
    assert total_pelanggaran(kr((4 * D + 7, 0)), data)[1]["unit_terblokir"] == 0   # mulai 8, lewat blokir
    assert total_pelanggaran(kr((D + 4, 0)), data)[1]["unit_terblokir"] == 0       # hari lain


def test_lintas_hari():
    data = buat_data([("D1", "K1", 3), ("D2", "K2", 2)])
    _, r = total_pelanggaran(kr((D - 2, 0), (D - 1, 1)), data)    # 3 sks mulai unit 10 -> selesai unit 12 + 1
    assert r["lintas_hari"] == 2
    _, r2 = total_pelanggaran(kr((D - 3, 0), (D - 2, 1)), data)   # tepat muat
    assert r2["lintas_hari"] == 0


def test_awal_di_hari_terakhir_tidak_error():
    data = buat_data([("D1", "K1", 3)])
    assert total_pelanggaran(kr((data.n_slot - 1, 0)), data)[1]["lintas_hari"] == 1


# ----------------------------------------------------------------- kendala lunak
def test_preferensi_dosen_dihitung_per_unit():
    data = buat_data([("D1", "K1", 3)], tidak_disukai={"D1": "Senin-2;Senin-3"})
    assert pelanggaran_lunak(kr((0, 0)), data)["preferensi_dosen"] == 2        # unit 2 & 3 kena
    assert pelanggaran_lunak(kr((3, 0)), data)["preferensi_dosen"] == 0
    assert pelanggaran_lunak(kr((D, 0)), data)["preferensi_dosen"] == 0        # Selasa


def test_jeda_kelas_di_atas_batas_wajar():
    data = buat_data([("D1", "K1", 2), ("D2", "K1", 2)])
    kosong = 4
    ev = pelanggaran_lunak(kr((0, 0), (2 + kosong, 1)), data)
    assert ev["jeda_kelas"] == kosong - JEDA_WAJAR
    assert pelanggaran_lunak(kr((0, 0), (2 + JEDA_WAJAR, 1)), data)["jeda_kelas"] == 0


def test_jeda_tidak_dihitung_antar_hari():
    data = buat_data([("D1", "K1", 2), ("D2", "K1", 2)])
    assert pelanggaran_lunak(kr((0, 0), (D + 8, 1)), data)["jeda_kelas"] == 0


def test_padat_kelas_melebihi_batas_berturut():
    data = buat_data([("D1", "K1", 3), ("D2", "K1", 3), ("D3", "K1", 2)])     # 8 unit berturut-turut
    ev = pelanggaran_lunak(kr((0, 0), (3, 1), (6, 2)), data)
    assert ev["padat_kelas"] == 8 - MAKS_BERUNTUN
    assert ev["padat_dosen"] == 0


def test_padat_dosen():
    data = buat_data([("D1", "K1", 3), ("D1", "K2", 3), ("D1", "K3", 2)])
    ev = pelanggaran_lunak(kr((0, 0), (3, 1), (6, 2)), data)
    assert ev["padat_dosen"] == 8 - MAKS_BERUNTUN and ev["padat_kelas"] == 0


def test_enam_unit_berturut_masih_wajar():
    data = buat_data([("D1", "K1", 3), ("D2", "K1", 3)])
    assert pelanggaran_lunak(kr((0, 0), (3, 1)), data)["padat_kelas"] == 0


# ----------------------------------------------------------------- fungsi tujuan
def test_rumus_fitness_dan_biaya():
    data = buat_data([("D1", "K1", 3), ("D2", "K2", 3)], tidak_disukai={"D1": "Senin-1"})
    k = kr((0, 0), (1, 0))                              # ruang bentrok 2 unit + preferensi 1 unit
    ev = evaluasi(k, data)
    assert int(ev.keras[0]) == 2 and ev.rinci_lunak["preferensi_dosen"][0] == 1
    harapan = BOBOT["keras"] * 2 + BOBOT["preferensi_dosen"] * 1
    assert biaya(k, data) == pytest.approx(harapan)
    assert fitness(k, data) == pytest.approx(1 / (1 + harapan))


def test_fitness_satu_hanya_jika_sempurna():
    data = buat_data([("D1", "K1", 3)])
    assert fitness(kr((0, 0)), data) == 1.0


def test_satu_pelanggaran_keras_lebih_mahal_daripada_lunak_yang_wajar():
    """Jadwal valid tapi banyak pelanggaran lunak harus lebih baik daripada jadwal dengan 1 bentrok."""
    data = buat_data([("D1", "K1", 3), ("D1", "K2", 3), ("D1", "K3", 3)],
                     tidak_disukai={"D1": ";".join(f"Senin-{i}" for i in range(1, 10))})
    valid_buruk = kr((0, 0), (3, 0), (6, 0))             # valid, tapi 9 unit tidak disukai + padat dosen
    bentrok = kr((D, 0), (D + 3, 0), (D + 5, 1))         # 1 unit dosen bentrok, tanpa pelanggaran lunak
    assert total_pelanggaran(valid_buruk, data)[0] == 0
    assert total_pelanggaran(bentrok, data)[0] >= 1
    assert fitness(valid_buruk, data) > fitness(bentrok, data)


def test_bobot_kustom():
    data = buat_data([("D1", "K1", 3)], tidak_disukai={"D1": "Senin-1"})
    b = dict(BOBOT, preferensi_dosen=10.0)
    assert biaya(kr((0, 0)), data, b) == pytest.approx(10.0)


def test_populasi_sama_dengan_satu_per_satu():
    data = muat_data(Path(__file__).resolve().parent.parent / "data")
    pop = op.inisialisasi_populasi(6, data, np.random.default_rng(3))
    ev = evaluasi(pop, data)
    for i in range(6):
        assert evaluasi(pop[i], data).biaya[0] == pytest.approx(ev.biaya[i])


def test_validasi_kromosom():
    data = buat_data([("D1", "K1", 3)])
    with pytest.raises(ValueError):
        validasi_kromosom(np.zeros((2, 2), dtype=int), data)          # jumlah sesi salah
    with pytest.raises(ValueError):
        validasi_kromosom(np.zeros((1, 2), dtype=float), data)        # bukan integer
    with pytest.raises(ValueError):
        validasi_kromosom(kr((data.n_slot, 0)), data)                 # unit di luar rentang
    with pytest.raises(ValueError):
        validasi_kromosom(kr((0, 3)), data)                           # ruang di luar rentang


def test_jelaskan_pelanggaran():
    data = buat_data([("D1", "K1", 3), ("D1", "K2", 3)])
    assert jelaskan_pelanggaran(kr((0, 0), (5, 1)), data) == []
    teks = " ".join(jelaskan_pelanggaran(kr((0, 0), (2, 0)), data))
    assert "Dosen A" in teks and "Ruang R1" in teks


# ----------------------------------------------------------------- pemeriksa naif (independen) vs vektor
def lunak_naif(krom, data):
    """Hitung kendala lunak dengan perulangan sederhana dari definisi."""
    D_ = data.slot_per_hari
    pref = 0
    kelas_unit, dosen_unit = defaultdict(set), defaultdict(set)
    for i, (a, _) in enumerate(krom):
        for u in range(a, a + data.durasi[i]):
            u = min(u, data.n_slot - 1)
            pref += data.tidak_disukai[data.dosen_idx[i], u]
            dosen_unit[(data.dosen_idx[i], u // D_)].add(u % D_)
            for k in data.kelas_sesi[i]:
                kelas_unit[(k, u // D_)].add(u % D_)

    def jeda(g):
        t = 0
        for unit in g.values():
            kosong = (max(unit) - min(unit) + 1) - len(unit)
            t += max(kosong - JEDA_WAJAR, 0)
        return t

    def padat(g):
        t = 0
        for unit in g.values():
            run = 0
            for u in range(D_):
                run = run + 1 if u in unit else 0
                if run > MAKS_BERUNTUN:
                    t += 1
        return t

    return {"preferensi_dosen": int(pref), "jeda_kelas": jeda(kelas_unit),
            "padat_kelas": padat(kelas_unit), "padat_dosen": padat(dosen_unit)}


def test_cocok_dengan_pemeriksa_naif_pada_data_asli():
    data = muat_data(Path(__file__).resolve().parent.parent / "data")
    rng = np.random.default_rng(11)
    pop = op.inisialisasi_populasi(15, data, rng)
    # sisipkan kromosom dengan awal sembarang (termasuk yang melintasi batas hari) dan ruang sembarang
    liar = np.stack([rng.integers(0, data.n_slot, data.n_sesi), rng.integers(0, data.n_ruang, data.n_sesi)], axis=1)
    pop = np.concatenate([pop, liar[None], op.perbaiki(pop[0], data, rng)[None]])
    ev = evaluasi(pop, data)
    for i, k in enumerate(pop):
        naif = pelanggaran_keras(k, data)
        for nama, (jumlah, _) in naif.items():
            assert jumlah == ev.rinci_keras[nama][i], (i, nama)
        assert lunak_naif(k, data) == {n: int(v[i]) for n, v in ev.rinci_lunak.items()}, i
