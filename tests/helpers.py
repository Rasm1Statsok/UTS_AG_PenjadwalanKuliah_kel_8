"""Data mini untuk uji terkontrol."""
import pandas as pd

from src.data_loader import DataJadwal

JAM = [f"{7 + (i * 50) // 60:02d}.{(i * 50) % 60:02d}-{7 + ((i + 1) * 50) // 60:02d}.{((i + 1) * 50) % 60:02d}"
       for i in range(12)]   # 07.00-07.50 ... 16.10-17.00


def buat_data(sesi, tidak_disukai=None, blokir=None):
    """3 dosen (D1-D3), 3 kelas (K1 35, K2 35, K3 25 mhs), 3 ruang (R1 40, R2 40, R3 30), 12 unit/hari.

    sesi: list of (kode_dosen, kelas, sks); kelas boleh gabungan 'K1;K2'.
    tidak_disukai: {kode_dosen: 'Senin-1;Senin-2'}; blokir: list of (hari, nomor_unit).
    """
    tidak_disukai = tidak_disukai or {}
    return DataJadwal(
        mata_kuliah=pd.DataFrame([{"kode": f"MK{i}", "nama": f"Matkul {i}", "sks": s, "dosen": d, "kelas": k}
                                  for i, (d, k, s) in enumerate(sesi)]),
        dosen=pd.DataFrame({"kode": ["D1", "D2", "D3"], "nama": ["A", "B", "C"],
                            "slot_tidak_disukai": [tidak_disukai.get(d, "") for d in ("D1", "D2", "D3")]}),
        ruang=pd.DataFrame({"kode": ["R1", "R2", "R3"], "kapasitas": [40, 40, 30]}),
        kelas=pd.DataFrame({"kode": ["K1", "K2", "K3"], "jumlah_mhs": [35, 35, 25]}),
        jam_slot=JAM,
        blokir=pd.DataFrame(blokir, columns=["hari", "slot"]) if blokir else None,
    )
