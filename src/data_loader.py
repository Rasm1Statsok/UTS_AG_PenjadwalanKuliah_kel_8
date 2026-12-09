"""Membaca data CSV dan mengubahnya menjadi indeks integer agar mudah diproses AG.

Model waktu (UAS)
-----------------
Satu hari dibagi menjadi `slot_per_hari` UNIT berdurasi 50 menit (lihat slot.csv). Satu mata kuliah
menempati `sks` unit berurutan: 3 SKS = 3 unit (150 menit), 2 SKS = 2 unit (100 menit).
Unit global = hari * slot_per_hari + unit_dalam_hari (0 .. n_slot - 1).
Sesi tidak boleh melewati akhir hari, sehingga untuk tiap sesi hanya ada posisi awal yang sah
(`awal_sah`).

Satu sesi boleh diikuti beberapa kelas sekaligus (kolom `kelas` ditulis `TI-1A;TI-1B`), misalnya
mata kuliah yang digabung untuk kelas A dan B. Jumlah mahasiswa sesi = jumlah mahasiswa kelas-kelasnya.
"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

HARI = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat"]


def _pisah(teks):
    return [x.strip() for x in str(teks).split(";") if x.strip()]


@dataclass
class DataJadwal:
    mata_kuliah: pd.DataFrame
    dosen: pd.DataFrame
    ruang: pd.DataFrame
    kelas: pd.DataFrame
    jam_slot: list                       # label jam tiap unit dalam sehari ("07.00-07.50", ...)
    blokir: pd.DataFrame | None = None   # kolom: hari, slot (unit yang tidak boleh dipakai kuliah)
    n_hari: int = len(HARI)
    # --- hasil pra-proses (diisi di __post_init__) ---
    n_sesi: int = field(init=False)
    n_slot: int = field(init=False)      # total unit per minggu = hari x unit per hari
    n_ruang: int = field(init=False)
    durasi: np.ndarray = field(init=False)           # jumlah unit tiap sesi (= sks)
    dosen_idx: np.ndarray = field(init=False)        # indeks dosen tiap sesi
    kelas_sesi: list = field(init=False)             # list indeks kelas tiap sesi
    jumlah_mhs: np.ndarray = field(init=False)       # jumlah mahasiswa tiap sesi
    kapasitas: np.ndarray = field(init=False)        # kapasitas tiap ruang
    tidak_disukai: np.ndarray = field(init=False)    # [dosen x unit] 1 jika unit tidak disukai
    terblokir: np.ndarray = field(init=False)        # [unit] True jika unit dilarang untuk kuliah
    awal_sah: list = field(init=False)               # per sesi: array posisi awal yang sah
    ruang_layak: list = field(init=False)            # per sesi: array ruang dengan kapasitas cukup

    def __post_init__(self):
        self.slot_per_hari = len(self.jam_slot)
        self.n_sesi = len(self.mata_kuliah)
        self.n_slot = self.n_hari * self.slot_per_hari
        self.n_ruang = len(self.ruang)
        self.kelas = self.kelas.reset_index(drop=True)

        for kol in ("kode", "nama", "sks", "dosen", "kelas"):
            if kol not in self.mata_kuliah.columns:
                raise ValueError(f"mata_kuliah.csv harus punya kolom '{kol}'.")

        kode_dosen = {k: i for i, k in enumerate(self.dosen["kode"])}
        kode_kelas = {k: i for i, k in enumerate(self.kelas["kode"])}
        mhs_kelas = self.kelas["jumlah_mhs"].to_numpy()

        # --- dosen, kelas, jumlah mahasiswa per sesi
        dosen_hilang = sorted(set(self.mata_kuliah["dosen"]) - set(kode_dosen))
        if dosen_hilang:
            raise ValueError(f"Kode dosen di mata_kuliah.csv tidak ada di dosen.csv: {dosen_hilang}")
        self.dosen_idx = self.mata_kuliah["dosen"].map(kode_dosen).to_numpy(dtype=int)

        self.kelas_sesi, mhs = [], []
        kelas_hilang = set()
        for teks in self.mata_kuliah["kelas"]:
            daftar = _pisah(teks)
            if not daftar:
                raise ValueError("Ada sesi tanpa kelas di mata_kuliah.csv.")
            kelas_hilang |= {k for k in daftar if k not in kode_kelas}
            idx = [kode_kelas[k] for k in daftar if k in kode_kelas]
            self.kelas_sesi.append(np.array(sorted(set(idx)), dtype=int))
            mhs.append(int(mhs_kelas[idx].sum()) if idx else 0)
        if kelas_hilang:
            raise ValueError(f"Kode kelas di mata_kuliah.csv tidak ada di kelas.csv: {sorted(kelas_hilang)}")
        self.jumlah_mhs = np.array(mhs, dtype=int)

        # --- durasi (SKS -> unit)
        sks = pd.to_numeric(self.mata_kuliah["sks"], errors="coerce")
        if sks.isna().any() or (sks <= 0).any() or (sks % 1 != 0).any():
            raise ValueError("Kolom sks harus bilangan bulat positif.")
        self.durasi = sks.to_numpy(dtype=int)
        if (self.durasi > self.slot_per_hari).any():
            raise ValueError(f"Ada mata kuliah dengan sks > jumlah unit per hari ({self.slot_per_hari}).")

        self.kapasitas = self.ruang["kapasitas"].to_numpy(dtype=int)

        # --- preferensi dosen: [dosen x unit]
        self.tidak_disukai = np.zeros((len(self.dosen), self.n_slot), dtype=int)
        for i, teks in enumerate(self.dosen["slot_tidak_disukai"].fillna("")):
            for item in _pisah(teks):
                self.tidak_disukai[i, self._parse_hari_slot(item, f"dosen {self.dosen['kode'].iloc[i]}")] = 1

        # --- unit terblokir (kendala keras untuk semua sesi)
        self.terblokir = np.zeros(self.n_slot, dtype=bool)
        if self.blokir is not None and len(self.blokir):
            for _, b in self.blokir.iterrows():
                self.terblokir[self._parse_hari_slot(f"{b['hari']}-{int(b['slot'])}", "blokir.csv")] = True

        # --- posisi awal sah dan ruang layak per sesi
        self.awal_sah, self.ruang_layak = [], []
        for i in range(self.n_sesi):
            off = np.arange(self.slot_per_hari - self.durasi[i] + 1)
            awal = (np.arange(self.n_hari)[:, None] * self.slot_per_hari + off[None, :]).ravel()
            self.awal_sah.append(awal.astype(int))
            layak = np.flatnonzero(self.kapasitas >= self.jumlah_mhs[i])
            self.ruang_layak.append(layak if len(layak) else np.arange(self.n_ruang))
        self.maks_off = (self.slot_per_hari - self.durasi).astype(int)

        # --- indeks datar (sesi, offset) untuk menghitung hunian unit secara vektor
        self.u_sesi = np.repeat(np.arange(self.n_sesi), self.durasi)
        self.u_off = np.concatenate([np.arange(d) for d in self.durasi]).astype(int)
        pasangan = [(i, k, o) for i in range(self.n_sesi) for k in self.kelas_sesi[i] for o in range(self.durasi[i])]
        self.uk_sesi = np.array([p[0] for p in pasangan], dtype=int)
        self.uk_kelas = np.array([p[1] for p in pasangan], dtype=int)
        self.uk_off = np.array([p[2] for p in pasangan], dtype=int)

    # ------------------------------------------------------------- bantu
    def _parse_hari_slot(self, teks, asal):
        try:
            hari, s = str(teks).strip().split("-")
            h, s = HARI.index(hari.strip()), int(s)
        except (ValueError, IndexError):
            raise ValueError(f"Format 'Hari-nomor' tidak dikenali di {asal}: '{teks}' (contoh: Senin-1)")
        if not 1 <= s <= self.slot_per_hari:
            raise ValueError(f"Nomor unit di {asal} harus 1..{self.slot_per_hari}: '{teks}'")
        return self.slot_ke_indeks(h, s - 1)

    def slot_ke_indeks(self, hari: int, slot: int) -> int:
        return hari * self.slot_per_hari + slot

    def indeks_ke_slot(self, idx: int):
        return divmod(int(idx), self.slot_per_hari)

    def jam_sesi(self, awal: int, durasi: int) -> str:
        """Jam mulai-selesai sesi, mis. awal unit 1 & durasi 3 -> '07.00-09.30'."""
        _, s = self.indeks_ke_slot(awal)
        mulai = self.jam_slot[s].split("-")[0]
        selesai = self.jam_slot[s + durasi - 1].split("-")[1]
        return f"{mulai}-{selesai}"

    def nama_kelas_sesi(self, i: int) -> str:
        return ";".join(self.kelas["kode"].iloc[k] for k in self.kelas_sesi[i])


def muat_data(folder="data") -> DataJadwal:
    folder = Path(folder)
    slot = pd.read_csv(folder / "slot.csv")
    blokir_file = folder / "blokir.csv"
    return DataJadwal(
        mata_kuliah=pd.read_csv(folder / "mata_kuliah.csv"),
        dosen=pd.read_csv(folder / "dosen.csv"),
        ruang=pd.read_csv(folder / "ruang.csv"),
        kelas=pd.read_csv(folder / "kelas.csv"),
        jam_slot=slot["jam"].tolist(),
        blokir=pd.read_csv(blokir_file) if blokir_file.exists() else None,
    )

