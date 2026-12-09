"""Operator genetika yang ditulis sendiri (tanpa DEAP/PyGAD).

Semua fungsi menerima `rng` (np.random.Generator) agar hasil dapat direproduksi lewat seed.

Gen ke-i = (unit_awal_global, indeks_ruang). Operator hanya menghasilkan unit awal yang sah
(sesi tidak melewati akhir hari), sehingga kendala `lintas_hari` tidak pernah dilanggar.

Operator dasar (UTS)  : inisialisasi acak, seleksi roulette & turnamen, crossover satu titik & uniform,
                        mutasi acak, elitisme.
Perbaikan operator (UAS):
    * perbaiki()        - repair operator: sesi yang bentrok dipindahkan ke posisi (unit, ruang) terbaik
    * imigran_acak()    - random immigrants untuk menjaga diversitas
    * mutasi adaptif    - laju mutasi naik saat populasi stagnan (diatur di ga.py)
"""
import numpy as np


# ---------------------------------------------------------------- pembangkit gen acak
def _ruang_acak(data, i, rng, n=None, sesuai_kapasitas=True):
    pilihan = data.ruang_layak[i] if sesuai_kapasitas else np.arange(data.n_ruang)
    return rng.choice(pilihan, size=n)


def awal_acak(data, rng, ukuran):
    """Unit awal sah acak untuk semua sesi: array (ukuran, n_sesi)."""
    hari = rng.integers(0, data.n_hari, size=(ukuran, data.n_sesi))
    off = rng.integers(0, (data.maks_off + 1)[None, :], size=(ukuran, data.n_sesi))
    return hari * data.slot_per_hari + off


# ---------------------------------------------------------------- inisialisasi
def inisialisasi_populasi(ukuran, data, rng, sesuai_kapasitas=True):
    """Populasi acak: tiap sesi diberi unit awal sah dan ruang acak.

    sesuai_kapasitas=True : ruang dipilih hanya dari ruang yang kapasitasnya cukup (jika ada).
    """
    pop = np.empty((ukuran, data.n_sesi, 2), dtype=int)
    pop[:, :, 0] = awal_acak(data, rng, ukuran)
    for i in range(data.n_sesi):
        pop[:, i, 1] = _ruang_acak(data, i, rng, ukuran, sesuai_kapasitas)
    return pop


def imigran_acak(n, data, rng, sesuai_kapasitas=True):
    """Individu baru acak (random immigrants) untuk menjaga keragaman populasi."""
    return inisialisasi_populasi(n, data, rng, sesuai_kapasitas)


# ---------------------------------------------------------------- seleksi
def seleksi_roulette(fit, n_pilih, rng):
    """Roulette wheel: peluang terpilih sebanding dengan fitness.

    Dibuat manual: hitung kumulatif peluang, lalu cari posisi bilangan acak di 'roda'.
    """
    peluang = fit / fit.sum()
    kumulatif = np.cumsum(peluang)
    r = rng.random(n_pilih)
    idx = np.searchsorted(kumulatif, r)
    return np.minimum(idx, len(fit) - 1)


def seleksi_turnamen(fit, n_pilih, rng, k=3):
    """Turnamen: ambil k individu acak, pemenangnya yang fitness-nya tertinggi."""
    peserta = rng.integers(0, len(fit), size=(n_pilih, k))
    pemenang = np.argmax(fit[peserta], axis=1)
    return peserta[np.arange(n_pilih), pemenang]


# ---------------------------------------------------------------- crossover
def crossover_satu_titik(p1, p2, rng):
    """Potong di satu titik acak, tukar bagian ekor. Pasangan (unit awal, ruang) tidak dipisah."""
    titik = rng.integers(1, len(p1))
    a1 = np.concatenate([p1[:titik], p2[titik:]])
    a2 = np.concatenate([p2[:titik], p1[titik:]])
    return a1, a2


def crossover_uniform(p1, p2, rng):
    """Tiap gen dipilih dari induk 1 atau induk 2 dengan peluang 0.5."""
    mask = rng.random(len(p1)) < 0.5
    a1 = np.where(mask[:, None], p1, p2)
    a2 = np.where(mask[:, None], p2, p1)
    return a1, a2


# ---------------------------------------------------------------- mutasi
def mutasi_acak(krom, pm, data, rng, sesuai_kapasitas=True):
    """Setiap gen bermutasi dengan peluang pm: unit awal dan/atau ruangnya diganti nilai sah acak."""
    krom = krom.copy()
    for i in np.flatnonzero(rng.random(len(krom)) < pm):
        jenis = rng.integers(0, 3)          # 0 = ganti waktu, 1 = ganti ruang, 2 = ganti keduanya
        if jenis in (0, 2):
            krom[i, 0] = rng.choice(data.awal_sah[i])
        if jenis in (1, 2):
            krom[i, 1] = _ruang_acak(data, i, rng, None, sesuai_kapasitas)
    return krom


# ---------------------------------------------------------------- elitisme
def ambil_elit(pop, fit, n_elit):
    """Kembalikan salinan n_elit individu terbaik."""
    if n_elit <= 0:
        return pop[:0].copy()
    idx = np.argsort(-fit, kind="stable")[:n_elit]
    return pop[idx].copy()


# ---------------------------------------------------------------- repair operator
def _hunian(krom, data):
    """Matriks hunian (jumlah sesi per entitas per unit) untuk satu kromosom."""
    T = data.n_slot
    c_dosen = np.zeros((len(data.dosen), T), dtype=int)
    c_ruang = np.zeros((data.n_ruang, T), dtype=int)
    c_kelas = np.zeros((len(data.kelas), T), dtype=int)
    for i in range(data.n_sesi):
        a, r = krom[i]
        w = slice(a, a + data.durasi[i])
        c_dosen[data.dosen_idx[i], w] += 1
        c_ruang[r, w] += 1
        c_kelas[data.kelas_sesi[i], w] += 1
    return c_dosen, c_ruang, c_kelas


def _sesi_bermasalah(krom, data, c_dosen, c_ruang, c_kelas):
    """Dua boolean (n_sesi,): (terlibat pelanggaran keras, melanggar preferensi dosen)."""
    T = data.n_slot
    unit = np.minimum(krom[data.u_sesi, 0] + data.u_off, T - 1)
    ruang_u = krom[data.u_sesi, 1]
    dos_u = data.dosen_idx[data.u_sesi]
    keras_u = (c_dosen[dos_u, unit] > 1) | (c_ruang[ruang_u, unit] > 1) | data.terblokir[unit]
    keras = np.bincount(data.u_sesi, weights=keras_u, minlength=data.n_sesi) > 0
    unit_k = np.minimum(krom[data.uk_sesi, 0] + data.uk_off, T - 1)
    keras |= np.bincount(data.uk_sesi, weights=c_kelas[data.uk_kelas, unit_k] > 1, minlength=data.n_sesi) > 0
    keras |= data.jumlah_mhs > data.kapasitas[krom[:, 1]]
    pref = np.bincount(data.u_sesi, weights=data.tidak_disukai[dos_u, unit] > 0, minlength=data.n_sesi) > 0
    return keras, pref


def perbaiki(krom, data, rng, maks_sesi=10, termasuk_preferensi=True):
    """Repair operator: pindahkan sesi yang bermasalah ke posisi (unit awal, ruang) terbaik.

    Sesi yang terlibat pelanggaran keras diproses lebih dulu (urutan acak), lalu sesi yang hanya
    melanggar preferensi dosen; paling banyak `maks_sesi` sesi per pemanggilan. Untuk tiap sesi: sesi
    dilepas dari jadwal, semua posisi sah dinilai, lalu sesi ditaruh di posisi dengan skor terendah.
    Skor = 1000 x (jumlah unit bentrok dengan jadwal lain, blokir, atau ruang terpakai)
           + 10 x (unit tidak disukai dosen) + noise kecil untuk memecah seri.
    Posisi sekarang diberi sedikit keunggulan agar sesi yang sudah baik tidak berpindah tanpa alasan,
    sehingga hasilnya tidak pernah lebih buruk daripada posisi awal menurut skor itu.
    """
    krom = krom.copy()
    c_dosen, c_ruang, c_kelas = _hunian(krom, data)
    keras, pref = _sesi_bermasalah(krom, data, c_dosen, c_ruang, c_kelas)
    a = np.flatnonzero(keras)
    b = np.flatnonzero(pref & ~keras) if termasuk_preferensi else np.array([], dtype=int)
    rng.shuffle(a)
    rng.shuffle(b)
    for i in np.concatenate([a, b])[:maks_sesi]:
        d, dos = int(data.durasi[i]), int(data.dosen_idx[i])
        a0, r0 = int(krom[i, 0]), int(krom[i, 1])
        w0 = slice(a0, a0 + d)
        # lepas sesi i dari hunian
        c_dosen[dos, w0] -= 1
        c_ruang[r0, w0] -= 1
        c_kelas[data.kelas_sesi[i], w0] -= 1

        awal = data.awal_sah[i]
        W = awal[:, None] + np.arange(d)[None, :]                       # (nS, d)
        dasar = (c_dosen[dos][W] > 0).sum(1) + data.terblokir[W].sum(1)
        for k in data.kelas_sesi[i]:
            dasar = dasar + (c_kelas[k][W] > 0).sum(1)
        ruang = data.ruang_layak[i]
        konflik = dasar[None, :] + (c_ruang[ruang][:, W] > 0).sum(2)    # (nR, nS)
        pref_s = data.tidak_disukai[dos][W].sum(1)                      # (nS,)
        skor = konflik * 1000.0 + pref_s[None, :] * 10.0 + rng.random(konflik.shape) * 0.5
        skor[(ruang == r0)[:, None] & (awal == a0)[None, :]] -= 0.6     # keunggulan posisi sekarang
        jr, js = np.unravel_index(int(np.argmin(skor)), skor.shape)
        a1, r1 = int(awal[js]), int(ruang[jr])

        krom[i] = (a1, r1)
        w1 = slice(a1, a1 + d)
        c_dosen[dos, w1] += 1
        c_ruang[r1, w1] += 1
        c_kelas[data.kelas_sesi[i], w1] += 1
    return krom


SELEKSI = {"roulette": seleksi_roulette, "turnamen": seleksi_turnamen}
CROSSOVER = {"satu_titik": crossover_satu_titik, "uniform": crossover_uniform}
