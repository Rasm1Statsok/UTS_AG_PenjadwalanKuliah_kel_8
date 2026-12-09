"""Aplikasi Web Optimasi Penjadwalan Kuliah (Algoritma Genetika, UAS).

Arah desain (gabungan ui-ux-pro-max, taste-skill, dan anti-slop):
- Palet akademik kontras tinggi (WCAG AA >= 4.5:1): Navy #1E3A5F, Cobalt #2563EB, Ochre #A16207, Slate #F8FAFC/#0F172A.
- Tipografi IBM Plex Sans + IBM Plex Mono (tabular-nums) untuk keterbacaan tabel jadwal dan metrik numerik.
- Bebas AI slop: tanpa em dash di teks UI, tanpa ikon dekoratif di setiap kartu, tanpa capsule badge/dot,
  tanpa garis vertikal dekoratif (left-stripe), dan wordmark tipografi institusi (bukan logo asumsi).

Cara menjalankan:
    streamlit run app.py
"""
import html
import io
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.data_loader import DataJadwal, HARI, muat_data
from src.fitness import BOBOT, jelaskan_pelanggaran
from src.ga import KonfigurasiAG, jalankan_ag
from src.output import ringkasan_pelanggaran, tabel_daftar, tabel_grid

# ------------------------------------------------------------------ Konfigurasi Halaman
st.set_page_config(
    page_title="Penjadwalan Kuliah AG (TI UPR)",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Ikon fungsional hanya untuk status validasi (bukan dekorasi kartu)
ICON_CHECK = (
    '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>'
)
ICON_ALERT = (
    '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/>'
    '<line x1="12" y1="16" x2="12.01" y2="16"/></svg>'
)

# ------------------------------------------------------------------ CSS Design System
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');

:root {
  --color-primary: #1E3A5F;
  --color-primary-hover: #152B47;
  --color-secondary: #2563EB;
  --color-accent: #92400E;
  --color-accent-bg: #FEF3C7;
  --color-accent-border: #F59E0B;
  --color-success: #166534;
  --color-success-bg: #F0FDF4;
  --color-success-border: #86EFAC;
  --color-danger: #991B1B;
  --color-danger-bg: #FEF2F2;
  --color-danger-border: #FCA5A5;
  --color-bg: #F8FAFC;
  --color-surface: #FFFFFF;
  --color-surface-alt: #F1F5F9;
  --color-ink: #0F172A;
  --color-muted-ink: #475569;
  --color-border: #CBD5E1;
  --radius-sm: 4px;
  --radius-md: 6px;
  --font-sans: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, sans-serif;
  --font-mono: 'IBM Plex Mono', ui-monospace, SFMono-Regular, monospace;
}

html, body, [class*="css"], .stApp {
  font-family: var(--font-sans) !important;
  color: var(--color-ink);
  background-color: var(--color-bg);
}

/* Sembunyikan dekorasi bawaan Streamlit, pertahankan tombol sidebar */
#MainMenu, footer { visibility: hidden; }
[data-testid="stDecoration"] { display: none; }
header[data-testid="stHeader"] {
  background: var(--color-bg);
  border-bottom: 1px solid #E2E8F0;
}

.block-container {
  padding-top: 2rem !important;
  padding-bottom: 2.5rem !important;
  max-width: 1380px !important;
}

/* Sidebar */
section[data-testid="stSidebar"] {
  background-color: var(--color-surface);
  border-right: 1px solid var(--color-border);
}
section[data-testid="stSidebar"] .block-container {
  padding-top: 1.25rem !important;
}
.sidebar-heading {
  font-size: 0.85rem;
  font-weight: 700;
  color: var(--color-primary);
  margin: 0.9rem 0 0.45rem 0;
  padding-bottom: 0.3rem;
  border-bottom: 1px solid #E2E8F0;
}

/* Header Utama */
.app-header {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 16px;
  padding: 18px 22px;
  background: var(--color-surface);
  border: 1px solid var(--color-border);
  border-top: 3px solid var(--color-primary);
  border-radius: var(--radius-md);
  margin-bottom: 18px;
}
.brand-row {
  display: flex;
  align-items: center;
  gap: 14px;
}
.brand-mark {
  font-family: var(--font-mono);
  font-size: 0.82rem;
  font-weight: 600;
  color: #FFFFFF;
  background: var(--color-primary);
  padding: 7px 10px;
  border-radius: var(--radius-sm);
  line-height: 1.1;
  text-align: center;
  flex-shrink: 0;
}
.app-title {
  font-size: 1.3rem;
  font-weight: 700;
  color: var(--color-ink);
  margin: 0;
  line-height: 1.25;
}
.app-subtitle {
  font-size: 0.88rem;
  color: var(--color-muted-ink);
  margin: 3px 0 0 0;
}
.status-tag {
  font-family: var(--font-mono);
  font-size: 0.8rem;
  font-weight: 600;
  padding: 6px 12px;
  border-radius: var(--radius-sm);
  white-space: nowrap;
}
.status-tag.ready {
  background: var(--color-surface-alt);
  color: var(--color-primary);
  border: 1px solid var(--color-border);
}
.status-tag.valid {
  background: var(--color-success-bg);
  color: var(--color-success);
  border: 1px solid var(--color-success-border);
}
.status-tag.invalid {
  background: var(--color-danger-bg);
  color: var(--color-danger);
  border: 1px solid var(--color-danger-border);
}

/* Strip Metrik KPI (tipografi murni, tanpa garis samping dekoratif atau ikon repetitif) */
.kpi-strip {
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 12px;
  margin-bottom: 16px;
}
@media (max-width: 1024px) {
  .kpi-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 560px) {
  .kpi-strip { grid-template-columns: 1fr; }
}
.kpi-card {
  background: var(--color-surface);
  border: 1px solid var(--color-border);
  border-radius: var(--radius-md);
  padding: 13px 15px;
  transition: transform 140ms ease, border-color 140ms ease;
}
.kpi-card:hover {
  transform: translateY(-2px);
  border-color: #94A3B8;
}
.kpi-card.state-valid {
  background: var(--color-success-bg);
  border-color: var(--color-success-border);
}
.kpi-card.state-invalid {
  background: var(--color-danger-bg);
  border-color: var(--color-danger-border);
}
.kpi-label {
  font-size: 0.8rem;
  font-weight: 600;
  color: var(--color-muted-ink);
  margin-bottom: 4px;
}
.kpi-value {
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  font-size: 1.38rem;
  font-weight: 600;
  color: var(--color-ink);
  line-height: 1.2;
}
.kpi-meta {
  font-size: 0.78rem;
  color: var(--color-muted-ink);
  margin-top: 3px;
}

/* Banner Status */
.result-banner {
  display: flex;
  align-items: flex-start;
  gap: 10px;
  padding: 13px 16px;
  border-radius: var(--radius-md);
  margin-bottom: 16px;
  font-size: 0.92rem;
  line-height: 1.45;
}
.result-banner.valid {
  background: var(--color-success-bg);
  border: 1px solid var(--color-success-border);
  color: var(--color-success);
}
.result-banner.invalid {
  background: var(--color-danger-bg);
  border: 1px solid var(--color-danger-border);
  color: var(--color-danger);
}
.result-banner.info {
  background: var(--color-surface-alt);
  border: 1px solid var(--color-border);
  color: var(--color-ink);
}

/* Kontrol Interaktif: cursor pointer, tap target >= 44px, focus-visible */
button, select, input[type="checkbox"], input[type="radio"], label {
  cursor: pointer;
}
button:disabled, select:disabled, input:disabled {
  cursor: not-allowed;
}
div.stButton > button, div.stDownloadButton > button {
  min-height: 44px !important;
  border-radius: var(--radius-sm) !important;
  font-weight: 600 !important;
  font-size: 0.9rem !important;
  transition: transform 120ms ease, background-color 140ms ease !important;
}
div.stButton > button[kind="primary"] {
  background-color: var(--color-primary) !important;
  border-color: var(--color-primary) !important;
  color: #FFFFFF !important;
}
div.stButton > button[kind="primary"]:hover {
  background-color: var(--color-primary-hover) !important;
  transform: translateY(-1px);
}
div.stButton > button:active, div.stDownloadButton > button:active {
  transform: translateY(0px) scale(0.99);
}
div.stButton > button:focus-visible, div.stDownloadButton > button:focus-visible,
button[data-baseweb="tab"]:focus-visible {
  outline: 2px solid var(--color-primary) !important;
  outline-offset: 2px !important;
}

button[data-baseweb="tab"] {
  font-weight: 600 !important;
  font-size: 0.9rem !important;
  color: var(--color-muted-ink) !important;
  padding: 10px 14px !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
  color: var(--color-primary) !important;
}

/* Tabel Jadwal Visual */
.tt-wrap {
  width: 100%;
  overflow-x: auto;
  background: var(--color-surface);
  border: 1px solid var(--color-border);
  border-radius: var(--radius-md);
}
.tt-table {
  width: 100%;
  border-collapse: collapse;
  table-layout: fixed;
  min-width: 900px;
  font-size: 0.8rem;
}
.tt-table th {
  background: var(--color-primary);
  color: #FFFFFF;
  font-weight: 600;
  text-align: left;
  padding: 10px 10px;
  border-bottom: 1px solid #152B47;
  font-size: 0.82rem;
}
.tt-table th.col-time { width: 124px; }
.tt-table td {
  vertical-align: top;
  padding: 6px 8px;
  border-bottom: 1px solid #E2E8F0;
  border-right: 1px solid #E2E8F0;
}
.tt-table td:last-child { border-right: none; }
.tt-time {
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  font-size: 0.74rem;
  color: var(--color-muted-ink);
  background: var(--color-bg);
  font-weight: 500;
}
.tt-unit-num {
  font-weight: 600;
  color: var(--color-ink);
  margin-right: 4px;
}
.tt-blocked {
  background: repeating-linear-gradient(
    -45deg,
    #FEF3C7,
    #FEF3C7 6px,
    #FDE68A 6px,
    #FDE68A 12px
  );
  color: #78350F;
  font-weight: 600;
  font-size: 0.75rem;
  text-align: center;
  vertical-align: middle !important;
}
.tt-item {
  display: block;
  padding: 6px 8px;
  margin-bottom: 5px;
  border-radius: var(--radius-sm);
  background: #EFF6FF;
  border: 1px solid #BFDBFE;
  color: var(--color-ink);
  line-height: 1.32;
}
.tt-item:last-child { margin-bottom: 0; }
.tt-item.gabungan {
  background: var(--color-accent-bg);
  border-color: #FCD34D;
}
.tt-item-name {
  font-weight: 600;
  font-size: 0.79rem;
  color: var(--color-ink);
  display: block;
}
.tt-item-meta {
  font-family: var(--font-mono);
  font-size: 0.7rem;
  color: #334155;
  display: block;
  margin-top: 2px;
}
.tt-legend {
  display: flex;
  flex-wrap: wrap;
  gap: 16px;
  font-size: 0.8rem;
  color: var(--color-muted-ink);
  margin-top: 10px;
}
.tt-swatch {
  display: inline-block;
  width: 12px;
  height: 12px;
  border-radius: 3px;
  vertical-align: -2px;
  margin-right: 6px;
}

@media (prefers-reduced-motion: reduce) {
  .kpi-card, div.stButton > button, div.stDownloadButton > button {
    transition: none !important;
    transform: none !important;
  }
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ------------------------------------------------------------------ Fungsi Bantu
def buat_excel_bytes(krom, data: DataJadwal, bobot: dict) -> bytes:
    daftar = tabel_daftar(krom, data)
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        daftar.to_excel(xw, sheet_name="Daftar", index=False)
        tabel_grid(daftar, data).to_excel(xw, sheet_name="Grid Semua")
        for k in data.kelas["kode"]:
            tabel_grid(daftar, data, kelas=k).to_excel(xw, sheet_name=f"Kelas {k}")
        pd.DataFrame([ringkasan_pelanggaran(krom, data, bobot)]).T.rename(
            columns={0: "nilai"}
        ).to_excel(xw, sheet_name="Ringkasan")
        pd.DataFrame(
            {"pelanggaran keras": jelaskan_pelanggaran(krom, data) or ["(tidak ada)"]}
        ).to_excel(xw, sheet_name="Detail Pelanggaran", index=False)
    return buf.getvalue()


def muat_dari_upload(f_mk, f_dos, f_rng, f_kls, f_slt, f_blk) -> DataJadwal:
    slot = pd.read_csv(f_slt)
    return DataJadwal(
        mata_kuliah=pd.read_csv(f_mk),
        dosen=pd.read_csv(f_dos),
        ruang=pd.read_csv(f_rng),
        kelas=pd.read_csv(f_kls),
        jam_slot=slot["jam"].tolist(),
        blokir=pd.read_csv(f_blk) if f_blk is not None else None,
    )


def render_kpi_strip(items: list[tuple[str, str, str, str]]):
    """items: list of (label, value, meta, state_class)."""
    cards = []
    for label, val, meta, state_cls in items:
        cls = f"kpi-card {state_cls}".strip()
        cards.append(
            f'<div class="{cls}">'
            f'<div class="kpi-label">{html.escape(label)}</div>'
            f'<div class="kpi-value">{html.escape(val)}</div>'
            f'<div class="kpi-meta">{html.escape(meta)}</div>'
            f"</div>"
        )
    st.markdown(f'<div class="kpi-strip">{"".join(cards)}</div>', unsafe_allow_html=True)


def render_timetable_html(daftar: pd.DataFrame, data: DataJadwal, kelas=None, dosen=None, ruang=None) -> str:
    df = daftar.copy()
    if kelas is not None:
        df = df[df["kelas"].apply(lambda s: kelas in s.split(";"))]
    if dosen is not None:
        df = df[df["dosen"] == dosen]
    if ruang is not None:
        df = df[df["ruang"] == ruang]

    cells: dict[tuple[int, int], list] = {}
    for row in df.itertuples():
        h_idx = HARI.index(row.hari)
        for u in range(int(row.unit_mulai), int(row.unit_selesai) + 1):
            cells.setdefault((h_idx, u), []).append(row)

    head_cols = "".join(f"<th>{h}</th>" for h in HARI)
    rows_html = []
    for u_idx, jam in enumerate(data.jam_slot):
        u_num = u_idx + 1
        tds = [f'<td class="tt-time"><span class="tt-unit-num">U{u_num:02d}</span>{html.escape(jam)}</td>']
        for h_idx in range(data.n_hari):
            slot_global = data.slot_ke_indeks(h_idx, u_idx)
            if data.terblokir[slot_global]:
                tds.append('<td class="tt-blocked">Terblokir</td>')
                continue
            sesi_list = cells.get((h_idx, u_num), [])
            if not sesi_list:
                tds.append("<td></td>")
            else:
                chips = []
                for s in sesi_list:
                    is_gab = ";" in str(s.kelas)
                    chip_cls = "tt-item gabungan" if is_gab else "tt-item"
                    nama_mk = html.escape(str(s.mata_kuliah))
                    meta_parts = []
                    if not kelas:
                        meta_parts.append(str(s.kelas))
                    meta_parts.extend([str(s.ruang), str(s.dosen), f"{s.sks} SKS"])
                    meta = html.escape(" · ".join(meta_parts))
                    tooltip = html.escape(f"{s.kode_mk} | {s.mata_kuliah} | Kelas {s.kelas} | Ruang {s.ruang} | Dosen {s.dosen} ({s.jam})")
                    chips.append(
                        f'<span class="{chip_cls}" title="{tooltip}">'
                        f'<span class="tt-item-name">{nama_mk}</span>'
                        f'<span class="tt-item-meta">{meta}</span>'
                        f"</span>"
                    )
                tds.append(f'<td>{"".join(chips)}</td>')
        rows_html.append(f'<tr>{"".join(tds)}</tr>')

    return (
        '<div class="tt-wrap"><table class="tt-table">'
        f'<thead><tr><th class="col-time">Unit &amp; Jam</th>{head_cols}</tr></thead>'
        f'<tbody>{"".join(rows_html)}</tbody>'
        "</table></div>"
        '<div class="tt-legend">'
        '<span><span class="tt-swatch" style="background:#EFF6FF;border:1px solid #BFDBFE"></span>Kelas tunggal</span>'
        '<span><span class="tt-swatch" style="background:#FEF3C7;border:1px solid #FCD34D"></span>Kelas gabungan (A;B)</span>'
        '<span><span class="tt-swatch" style="background:#FDE68A;border:1px solid #F59E0B"></span>Slot terblokir (blokir.csv)</span>'
        "</div>"
    )


def render_convergence_fig(hasil):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "xtick.color": "#475569",
        "ytick.color": "#475569",
        "text.color": "#0F172A",
    })
    gen = list(range(len(hasil.riwayat_biaya)))
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(13.5, 3.8), facecolor="#FFFFFF")

    a1.set_facecolor("#FFFFFF")
    a1.semilogy(gen, [max(x, 1e-3) for x in hasil.riwayat_biaya], lw=2.2, color="#1E3A5F")
    a1.set_title("Konvergensi Biaya Total", fontsize=10.5, fontweight="bold", pad=10)
    a1.set_xlabel("Generasi", fontsize=9, color="#475569")
    a1.set_ylabel("Biaya (skala log)", fontsize=9, color="#475569")
    a1.grid(True, which="both", color="#E2E8F0", lw=0.7)

    a2.set_facecolor("#FFFFFF")
    a2.plot(gen, hasil.riwayat_keras, lw=2.2, color="#DC2626")
    a2.fill_between(gen, hasil.riwayat_keras, color="#FEE2E2", alpha=0.5)
    a2.set_title("Pelanggaran Kendala Keras", fontsize=10.5, fontweight="bold", pad=10)
    a2.set_xlabel("Generasi", fontsize=9, color="#475569")
    a2.set_ylabel("Jumlah pelanggaran", fontsize=9, color="#475569")
    a2.grid(True, color="#E2E8F0", lw=0.7)

    a3.set_facecolor("#FFFFFF")
    a3.plot(gen, hasil.riwayat_pm, lw=2.0, color="#A16207")
    a3.set_title("Dinamika Probabilitas Mutasi", fontsize=10.5, fontweight="bold", pad=10)
    a3.set_xlabel("Generasi", fontsize=9, color="#475569")
    a3.set_ylabel("Nilai pm", fontsize=9, color="#475569")
    a3.grid(True, color="#E2E8F0", lw=0.7)

    for ax in (a1, a2, a3):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if hasil.generasi_valid_pertama is not None:
            ax.axvline(hasil.generasi_valid_pertama, ls="--", lw=1.2, color="#166534", alpha=0.85)

    if hasil.generasi_valid_pertama is not None:
        a2.annotate(
            f"Valid: gen {hasil.generasi_valid_pertama}",
            xy=(hasil.generasi_valid_pertama, 0),
            xytext=(hasil.generasi_valid_pertama + max(2, len(gen) * 0.04), max(hasil.riwayat_keras) * 0.65),
            fontsize=8.5,
            fontweight="bold",
            color="#166534",
            arrowprops=dict(arrowstyle="->", color="#166534", lw=1.0),
        )

    fig.tight_layout(pad=1.6)
    return fig


def render_eksperimen_section(base_dir: Path):
    out_dir = base_dir / "output_uas"
    e_banding = out_dir / "eksperimen_banding" / "ringkasan.csv"
    e_uji = out_dir / "eksperimen_banding" / "uji_statistik.csv"
    e_ablasi = out_dir / "eksperimen_ablasi" / "ringkasan.csv"
    e_tuning = out_dir / "eksperimen_tuning" / "ringkasan.csv"

    if e_banding.exists():
        st.markdown("#### Perbandingan 30 Run: AG Dasar vs AG Pengembangan")
        st.dataframe(pd.read_csv(e_banding), width="stretch", hide_index=True)
    if e_uji.exists():
        st.markdown("#### Uji Statistik Berpasangan (Wilcoxon dan Uji-t)")
        st.dataframe(pd.read_csv(e_uji), width="stretch", hide_index=True)
    if e_ablasi.exists():
        st.markdown("#### Eksperimen Ablasi Operator")
        st.dataframe(pd.read_csv(e_ablasi), width="stretch", hide_index=True)
    if e_tuning.exists():
        st.markdown("#### Penyetelan Parameter Terkontrol")
        st.dataframe(pd.read_csv(e_tuning), width="stretch", hide_index=True)
    if not any(p.exists() for p in (e_banding, e_ablasi, e_tuning)):
        st.info("Belum ada hasil eksperimen di folder output_uas/. Jalankan eksperimen.py terlebih dahulu.")


# ------------------------------------------------------------------ Sidebar: Kontrol
with st.sidebar:
    st.markdown('<div class="sidebar-heading">1. Sumber Data</div>', unsafe_allow_html=True)
    sumber = st.radio(
        "Sumber dataset CSV",
        ["Data bawaan (TI UPR)", "Unggah berkas CSV"],
        index=0,
        label_visibility="collapsed",
    )

    f_mk = f_dos = f_rng = f_kls = f_slt = f_blk = None
    if sumber == "Unggah berkas CSV":
        f_mk = st.file_uploader("mata_kuliah.csv", type="csv")
        f_dos = st.file_uploader("dosen.csv", type="csv")
        f_rng = st.file_uploader("ruang.csv", type="csv")
        f_kls = st.file_uploader("kelas.csv", type="csv")
        f_slt = st.file_uploader("slot.csv", type="csv")
        f_blk = st.file_uploader("blokir.csv (opsional)", type="csv")

    st.markdown('<div class="sidebar-heading">2. Parameter Evolusi</div>', unsafe_allow_html=True)
    ukuran_populasi = st.select_slider("Ukuran populasi", options=[50, 100, 150, 200], value=100)
    maks_generasi = st.slider("Maksimum generasi", min_value=20, max_value=300, value=120, step=10)
    col_p1, col_p2 = st.columns(2)
    with col_p1:
        pc = st.number_input("Crossover (pc)", min_value=0.1, max_value=1.0, value=0.8, step=0.05, format="%.2f")
        seleksi = st.selectbox("Seleksi", ["turnamen", "roulette"], index=0)
        n_elit = st.number_input("Elitisme", min_value=0, max_value=10, value=2, step=1)
    with col_p2:
        pm = st.number_input("Mutasi (pm)", min_value=0.01, max_value=0.20, value=0.02, step=0.01, format="%.2f")
        crossover = st.selectbox("Crossover", ["uniform", "satu_titik"], index=0)
        seed = st.number_input("Seed acak", min_value=0, max_value=999999, value=42, step=1)

    st.markdown('<div class="sidebar-heading">3. Perbaikan Operator</div>', unsafe_allow_html=True)
    pakai_repair = st.checkbox("Repair operator (gen bentrok)", value=True)
    p_repair = st.slider("Peluang repair", 0.05, 1.0, 0.30, 0.05, disabled=not pakai_repair)
    pakai_adaptif = st.checkbox("Mutasi adaptif saat stagnan", value=True)
    imigran = st.slider("Random immigrants (fraksi)", 0.0, 0.25, 0.05, 0.01)

    with st.expander("Bobot Fungsi Fitness"):
        b_keras = st.number_input("Kendala keras", value=float(BOBOT["keras"]), step=100.0)
        b_pref = st.number_input("Preferensi dosen", value=float(BOBOT["preferensi_dosen"]), step=0.5)
        b_jeda = st.number_input("Jeda kelas", value=float(BOBOT["jeda_kelas"]), step=0.5)
        b_pkls = st.number_input("Padat kelas", value=float(BOBOT["padat_kelas"]), step=0.5)
        b_pdos = st.number_input("Padat dosen", value=float(BOBOT["padat_dosen"]), step=0.5)
        bobot_kustom = {
            "keras": b_keras,
            "preferensi_dosen": b_pref,
            "jeda_kelas": b_jeda,
            "padat_kelas": b_pkls,
            "padat_dosen": b_pdos,
        }

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    jalankan = st.button("Jalankan Optimasi", type="primary", width="stretch")


# ------------------------------------------------------------------ Muat Data
BASE_DIR = Path(__file__).resolve().parent
data: DataJadwal | None = None
data_error: str | None = None

try:
    if sumber == "Data bawaan (TI UPR)":
        data = muat_data(BASE_DIR / "data")
    elif all(f is not None for f in (f_mk, f_dos, f_rng, f_kls, f_slt)):
        data = muat_dari_upload(f_mk, f_dos, f_rng, f_kls, f_slt, f_blk)
except Exception as exc:
    data_error = str(exc)

# ------------------------------------------------------------------ Eksekusi AG
if jalankan and data is not None:
    cfg = KonfigurasiAG(
        ukuran_populasi=int(ukuran_populasi),
        maks_generasi=int(maks_generasi),
        pc=float(pc),
        pm=float(pm),
        seleksi=seleksi,
        crossover=crossover,
        n_elit=int(n_elit),
        repair=pakai_repair,
        p_repair=float(p_repair),
        mutasi_adaptif=pakai_adaptif,
        imigran=float(imigran),
        seed=int(seed),
    )
    with st.spinner("Menjalankan evolusi Algoritma Genetika..."):
        hasil = jalankan_ag(data, cfg, bobot=bobot_kustom)
    st.session_state["hasil_ag"] = hasil
    st.session_state["data_ag"] = data
    st.session_state["bobot_ag"] = bobot_kustom


# ------------------------------------------------------------------ Header Utama
tag_cls, tag_text = "ready", "Status: Siap dijalankan"
if "hasil_ag" in st.session_state:
    h_now = st.session_state["hasil_ag"]
    if h_now.pelanggaran_keras == 0:
        tag_cls, tag_text = "valid", f"Valid (Fitness {h_now.fitness_terbaik:.4f})"
    else:
        tag_cls, tag_text = "invalid", f"Belum valid ({h_now.pelanggaran_keras} bentrok)"

subtitle_text = "Program Studi Teknik Informatika, Universitas Palangka Raya"

st.markdown(
    f"""
    <div class="app-header">
      <div class="brand-row">
        <div class="brand-mark">TI<br/>UPR</div>
        <div>
          <h1 class="app-title">Optimasi Penjadwalan Kuliah</h1>
          <p class="app-subtitle">{html.escape(subtitle_text)}</p>
        </div>
      </div>
      <div class="status-tag {tag_cls}">{html.escape(tag_text)}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

if data_error:
    st.markdown(
        f'<div class="result-banner invalid">{ICON_ALERT}<div><strong>Gagal memuat dataset CSV:</strong> {html.escape(data_error)}</div></div>',
        unsafe_allow_html=True,
    )
elif data is None:
    st.markdown(
        '<div class="result-banner info"><div>Unggah kelima berkas CSV wajib pada panel kontrol di sebelah kiri, '
        'atau pilih <strong>Data bawaan (TI UPR)</strong> untuk memulai optimasi.</div></div>',
        unsafe_allow_html=True,
    )
else:
    ket_blokir = "Sesuai blokir.csv" if int(data.terblokir.sum()) > 0 else "Tidak ada blokir"
    render_kpi_strip([
        ("Sesi Kuliah", f"{data.n_sesi}", f"{int(data.durasi.sum())} unit (@50 mnt)", ""),
        ("Dosen Pengampu", f"{len(data.dosen)}", "Dengan preferensi waktu", ""),
        ("Ruang Kuliah", f"{data.n_ruang}", f"Kapasitas {int(data.kapasitas.min())} sampai {int(data.kapasitas.max())} mhs", ""),
        ("Kelas Mahasiswa", f"{len(data.kelas)}", "Kelas tunggal & gabungan", ""),
        ("Unit Terblokir", f"{int(data.terblokir.sum())}", ket_blokir, ""),
    ])

# ------------------------------------------------------------------ Workspace Utama
if "hasil_ag" in st.session_state:
    hasil = st.session_state["hasil_ag"]
    d_res: DataJadwal = st.session_state["data_ag"]
    b_res: dict = st.session_state["bobot_ag"]
    daftar = tabel_daftar(hasil.terbaik, d_res)
    ringkas = ringkasan_pelanggaran(hasil.terbaik, d_res, b_res)

    if hasil.pelanggaran_keras == 0:
        st.markdown(
            f'<div class="result-banner valid">{ICON_CHECK}<div>'
            f'<strong>Jadwal valid ditemukan pada generasi ke-{hasil.generasi_valid_pertama}.</strong> '
            f'Seluruh {d_res.n_sesi} sesi bebas bentrok dosen, ruang, kelas, kapasitas, dan slot terblokir '
            f'(biaya lunak berbobot: <strong>{hasil.biaya_lunak:.1f}</strong>).</div></div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="result-banner invalid">{ICON_ALERT}<div>'
            f'<strong>Belum mencapai solusi valid ({hasil.pelanggaran_keras} pelanggaran keras tersisa).</strong> '
            f'Aktifkan Repair Operator atau tambah jumlah generasi pada panel kontrol.</div></div>',
            unsafe_allow_html=True,
        )

    state_k = "state-valid" if hasil.pelanggaran_keras == 0 else "state-invalid"
    render_kpi_strip([
        ("Fitness Terbaik", f"{hasil.fitness_terbaik:.6f}", "Rentang 0.0 sampai 1.0", state_k),
        ("Biaya Total", f"{hasil.biaya_terbaik:.1f}", "1000 x keras + lunak", ""),
        ("Pelanggaran Keras", f"{hasil.pelanggaran_keras}",
         f"Valid pertama: gen {hasil.generasi_valid_pertama}" if hasil.generasi_valid_pertama is not None else "Belum valid",
         state_k),
        ("Biaya Lunak", f"{hasil.biaya_lunak:.1f}",
         f"Pref {ringkas['preferensi_dosen']}, Jeda {ringkas['jeda_kelas']}", ""),
        ("Waktu Komputasi", f"{hasil.waktu_detik:.2f} dtk", f"{hasil.jumlah_evaluasi:,} evaluasi", ""),
    ])

    dl1, dl2, _ = st.columns([1.2, 1.2, 2.6])
    with dl1:
        st.download_button(
            "Unduh Jadwal CSV",
            data=daftar.to_csv(index=False).encode("utf-8"),
            file_name="jadwal_terbaik.csv",
            mime="text/csv",
            width="stretch",
        )
    with dl2:
        st.download_button(
            "Unduh Jadwal Excel",
            data=buat_excel_bytes(hasil.terbaik, d_res, b_res),
            file_name="jadwal_terbaik.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            width="stretch",
        )

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

    tab_grid, tab_grafik, tab_daftar, tab_validasi, tab_eksperimen = st.tabs([
        "Jadwal Visual",
        "Grafik Konvergensi",
        "Daftar Sesi",
        "Rincian Kendala",
        "Hasil Eksperimen",
    ])

    with tab_grid:
        f1, f2 = st.columns([1.4, 2.0])
        with f1:
            mode_view = st.radio(
                "Tampilan grid",
                ["Semua Sesi", "Per Kelas", "Per Dosen", "Per Ruang"],
                horizontal=True,
            )
        k_pil = dos_pil = rng_pil = None
        with f2:
            if mode_view == "Per Kelas":
                k_pil = st.selectbox("Pilih kelas", d_res.kelas["kode"].tolist())
            elif mode_view == "Per Dosen":
                dos_pil = st.selectbox("Pilih dosen", d_res.dosen["nama"].tolist())
            elif mode_view == "Per Ruang":
                rng_pil = st.selectbox("Pilih ruang", d_res.ruang["kode"].tolist())

        st.markdown(
            render_timetable_html(daftar, d_res, kelas=k_pil, dosen=dos_pil, ruang=rng_pil),
            unsafe_allow_html=True,
        )

    with tab_grafik:
        fig = render_convergence_fig(hasil)
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    with tab_daftar:
        c_f1, c_f2 = st.columns([2, 1.5])
        with c_f1:
            hari_pil = st.multiselect("Filter hari", HARI, default=HARI)
        with c_f2:
            cari = st.text_input("Cari mata kuliah, kelas, dosen, atau ruang", "")
        df_tampil = daftar[daftar["hari"].isin(hari_pil)]
        if cari.strip():
            q = cari.strip().lower()
            mask = df_tampil.astype(str).apply(lambda col: col.str.lower().str.contains(q, regex=False)).any(axis=1)
            df_tampil = df_tampil[mask]
        st.dataframe(df_tampil, width="stretch", height=440, hide_index=True)

    with tab_validasi:
        v1, v2 = st.columns(2)
        with v1:
            st.markdown(f"#### Kendala Keras (Bobot {b_res['keras']:g})")
            df_keras = pd.DataFrame([
                {"Kendala": k, "Jumlah Pelanggaran": ringkas[k]}
                for k in ("dosen_bentrok", "ruang_bentrok", "kelas_bentrok", "kapasitas", "unit_terblokir", "lintas_hari")
            ])
            st.dataframe(df_keras, width="stretch", hide_index=True)
        with v2:
            st.markdown("#### Kendala Lunak (Berbobot)")
            df_lunak = pd.DataFrame([
                {"Kendala": k, "Pelanggaran": ringkas[k], "Bobot": b_res[k], "Biaya": ringkas[k] * b_res[k]}
                for k in ("preferensi_dosen", "jeda_kelas", "padat_kelas", "padat_dosen")
            ])
            st.dataframe(df_lunak, width="stretch", hide_index=True)

        detail_keras = jelaskan_pelanggaran(hasil.terbaik, d_res)
        if detail_keras:
            st.error("Daftar pelanggaran keras terdeteksi:")
            for msg in detail_keras:
                st.write(f"- {msg}")
        else:
            st.success("Pemeriksaan selesai: 0 pelanggaran keras ditemukan.")

    with tab_eksperimen:
        render_eksperimen_section(BASE_DIR)

elif data is not None:
    tab_data, tab_eks = st.tabs(["Pratinjau Data Masukan", "Hasil Eksperimen (30 Run)"])
    with tab_data:
        st.markdown(
            '<div class="result-banner info"><div>Dataset siap dioptimasi. Sesuaikan parameter di panel kiri '
            'lalu tekan <strong>Jalankan Optimasi</strong> untuk menyusun jadwal bebas bentrok.</div></div>',
            unsafe_allow_html=True,
        )
        t_mk, t_dos, t_rng, t_kls, t_blk = st.tabs([
            f"Mata Kuliah ({data.n_sesi})",
            f"Dosen ({len(data.dosen)})",
            f"Ruang ({data.n_ruang})",
            f"Kelas ({len(data.kelas)})",
            f"Slot Terblokir ({int(data.terblokir.sum())})",
        ])
        t_mk.dataframe(data.mata_kuliah, width="stretch", height=340, hide_index=True)
        t_dos.dataframe(data.dosen, width="stretch", height=340, hide_index=True)
        t_rng.dataframe(data.ruang, width="stretch", height=340, hide_index=True)
        t_kls.dataframe(data.kelas, width="stretch", height=340, hide_index=True)
        if data.blokir is not None and len(data.blokir):
            t_blk.dataframe(data.blokir, width="stretch", height=200, hide_index=True)
        else:
            t_blk.write("Tidak ada slot terblokir.")

    with tab_eks:
        render_eksperimen_section(BASE_DIR)
