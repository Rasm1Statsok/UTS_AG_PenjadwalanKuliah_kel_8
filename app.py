"""Aplikasi Web Optimasi Penjadwalan Kuliah (Algoritma Genetika).

Mengikuti desain Vibrant Toon Studio — Polished untuk Streamlit 1.68+:
- Layout full-width tanpa sidebar (top horizontal control bar + 4-kolom KPI + grid mingguan penuh + analitik & ekspor).
- Palet ceria kontras tinggi: Magenta Berry (#B7005E), Teal (#006A61), Electric Indigo (#4B41E1),
  Sunny Yellow (#FACC15), kertas hangat (#FFF8F8), dan garis tinta (#26171C).
- Tipografi: Boogaloo (judul), Outfit (label & kartu), JetBrains Mono (angka tabular).
- Bentuk & kedalaman: 100% sudut kotak 0px (tanpa rounded corner), border 2px solid #26171C,
  hard offset sticker shadow tanpa terpotong (clipping), dan responsif penuh.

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
    page_title="Optimasi Penjadwalan Kuliah | TI UPR",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ------------------------------------------------------------------ CSS Schedulino (Vibrant Toon Studio - Polished)
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Boogaloo&family=JetBrains+Mono:wght@500;600;700&family=Outfit:wght@400;500;600;700&display=swap');

:root {
  --primary: #B7005E;
  --primary-container: #DB2777;
  --secondary: #006A61;
  --secondary-hover: #00524B;
  --tertiary: #4B41E1;
  --sunny: #FACC15;
  --sunny-hover: #FDE047;
  --ink: #26171C;
  --ink-muted: #594047;
  --bg: #FFF8F8;
  --surface: #FFFFFF;
  --surface-low: #FFF0F2;
  --surface-mid: #FFE8ED;
  --outline-soft: #E1BEC6;
  --success: #15803D;
  --success-bg: #DCFCE7;
  --success-ink: #14532D;
  --danger: #BA1A1A;
  --danger-bg: #FFDAD6;
  --danger-ink: #93000A;
  --berry-bg: #FCE7F3;
  --berry-ink: #9D174D;
  --teal-bg: #CCFBF1;
  --teal-ink: #115E59;
  --indigo-bg: #E0E7FF;
  --indigo-ink: #3730A3;
  --orange-bg: #FFEDD5;
  --orange-ink: #9A3412;
  --amber-bg: #FEF3C7;
  --amber-ink: #92400E;
  --prayer-bg: #F3E8FF;
  --prayer-ink: #581C87;
  --font-display: 'Boogaloo', sans-serif;
  --font-body: 'Outfit', sans-serif;
  --font-mono: 'JetBrains Mono', monospace;
}

html, body, .stApp {
  font-family: var(--font-body) !important;
  color: var(--ink);
  background-color: var(--bg);
}

/* Hilangkan sidebar dan chrome bawaan Streamlit sepenuhnya */
section[data-testid="stSidebar"],
[data-testid="collapsedControl"],
[data-testid="stExpandSidebarButton"],
#MainMenu, footer,
[data-testid="stDecoration"],
header[data-testid="stHeader"] {
  display: none !important;
}

.block-container,
div[data-testid="stMainBlockContainer"] {
  padding-top: 1.5rem !important;
  padding-bottom: 3rem !important;
  padding-left: 1.5rem !important;
  padding-right: 1.5rem !important;
  max-width: 1440px !important;
}

/* Pastikan shadow pada tombol & kartu tidak pernah terpotong oleh wrapper Streamlit */
div[data-testid="stColumn"],
div[data-testid="stHorizontalBlock"],
div[data-testid="stElementContainer"],
div[data-testid="stLayoutWrapper"] {
  overflow: visible !important;
}

/* Sticker Card Panels via st.container(border=True, key="toon_card_...") */
div[data-testid="stVerticalBlock"][class*="st-key-toon_card_"],
div[data-testid="stVerticalBlockBorderWrapper"] {
  background: var(--surface) !important;
  border: 2px solid var(--ink) !important;
  border-radius: 0px !important;
  box-shadow: 3px 5px 0px var(--ink) !important;
  padding: 20px 22px !important;
  overflow: visible !important;
}

/* Top Header */
.toon-header {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  margin-bottom: 18px;
}
.toon-brand {
  display: flex;
  align-items: center;
  gap: 14px;
}
.toon-mascot {
  width: 52px;
  height: 52px;
  background: var(--sunny);
  border: 2px solid var(--ink);
  box-shadow: 2px 3px 0px var(--ink);
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}
.toon-title-row {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 10px;
}
.toon-title {
  font-family: var(--font-display);
  font-size: 40px;
  font-weight: 400;
  line-height: 1.05;
  letter-spacing: 0.2px;
  color: var(--ink);
  margin: 0;
}
.toon-tag {
  display: inline-flex;
  align-items: center;
  padding: 4px 12px;
  background: var(--indigo-bg);
  color: var(--indigo-ink);
  border: 2px solid var(--ink);
  box-shadow: 2px 2px 0px var(--ink);
  font-size: 12px;
  font-weight: 700;
  letter-spacing: 0.2px;
}
.toon-subtitle {
  font-size: 14px;
  font-weight: 500;
  color: var(--ink-muted);
  margin: 4px 0 0 0;
}
.toon-status {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  padding: 7px 14px;
  border: 2px solid var(--ink);
  box-shadow: 2px 3px 0px var(--ink);
  font-size: 13px;
  font-weight: 700;
  font-variant-numeric: tabular-nums;
}
.toon-status.ok {
  background: var(--success-bg);
  color: var(--success-ink);
}
.toon-status.warn {
  background: var(--danger-bg);
  color: var(--danger-ink);
}
.toon-status.ready {
  background: var(--amber-bg);
  color: var(--amber-ink);
}
.toon-dot {
  width: 10px;
  height: 10px;
  border: 1.5px solid var(--ink);
  display: inline-block;
  flex-shrink: 0;
}
.toon-status.ok .toon-dot { background: var(--success); }
.toon-status.warn .toon-dot { background: var(--danger); }
.toon-status.ready .toon-dot { background: var(--sunny); }

/* ---------------- FORM CONTROLS (0px radius, tanpa double-border, tanpa kepotong) ---------------- */
label[data-testid="stWidgetLabel"] {
  margin-bottom: 4px !important;
}
label[data-testid="stWidgetLabel"] p {
  font-family: var(--font-body) !important;
  font-size: 12.5px !important;
  font-weight: 700 !important;
  color: var(--ink) !important;
  white-space: nowrap !important;
}

/* 1. NumberInput: beri border pada container luar, hilangkan border pada input dalam */
div[data-testid="stNumberInputContainer"] {
  border: 2px solid var(--ink) !important;
  border-radius: 0px !important;
  background-color: var(--surface) !important;
  box-shadow: 2px 2px 0px var(--ink) !important;
  height: 42px !important;
  min-height: 42px !important;
  overflow: hidden !important;
}
div[data-testid="stNumberInputContainer"]:focus-within {
  border-color: var(--primary) !important;
  box-shadow: 2px 2px 0px var(--primary) !important;
}
div[data-testid="stNumberInput"] input {
  border: none !important;
  outline: none !important;
  box-shadow: none !important;
  border-radius: 0px !important;
  background: transparent !important;
  color: var(--ink) !important;
  font-family: var(--font-mono) !important;
  font-size: 14px !important;
  font-weight: 600 !important;
  font-variant-numeric: tabular-nums !important;
  padding: 0 8px !important;
  height: 100% !important;
  min-height: 0px !important;
}
button[data-testid="stNumberInputStepDown"],
button[data-testid="stNumberInputStepUp"] {
  width: 26px !important;
  min-width: 26px !important;
  height: 100% !important;
  border: none !important;
  border-left: 1.5px solid var(--ink) !important;
  border-radius: 0px !important;
  background-color: var(--surface-low) !important;
  color: var(--ink) !important;
  padding: 0 !important;
}
button[data-testid="stNumberInputStepDown"]:hover:enabled,
button[data-testid="stNumberInputStepUp"]:hover:enabled {
  background-color: var(--sunny) !important;
  color: var(--ink) !important;
}

/* 2. TextInput: beri border pada root element luar, bukan input dalam */
div[data-testid="stTextInputRootElement"] {
  border: 2px solid var(--ink) !important;
  border-radius: 0px !important;
  background-color: var(--surface) !important;
  box-shadow: 2px 2px 0px var(--ink) !important;
  height: 42px !important;
  min-height: 42px !important;
  overflow: hidden !important;
}
div[data-testid="stTextInputRootElement"]:focus-within {
  border-color: var(--primary) !important;
  box-shadow: 2px 2px 0px var(--primary) !important;
}
div[data-testid="stTextInput"] input {
  border: none !important;
  outline: none !important;
  box-shadow: none !important;
  border-radius: 0px !important;
  background: transparent !important;
  color: var(--ink) !important;
  font-family: var(--font-body) !important;
  font-size: 14px !important;
  font-weight: 500 !important;
  padding: 0 10px !important;
  height: 100% !important;
  min-height: 0px !important;
}

/* 3. Selectbox & MultiSelect (mendukung React-Aria Streamlit 1.68+ & BaseWeb lama) */
div[data-testid="stSelectbox"] .react-aria-Group,
div[data-testid="stMultiSelect"] .react-aria-Group,
div[data-testid="stMultiSelect"] > div > div:first-child,
div[data-baseweb="select"] > div {
  border: 2px solid var(--ink) !important;
  border-radius: 0px !important;
  background-color: var(--surface) !important;
  box-shadow: 2px 2px 0px var(--ink) !important;
  min-height: 42px !important;
}
div[data-testid="stSelectbox"] .react-aria-Group[data-focus-within],
div[data-testid="stMultiSelect"] .react-aria-Group[data-focus-within] {
  border-color: var(--primary) !important;
  box-shadow: 2px 2px 0px var(--primary) !important;
}
div[data-testid="stSelectbox"] input,
div[data-testid="stSelectbox"] span {
  font-family: var(--font-body) !important;
  font-size: 13.5px !important;
  font-weight: 600 !important;
  color: var(--ink) !important;
}

/* Tag pada MultiSelect: kotak stiker kuning 0px */
div[data-testid="stMultiSelect"] span[class*="eo2qvtu3"],
div[data-testid="stMultiSelect"] [data-baseweb="tag"] {
  border-radius: 0px !important;
  border: 1.5px solid var(--ink) !important;
  background-color: var(--sunny) !important;
  color: var(--ink) !important;
  font-family: var(--font-body) !important;
  font-size: 12.5px !important;
  font-weight: 700 !important;
}

/* Menu Popup Dropdown */
div[role="dialog"],
ul[role="listbox"],
div[data-baseweb="popover"],
div[data-baseweb="menu"] {
  border-radius: 0px !important;
  border: 2px solid var(--ink) !important;
  box-shadow: 3px 4px 0px var(--ink) !important;
  background-color: var(--surface) !important;
}
li[role="option"],
div[role="option"] {
  border-radius: 0px !important;
  font-family: var(--font-body) !important;
  font-weight: 600 !important;
}

/* 4. Expander: target <details> di dalam div[data-testid="stExpander"] */
div[data-testid="stExpander"] {
  margin-top: 6px !important;
}
div[data-testid="stExpander"] > details {
  border: 2px solid var(--ink) !important;
  border-radius: 0px !important;
  background: var(--surface-low) !important;
  box-shadow: 2px 3px 0px var(--ink) !important;
}
div[data-testid="stExpander"] summary {
  border-radius: 0px !important;
  padding: 10px 14px !important;
  background: var(--surface-mid) !important;
}
div[data-testid="stExpander"] details[open] > summary {
  border-bottom: 2px solid var(--ink) !important;
}
div[data-testid="stExpander"] summary p {
  font-family: var(--font-body) !important;
  font-size: 13.5px !important;
  font-weight: 700 !important;
  color: var(--ink) !important;
}
div[data-testid="stExpanderDetails"] {
  padding: 14px 16px 16px 16px !important;
}

/* 5. File Uploader: kotak putus-putus tinta 0px */
section[data-testid="stFileUploaderDropzone"] {
  border: 2px dashed var(--ink) !important;
  border-radius: 0px !important;
  background-color: var(--surface) !important;
  padding: 10px 12px !important;
}
section[data-testid="stFileUploaderDropzone"] button {
  border: 2px solid var(--ink) !important;
  border-radius: 0px !important;
  background-color: var(--amber-bg) !important;
  color: var(--amber-ink) !important;
  box-shadow: 0px 2px 0px var(--ink) !important;
  font-family: var(--font-body) !important;
  font-weight: 700 !important;
}

/* 6. Buttons (Primary & Download): beri ruang bawah agar hard shadow 4px tidak terpotong */
button, select, input[type="checkbox"], input[type="radio"], label {
  cursor: pointer;
}
div[data-testid="stButton"],
div[data-testid="stDownloadButton"] {
  padding-bottom: 2px !important;
  overflow: visible !important;
}
div[data-testid="stButton"] button[data-testid="stBaseButton-primary"],
div.stButton > button[kind="primary"] {
  background-color: var(--primary) !important;
  color: #FFFFFF !important;
  border: 2px solid var(--ink) !important;
  border-radius: 0px !important;
  box-shadow: 2px 3px 0px var(--ink) !important;
  font-family: var(--font-body) !important;
  font-size: 14px !important;
  font-weight: 700 !important;
  height: 42px !important;
  min-height: 42px !important;
  transition: transform 120ms ease-out, box-shadow 120ms ease-out !important;
}
div[data-testid="stButton"] button[data-testid="stBaseButton-primary"]:hover,
div.stButton > button[kind="primary"]:hover {
  background-color: var(--primary-container) !important;
  transform: translateY(-1.5px);
  box-shadow: 3px 4.5px 0px var(--ink) !important;
}
div[data-testid="stButton"] button[data-testid="stBaseButton-primary"]:active,
div.stButton > button[kind="primary"]:active {
  transform: translateY(1.5px);
  box-shadow: 1px 1.5px 0px var(--ink) !important;
}

/* Download Buttons: CSV (Sunny Yellow) & Excel (Teal Secondary, sesuai Stitch) */
div[data-testid="stDownloadButton"] button {
  background-color: var(--sunny) !important;
  color: var(--ink) !important;
  border: 2px solid var(--ink) !important;
  border-radius: 0px !important;
  box-shadow: 2px 3px 0px var(--ink) !important;
  font-family: var(--font-body) !important;
  font-size: 14px !important;
  font-weight: 700 !important;
  min-height: 44px !important;
  transition: transform 120ms ease-out, box-shadow 120ms ease-out !important;
}
div[data-testid="stDownloadButton"] button:hover {
  background-color: var(--sunny-hover) !important;
  transform: translateY(-1.5px);
  box-shadow: 3px 4.5px 0px var(--ink) !important;
}
div[data-testid="stDownloadButton"] button:active {
  transform: translateY(1.5px);
  box-shadow: 1px 1.5px 0px var(--ink) !important;
}
.st-key-dl_xlsx div[data-testid="stDownloadButton"] button,
div.st-key-dl_xlsx button {
  background-color: var(--secondary) !important;
  color: #FFFFFF !important;
}
.st-key-dl_xlsx div[data-testid="stDownloadButton"] button:hover,
div.st-key-dl_xlsx button:hover {
  background-color: var(--secondary-hover) !important;
  color: #FFFFFF !important;
}

/* 7. Tabs (Streamlit 1.68+ data-testid="stTab"): gaya stiker kotak komik */
div[data-testid="stTabs"] [role="tablist"] {
  gap: 8px !important;
  border-bottom: 2px solid var(--ink) !important;
  padding-bottom: 8px !important;
}
button[data-testid="stTab"],
button[data-baseweb="tab"] {
  font-family: var(--font-body) !important;
  font-size: 13.5px !important;
  font-weight: 700 !important;
  color: var(--ink) !important;
  background-color: var(--surface) !important;
  border: 2px solid var(--ink) !important;
  border-radius: 0px !important;
  padding: 7px 14px !important;
  height: auto !important;
}
button[data-testid="stTab"][aria-selected="true"],
button[data-baseweb="tab"][aria-selected="true"] {
  background-color: var(--sunny) !important;
  color: var(--ink) !important;
  box-shadow: 2px 3px 0px var(--ink) !important;
}
div[data-testid="stTabs"] [data-baseweb="tab-highlight"] {
  display: none !important;
}

/* 8. Dataframe & Alert: pastikan 0px radius & border tinta */
div[data-testid="stDataFrame"] > div,
div[data-testid="stDataFrameGlideDataEditor"],
div[data-testid="stAlertContainer"] {
  border-radius: 0px !important;
  border: 2px solid var(--ink) !important;
}

/* Expander sub-section divider */
.adv-subhead {
  font-family: var(--font-body);
  font-size: 12px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.5px;
  color: var(--primary);
  margin: 4px 0 8px 0;
  padding-bottom: 4px;
  border-bottom: 1.5px dashed var(--outline-soft);
}

/* KPI 4-Column Grid */
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 16px;
  margin: 20px 0;
}
@media (max-width: 1024px) {
  .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 560px) {
  .kpi-grid { grid-template-columns: 1fr; }
}
.kpi-card {
  background: var(--surface);
  border: 2px solid var(--ink);
  box-shadow: 3px 4px 0px var(--ink);
  padding: 16px 18px;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  gap: 10px;
}
.kpi-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}
.kpi-label {
  font-size: 14px;
  font-weight: 700;
  color: var(--ink-muted);
}
.kpi-badge {
  width: 36px;
  height: 36px;
  border: 2px solid var(--ink);
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}
.kpi-badge.berry  { background: var(--berry-bg); color: var(--berry-ink); }
.kpi-badge.ok     { background: var(--success-bg); color: var(--success-ink); }
.kpi-badge.warn   { background: var(--danger-bg); color: var(--danger-ink); }
.kpi-badge.indigo { background: var(--indigo-bg); color: var(--indigo-ink); }
.kpi-badge.teal   { background: var(--teal-bg); color: var(--teal-ink); }
.kpi-value {
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  font-size: 28px;
  font-weight: 700;
  line-height: 1.15;
  margin: 0;
}
.kpi-value.berry  { color: var(--primary); }
.kpi-value.ok     { color: var(--success); }
.kpi-value.warn   { color: var(--danger); }
.kpi-value.indigo { color: var(--tertiary); }
.kpi-value.teal   { color: var(--secondary); }
.kpi-sub {
  font-size: 12px;
  font-weight: 600;
  color: var(--ink-muted);
  margin: 4px 0 0 0;
  font-variant-numeric: tabular-nums;
}

/* Section Heading */
.toon-sec-head {
  font-family: var(--font-display);
  font-size: 30px;
  font-weight: 400;
  line-height: 1.12;
  color: var(--ink);
  margin: 0 0 4px 0;
}
.toon-sec-sub {
  font-size: 13.5px;
  font-weight: 500;
  color: var(--ink-muted);
  margin: 0 0 12px 0;
}

/* Weekly Timetable Matrix */
.tt-scroll {
  width: 100%;
  overflow-x: auto;
  padding: 2px 4px 8px 0;
}
.tt-grid {
  min-width: 980px;
  display: grid;
  grid-template-columns: 116px repeat(5, minmax(0, 1fr));
  gap: 8px;
}
.tt-head-time {
  padding: 10px 8px;
  background: var(--surface-mid);
  border: 2px solid var(--ink);
  font-size: 12px;
  font-weight: 700;
  text-align: center;
  display: flex;
  align-items: center;
  justify-content: center;
}
.tt-head-day {
  padding: 10px 8px;
  border: 2px solid var(--ink);
  box-shadow: 2px 2px 0px var(--ink);
  font-size: 15px;
  font-weight: 700;
  text-align: center;
}
.tt-head-day.d0 { background: var(--berry-bg); color: var(--berry-ink); }
.tt-head-day.d1 { background: var(--teal-bg); color: var(--teal-ink); }
.tt-head-day.d2 { background: var(--indigo-bg); color: var(--indigo-ink); }
.tt-head-day.d3 { background: var(--orange-bg); color: var(--orange-ink); }
.tt-head-day.d4 { background: var(--amber-bg); color: var(--amber-ink); }

.tt-time-cell {
  padding: 8px 6px;
  background: var(--surface-low);
  border: 2px solid var(--ink);
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  text-align: center;
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  font-size: 12px;
  font-weight: 700;
  color: var(--ink);
}
.tt-time-sub {
  font-size: 11px;
  font-weight: 600;
  color: var(--ink-muted);
  margin-top: 1px;
}
.tt-slot-cell {
  display: flex;
  flex-direction: column;
  gap: 7px;
  min-height: 56px;
  padding-right: 2px;
  padding-bottom: 2px;
}
.tt-empty {
  border: 1.5px dashed var(--outline-soft);
  background: #FFFDFD;
  min-height: 56px;
}
.tt-course {
  border: 2px solid var(--ink);
  box-shadow: 2px 3px 0px var(--ink);
  padding: 7px 9px;
  line-height: 1.32;
  word-break: break-word;
  overflow-wrap: anywhere;
}
.tt-course.c0 { background: var(--berry-bg); color: var(--berry-ink); }
.tt-course.c1 { background: var(--teal-bg); color: var(--teal-ink); }
.tt-course.c2 { background: var(--indigo-bg); color: var(--indigo-ink); }
.tt-course.c3 { background: var(--orange-bg); color: var(--orange-ink); }
.tt-course.c4 { background: var(--amber-bg); color: var(--amber-ink); }
.tt-course-name {
  font-size: 12.8px;
  font-weight: 700;
  display: block;
}
.tt-course-meta {
  font-family: var(--font-mono);
  font-size: 11px;
  font-weight: 700;
  display: block;
  margin-top: 3px;
}
.tt-course-lecturer {
  font-size: 11px;
  font-weight: 600;
  display: block;
  margin-top: 2px;
}
.tt-gabungan-tag {
  display: inline-block;
  margin-left: 4px;
  padding: 0 5px;
  background: var(--sunny);
  color: var(--ink);
  border: 1.5px solid var(--ink);
  font-family: var(--font-mono);
  font-size: 9.5px;
  font-weight: 700;
  vertical-align: middle;
}

.tt-prayer {
  background-color: var(--prayer-bg);
  background-image: repeating-linear-gradient(
    -45deg,
    rgba(88, 28, 135, 0.08),
    rgba(88, 28, 135, 0.08) 8px,
    transparent 8px,
    transparent 16px
  );
  color: var(--prayer-ink);
  border: 2px dashed var(--ink);
  padding: 8px;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  text-align: center;
  min-height: 56px;
}
.tt-prayer-title {
  font-size: 12px;
  font-weight: 700;
}
.tt-prayer-sub {
  font-size: 11px;
  font-weight: 600;
}

/* Comic Summary Box di kartu Ekspor & Validasi (menggantikan dataframe sempit yang terpotong) */
.export-summary-box {
  background: var(--surface-low);
  border: 2px solid var(--ink);
  padding: 12px 14px;
  margin-bottom: 14px;
  display: flex;
  flex-direction: column;
  gap: 7px;
}
.export-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  font-size: 12.5px;
  padding-bottom: 5px;
  border-bottom: 1px dashed var(--outline-soft);
}
.export-row:last-child {
  padding-bottom: 0;
  border-bottom: none;
}
.export-key {
  font-weight: 700;
  color: var(--ink-muted);
}
.export-val {
  font-family: var(--font-mono);
  font-size: 12.5px;
  font-weight: 700;
  color: var(--ink);
  font-variant-numeric: tabular-nums;
  text-align: right;
}
.export-val.ok { color: var(--success); }
.export-val.warn { color: var(--danger); }

/* Footer */
.toon-footer {
  margin-top: 28px;
  padding: 14px 18px;
  background: var(--surface);
  border: 2px solid var(--ink);
  box-shadow: 3px 4px 0px var(--ink);
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  gap: 10px;
  font-size: 12.5px;
  font-weight: 600;
  color: var(--ink-muted);
}

@media (prefers-reduced-motion: reduce) {
  div[data-testid="stButton"] button,
  div[data-testid="stDownloadButton"] button {
    transition: none !important;
    transform: none !important;
  }
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# Ikon SVG ringan untuk mascot & KPI badge
SVG_MASCOT = (
    '<svg width="28" height="28" viewBox="0 0 28 28" fill="none" aria-hidden="true">'
    '<rect x="3" y="5" width="22" height="20" fill="#FFFFFF" stroke="#26171C" stroke-width="2.2"/>'
    '<path d="M3 11H25" stroke="#26171C" stroke-width="2.2"/>'
    '<path d="M9 3V7M19 3V7" stroke="#26171C" stroke-width="2.2" stroke-linecap="round"/>'
    '<circle cx="10.5" cy="16" r="1.5" fill="#B7005E"/>'
    '<circle cx="17.5" cy="16" r="1.5" fill="#B7005E"/>'
    '<path d="M10.5 20C11.7 21.3 16.3 21.3 17.5 20" stroke="#006A61" stroke-width="2" stroke-linecap="round"/>'
    "</svg>"
)
SVG_TROPHY = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" aria-hidden="true"><path d="M6 9H4.5a2.5 2.5 0 0 1 0-5H6"/><path d="M18 9h1.5a2.5 2.5 0 0 0 0-5H18"/><path d="M4 22h16"/><path d="M10 14.66V17c0 .55-.47.98-.97 1.21C7.85 18.75 7 20.24 7 22"/><path d="M14 14.66V17c0 .55.47.98.97 1.21C16.15 18.75 17 20.24 17 22"/><path d="M18 2H6v7a6 6 0 0 0 12 0V2Z"/></svg>'
SVG_CHECK = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" aria-hidden="true"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>'
SVG_BOOK = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" aria-hidden="true"><path d="M22 10v6M2 10l10-5 10 5-10 5z"/><path d="M6 12v5c3 3 9 3 12 0v-5"/></svg>'
SVG_CLOCK = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" aria-hidden="true"><circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/></svg>'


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


def info_blokir_dinamis(data: DataJadwal) -> tuple[str, str]:
    """Kembalikan (judul_kpi, sub_kpi) yang dinamis sesuai isi blokir.csv."""
    n_blk = int(data.terblokir.sum())
    if n_blk == 0:
        return "Slot Terblokir", "Tidak ada slot diblokir"
    idx_jumat = [u for u in range(4 * data.slot_per_hari, 5 * data.slot_per_hari) if data.terblokir[u]]
    if len(idx_jumat) == n_blk and len(idx_jumat) > 0:
        u_awal = idx_jumat[0] % data.slot_per_hari
        u_akhir = idx_jumat[-1] % data.slot_per_hari
        jam_mulai = data.jam_slot[u_awal].split("-")[0]
        jam_selesai = data.jam_slot[u_akhir].split("-")[1]
        return "Blokir Sholat Jumat", f"Jumat {jam_mulai}-{jam_selesai} dilindungi"
    return "Slot Terblokir", f"{n_blk} unit wajib kosong"


def render_kpi_grid(cards: list[tuple[str, str, str, str, str]]):
    """cards: (label, value, sub, color_cls, svg_icon)."""
    items = []
    for label, val, sub, cls, icon in cards:
        items.append(
            '<article class="kpi-card">'
            f'<div class="kpi-top"><span class="kpi-label">{html.escape(label)}</span>'
            f'<span class="kpi-badge {cls}">{icon}</span></div>'
            f'<div><p class="kpi-value {cls}">{html.escape(val)}</p>'
            f'<p class="kpi-sub">{html.escape(sub)}</p></div>'
            "</article>"
        )
    st.markdown(f'<section class="kpi-grid">{"".join(items)}</section>', unsafe_allow_html=True)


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

    parts = ['<div class="tt-scroll"><div class="tt-grid">']
    parts.append('<div class="tt-head-time">Unit &amp; Jam</div>')
    for h_idx, h_nama in enumerate(HARI):
        parts.append(f'<div class="tt-head-day d{h_idx}">{h_nama}</div>')

    for u_idx, jam in enumerate(data.jam_slot):
        u_num = u_idx + 1
        mulai, selesai = jam.split("-")
        parts.append(
            f'<div class="tt-time-cell"><span>U{u_num:02d} · {html.escape(mulai)}</span>'
            f'<span class="tt-time-sub">{html.escape(selesai)}</span></div>'
        )
        for h_idx in range(data.n_hari):
            slot_global = data.slot_ke_indeks(h_idx, u_idx)
            if data.terblokir[slot_global]:
                judul_blk = "Sholat Jumat" if HARI[h_idx] == "Jumat" else "Slot Terblokir"
                parts.append(
                    '<div class="tt-prayer">'
                    f'<span class="tt-prayer-title">{judul_blk}</span>'
                    '<span class="tt-prayer-sub">Terblokir · Tanpa Kuliah</span>'
                    "</div>"
                )
                continue
            sesi_list = cells.get((h_idx, u_num), [])
            if not sesi_list:
                parts.append('<div class="tt-empty"></div>')
            else:
                chips = []
                for s in sesi_list:
                    color_idx = sum(ord(ch) for ch in str(s.kode_mk)) % 5
                    is_gabungan = ";" in str(s.kelas)
                    gab_badge = '<span class="tt-gabungan-tag">GAB</span>' if is_gabungan else ""
                    nama_mk = html.escape(str(s.mata_kuliah))
                    meta_parts = []
                    if not kelas:
                        meta_parts.append(str(s.kelas))
                    meta_parts.extend([str(s.ruang), f"{s.sks} SKS"])
                    meta = html.escape(" · ".join(meta_parts))
                    dosen_nama = html.escape(str(s.dosen))
                    tooltip = html.escape(
                        f"{s.kode_mk} | {s.mata_kuliah} | Kelas {s.kelas} | Ruang {s.ruang} | {s.dosen} ({s.jam})"
                    )
                    chips.append(
                        f'<div class="tt-course c{color_idx}" title="{tooltip}">'
                        f'<span class="tt-course-name">{nama_mk}{gab_badge}</span>'
                        f'<span class="tt-course-meta">{meta}</span>'
                        f'<span class="tt-course-lecturer">{dosen_nama}</span>'
                        "</div>"
                    )
                parts.append(f'<div class="tt-slot-cell">{"".join(chips)}</div>')

    parts.append("</div></div>")
    return "".join(parts)


def render_convergence_fig(hasil):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "axes.edgecolor": "#26171C",
        "axes.linewidth": 1.8,
        "xtick.color": "#594047",
        "ytick.color": "#594047",
        "text.color": "#26171C",
    })
    gen = list(range(len(hasil.riwayat_terbaik)))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 3.7), facecolor="#FFFFFF")

    # Panel 1: Best vs Avg Fitness (gaya Schedulino: Magenta Berry & Teal)
    a1.set_facecolor("#FFF0F2")
    a1.fill_between(gen, hasil.riwayat_terbaik, color="#FCE7F3", alpha=0.65)
    a1.plot(gen, hasil.riwayat_terbaik, lw=2.6, color="#B7005E", label="Fitness Terbaik")
    a1.plot(gen, hasil.riwayat_rata2, lw=2.0, ls="--", color="#006A61", label="Rata-rata Populasi")
    a1.set_ylim(-0.03, 1.08)
    a1.set_title("Konvergensi Fitness AG", fontsize=11, fontweight="bold", pad=10)
    a1.set_xlabel("Generasi", fontsize=9, fontweight="bold")
    a1.set_ylabel("Nilai Fitness (0 - 1)", fontsize=9, fontweight="bold")
    a1.grid(True, color="#E1BEC6", ls="--", lw=0.9)
    a1.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#26171C", fancybox=False, fontsize=8)

    # Panel 2: Pelanggaran Kendala Keras
    a2.set_facecolor("#FFF0F2")
    a2.plot(gen, hasil.riwayat_keras, lw=2.6, color="#4B41E1", label="Pelanggaran Keras")
    a2.fill_between(gen, hasil.riwayat_keras, color="#E0E7FF", alpha=0.7)
    a2.set_title("Penurunan Pelanggaran Keras", fontsize=11, fontweight="bold", pad=10)
    a2.set_xlabel("Generasi", fontsize=9, fontweight="bold")
    a2.set_ylabel("Jumlah Bentrok", fontsize=9, fontweight="bold")
    a2.grid(True, color="#E1BEC6", ls="--", lw=0.9)

    for ax in (a1, a2):
        for sp in ("top", "right", "left", "bottom"):
            ax.spines[sp].set_visible(True)
            ax.spines[sp].set_color("#26171C")
            ax.spines[sp].set_linewidth(1.6)
        if hasil.generasi_valid_pertama is not None:
            ax.axvline(hasil.generasi_valid_pertama, ls=":", lw=1.6, color="#15803D")

    if hasil.generasi_valid_pertama is not None:
        maks_k = max(max(hasil.riwayat_keras), 1)
        x_txt = min(len(gen) * 0.62, hasil.generasi_valid_pertama + max(3, len(gen) * 0.06))
        a2.annotate(
            f"Valid: Gen {hasil.generasi_valid_pertama}",
            xy=(hasil.generasi_valid_pertama, 0),
            xytext=(x_txt, maks_k * 0.62),
            fontsize=8.5,
            fontweight="bold",
            color="#14532D",
            bbox=dict(boxstyle="square,pad=0.3", fc="#DCFCE7", ec="#26171C", lw=1.4),
            arrowprops=dict(arrowstyle="->", color="#26171C", lw=1.3),
        )

    fig.tight_layout(pad=1.5)
    return fig


def render_export_summary_html(d_res: DataJadwal, ringkas: dict, b_res: dict) -> str:
    keras_ok = ringkas["total_keras"] == 0
    st_cls = "ok" if keras_ok else "warn"
    st_txt = "Lulus (0 bentrok)" if keras_ok else f"Gagal ({ringkas['total_keras']} bentrok)"
    rows = [
        ("Sesi Terjadwal", f"{d_res.n_sesi} sesi ({int(d_res.durasi.sum())} unit)", ""),
        ("Status Kendala Keras", st_txt, st_cls),
        (f"Bobot Keras ({b_res['keras']:g})", f"D:{ringkas['dosen_bentrok']} · R:{ringkas['ruang_bentrok']} · K:{ringkas['kelas_bentrok']}", ""),
        ("Kapasitas / Blokir / Lintas", f"{ringkas['kapasitas']} / {ringkas['unit_terblokir']} / {ringkas['lintas_hari']}", ""),
        ("Preferensi Dosen / Jeda Kelas", f"{ringkas['preferensi_dosen']} / {ringkas['jeda_kelas']}", ""),
        ("Padat Kelas / Padat Dosen", f"{ringkas['padat_kelas']} / {ringkas['padat_dosen']}", ""),
    ]
    items = []
    for k, v, cls in rows:
        v_cls = f"export-val {cls}".strip()
        items.append(
            f'<div class="export-row">'
            f'<span class="export-key">{html.escape(k)}</span>'
            f'<span class="{v_cls}">{html.escape(v)}</span>'
            "</div>"
        )
    return f'<div class="export-summary-box">{"".join(items)}</div>'


def render_eksperimen_section(base_dir: Path):
    out_dir = base_dir / "output_uas"
    e_banding = out_dir / "eksperimen_banding" / "ringkasan.csv"
    e_uji = out_dir / "eksperimen_banding" / "uji_statistik.csv"
    e_ablasi = out_dir / "eksperimen_ablasi" / "ringkasan.csv"
    e_tuning = out_dir / "eksperimen_tuning" / "ringkasan.csv"

    if e_banding.exists():
        st.markdown('<div class="toon-sec-head">Perbandingan 30 Run: AG Dasar vs AG Pengembangan</div>', unsafe_allow_html=True)
        st.dataframe(pd.read_csv(e_banding), width="stretch", hide_index=True)
    if e_uji.exists():
        st.markdown('<div class="toon-sec-head">Uji Statistik (Wilcoxon dan Uji-t)</div>', unsafe_allow_html=True)
        st.dataframe(pd.read_csv(e_uji), width="stretch", hide_index=True)
    if e_ablasi.exists():
        st.markdown('<div class="toon-sec-head">Eksperimen Ablasi Operator</div>', unsafe_allow_html=True)
        st.dataframe(pd.read_csv(e_ablasi), width="stretch", hide_index=True)
    if e_tuning.exists():
        st.markdown('<div class="toon-sec-head">Penyetelan Parameter Terkontrol</div>', unsafe_allow_html=True)
        st.dataframe(pd.read_csv(e_tuning), width="stretch", hide_index=True)
    if not any(p.exists() for p in (e_banding, e_ablasi, e_tuning)):
        st.info("Belum ada hasil eksperimen di folder output_uas/. Jalankan eksperimen.py terlebih dahulu.")


# ------------------------------------------------------------------ Top Header (No Sidebar)
BASE_DIR = Path(__file__).resolve().parent

status_cls, status_text = "ready", "Siap Dijalankan"
if "hasil_ag" in st.session_state:
    h_now = st.session_state["hasil_ag"]
    if h_now.pelanggaran_keras == 0:
        status_cls = "ok"
        status_text = f"0 Bentrok · Valid (Gen {h_now.generasi_valid_pertama})"
    else:
        status_cls = "warn"
        status_text = f"{h_now.pelanggaran_keras} Pelanggaran Keras"

st.markdown(
    f"""
    <header class="toon-header">
      <div class="toon-brand">
        <div class="toon-mascot">{SVG_MASCOT}</div>
        <div>
          <div class="toon-title-row">
            <div class="toon-title">Optimasi Penjadwalan Kuliah</div>
            <span class="toon-tag">Algoritma Genetika · Kel 8</span>
          </div>
          <p class="toon-subtitle">Program Studi Teknik Informatika, Fakultas Teknik, Universitas Palangka Raya</p>
        </div>
      </div>
      <div class="toon-status {status_cls}">
        <span class="toon-dot" aria-hidden="true"></span>
        <span>{html.escape(status_text)}</span>
      </div>
    </header>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------ Top Horizontal Control Bar (No Sidebar)
with st.container(border=True, key="toon_card_ctrl"):
    c_pop, c_gen, c_pc, c_pm, c_rep, c_btn = st.columns(
        [1.05, 1.05, 1.05, 1.05, 1.85, 1.35],
        gap="small",
        vertical_alignment="bottom",
    )
    with c_pop:
        ukuran_populasi = st.number_input("Populasi", min_value=20, max_value=300, value=100, step=10)
    with c_gen:
        maks_generasi = st.number_input("Generasi", min_value=20, max_value=500, value=120, step=10)
    with c_pc:
        pc = st.number_input("Crossover (pc)", min_value=0.10, max_value=1.00, value=0.80, step=0.05, format="%.2f")
    with c_pm:
        pm = st.number_input("Mutasi (pm)", min_value=0.01, max_value=0.25, value=0.01, step=0.01, format="%.2f")
    with c_rep:
        mode_operator = st.selectbox(
            "Mode Operator AG",
            ["Repair + Adaptif + Imigran", "Repair + Mutasi Adaptif", "Repair Saja", "AG Dasar (Tanpa Repair)"],
            index=0,
        )
    with c_btn:
        jalankan = st.button("Jalankan Optimasi", type="primary", width="stretch")

    with st.expander("Unggah CSV Kustom & Pengaturan Lanjutan (Seleksi, Seed, Bobot Fitness)"):
        st.markdown('<div class="adv-subhead">1. Sumber Data &amp; Operator Dasar</div>', unsafe_allow_html=True)
        r1_c1, r1_c2, r1_c3, r1_c4, r1_c5 = st.columns([1.4, 1.0, 1.0, 0.9, 1.0], gap="small")
        with r1_c1:
            sumber = st.selectbox(
                "Sumber Dataset CSV",
                ["Data bawaan (TI UPR)", "Unggah berkas CSV"],
                index=0,
            )
        with r1_c2:
            seleksi = st.selectbox("Metode Seleksi", ["turnamen", "roulette"], index=1)
        with r1_c3:
            crossover = st.selectbox("Tipe Crossover", ["uniform", "satu_titik"], index=0)
        with r1_c4:
            n_elit = st.number_input("Elitisme", min_value=0, max_value=10, value=2, step=1)
        with r1_c5:
            seed = st.number_input("Seed Acak", min_value=0, max_value=999999, value=42, step=1)

        f_mk = f_dos = f_rng = f_kls = f_slt = f_blk = None
        if sumber == "Unggah berkas CSV":
            u1, u2, u3 = st.columns(3, gap="small")
            with u1:
                f_mk = st.file_uploader("1. mata_kuliah.csv", type="csv")
                f_kls = st.file_uploader("4. kelas.csv", type="csv")
            with u2:
                f_dos = st.file_uploader("2. dosen.csv", type="csv")
                f_slt = st.file_uploader("5. slot.csv", type="csv")
            with u3:
                f_rng = st.file_uploader("3. ruang.csv", type="csv")
                f_blk = st.file_uploader("6. blokir.csv (opsional)", type="csv")

        st.markdown('<div class="adv-subhead" style="margin-top:12px">2. Bobot Penalti Fungsi Fitness</div>', unsafe_allow_html=True)
        b1, b2, b3, b4, b5 = st.columns(5, gap="small")
        with b1:
            b_keras = st.number_input("Kendala Keras", value=float(BOBOT["keras"]), step=100.0, format="%.1f")
        with b2:
            b_pref = st.number_input("Preferensi Dosen", value=float(BOBOT["preferensi_dosen"]), step=0.5, format="%.1f")
        with b3:
            b_jeda = st.number_input("Jeda Kelas", value=float(BOBOT["jeda_kelas"]), step=0.5, format="%.1f")
        with b4:
            b_pkls = st.number_input("Padat Kelas", value=float(BOBOT["padat_kelas"]), step=0.5, format="%.1f")
        with b5:
            b_pdos = st.number_input("Padat Dosen", value=float(BOBOT["padat_dosen"]), step=0.5, format="%.1f")

        bobot_kustom = {
            "keras": b_keras,
            "preferensi_dosen": b_pref,
            "jeda_kelas": b_jeda,
            "padat_kelas": b_pkls,
            "padat_dosen": b_pdos,
        }

# Pemetaan pilihan operator
pakai_repair = mode_operator != "AG Dasar (Tanpa Repair)"
pakai_adaptif = mode_operator in ("Repair + Adaptif + Imigran", "Repair + Mutasi Adaptif")
imigran = 0.05 if mode_operator == "Repair + Adaptif + Imigran" else 0.0

# ------------------------------------------------------------------ Muat Data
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
        p_repair=0.30,
        mutasi_adaptif=pakai_adaptif,
        imigran=imigran,
        seed=int(seed),
    )
    with st.spinner("Menjalankan evolusi Algoritma Genetika..."):
        hasil = jalankan_ag(data, cfg, bobot=bobot_kustom)
    st.session_state["hasil_ag"] = hasil
    st.session_state["data_ag"] = data
    st.session_state["bobot_ag"] = bobot_kustom
    st.rerun()

# ------------------------------------------------------------------ Tampilan Utama
if data_error:
    st.error(f"Gagal memuat dataset CSV: {data_error}")
elif data is None:
    st.info("Buka panel Unggah CSV Kustom di atas untuk mengunggah kelima berkas CSV wajib, atau pilih Data bawaan (TI UPR).")
elif "hasil_ag" not in st.session_state:
    judul_blk, sub_blk = info_blokir_dinamis(data)
    kap_min, kap_maks = int(data.kapasitas.min()), int(data.kapasitas.max())
    render_kpi_grid([
        ("Sesi Kuliah", f"{data.n_sesi}", f"{int(data.durasi.sum())} unit (@50 mnt)", "berry", SVG_BOOK),
        ("Dosen Pengampu", f"{len(data.dosen)}", "Nama lengkap & preferensi waktu", "teal", SVG_CHECK),
        ("Ruang & Kelas", f"{data.n_ruang} / {len(data.kelas)}", f"Kapasitas {kap_min}-{kap_maks} mhs", "indigo", SVG_TROPHY),
        (judul_blk, f"{int(data.terblokir.sum())} unit", sub_blk, "ok", SVG_CLOCK),
    ])

    with st.container(border=True, key="toon_card_preview"):
        tab_data, tab_eks = st.tabs(["Pratinjau Dataset", "Hasil Eksperimen (30 Run)"])
        with tab_data:
            t_mk, t_dos, t_rng, t_kls, t_blk = st.tabs([
                f"Mata Kuliah ({data.n_sesi})",
                f"Dosen ({len(data.dosen)})",
                f"Ruang ({data.n_ruang})",
                f"Kelas ({len(data.kelas)})",
                f"Slot Terblokir ({int(data.terblokir.sum())})",
            ])
            t_mk.dataframe(data.mata_kuliah, width="stretch", height=360, hide_index=True)
            t_dos.dataframe(data.dosen, width="stretch", height=360, hide_index=True)
            t_rng.dataframe(data.ruang, width="stretch", height=360, hide_index=True)
            t_kls.dataframe(data.kelas, width="stretch", height=360, hide_index=True)
            if data.blokir is not None and len(data.blokir):
                t_blk.dataframe(data.blokir, width="stretch", height=200, hide_index=True)
            else:
                t_blk.write("Tidak ada slot terblokir.")
        with tab_eks:
            render_eksperimen_section(BASE_DIR)

else:
    hasil = st.session_state["hasil_ag"]
    d_res: DataJadwal = st.session_state["data_ag"]
    b_res: dict = st.session_state["bobot_ag"]
    daftar = tabel_daftar(hasil.terbaik, d_res)
    ringkas = ringkasan_pelanggaran(hasil.terbaik, d_res, b_res)

    # 4-Column KPI Strip (sesuai desain Schedulino)
    conflict_cls = "ok" if hasil.pelanggaran_keras == 0 else "warn"
    conflict_sub = "Bebas bentrok ruang, dosen & kelas" if hasil.pelanggaran_keras == 0 else "Aktifkan Repair / tambah generasi"
    gen_sub = (
        f"Valid di Gen {hasil.generasi_valid_pertama} / {hasil.konfigurasi['maks_generasi']}"
        if hasil.generasi_valid_pertama is not None
        else "Belum mencapai jadwal valid"
    )
    _, sub_blk_res = info_blokir_dinamis(d_res)
    render_kpi_grid([
        ("Fitness Terbaik", f"{hasil.fitness_terbaik * 100:.1f}%", gen_sub, "berry", SVG_TROPHY),
        ("Pelanggaran Keras", f"{hasil.pelanggaran_keras}", conflict_sub, conflict_cls, SVG_CHECK),
        ("Sesi Terjadwal", f"{len(daftar)} / {d_res.n_sesi}", f"{d_res.n_ruang} ruang · {len(d_res.dosen)} dosen", "indigo", SVG_BOOK),
        ("Biaya Lunak & Waktu", f"{hasil.biaya_lunak:.1f}", f"{hasil.waktu_detik:.2f} dtk · {sub_blk_res}", "teal", SVG_CLOCK),
    ])

    # Weekly Timetable Card
    with st.container(border=True, key="toon_card_tt"):
        h_left, h_right = st.columns([1.45, 1.85], gap="medium", vertical_alignment="bottom")
        with h_left:
            st.markdown('<div class="toon-sec-head">Jadwal Mingguan</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="toon-sec-sub" style="margin-bottom:0">Jadwal Senin sampai Jumat lengkap dengan mata kuliah, kelas, ruang, dan dosen.</div>',
                unsafe_allow_html=True,
            )
        with h_right:
            f1, f2 = st.columns([1.0, 1.35], gap="small", vertical_alignment="bottom")
            with f1:
                mode_view = st.selectbox("Filter Tampilan", ["Semua Sesi", "Per Kelas", "Per Dosen", "Per Ruang"], index=0)
            k_pil = dos_pil = rng_pil = None
            with f2:
                if mode_view == "Per Kelas":
                    k_pil = st.selectbox("Pilih Kelas", d_res.kelas["kode"].tolist())
                elif mode_view == "Per Dosen":
                    dos_pil = st.selectbox("Pilih Dosen", d_res.dosen["nama"].tolist())
                elif mode_view == "Per Ruang":
                    rng_pil = st.selectbox("Pilih Ruang", d_res.ruang["kode"].tolist())
                else:
                    st.selectbox(
                        "Cakupan Aktif",
                        [f"Seluruh {d_res.n_sesi} Sesi ({len(d_res.kelas)} Kelas)"],
                        index=0,
                        disabled=True,
                    )

        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        st.markdown(
            render_timetable_html(daftar, d_res, kelas=k_pil, dosen=dos_pil, ruang=rng_pil),
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)

    # Bottom Row: Convergence Chart (8 cols) + Export & Summary Card (4 cols)
    col_chart, col_export = st.columns([7.7, 4.3], gap="medium")
    with col_chart:
        with st.container(border=True, key="toon_card_chart"):
            st.markdown('<div class="toon-sec-head">Konvergensi Fitness AG</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="toon-sec-sub">Perkembangan fitness terbaik vs rata-rata populasi dan penurunan pelanggaran keras.</div>',
                unsafe_allow_html=True,
            )
            fig = render_convergence_fig(hasil)
            st.pyplot(fig, width="stretch")
            plt.close(fig)

    with col_export:
        with st.container(border=True, key="toon_card_export"):
            st.markdown('<div class="toon-sec-head">Ekspor &amp; Validasi</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="toon-sec-sub">Unduh paket jadwal hasil optimasi beserta rincian pemeriksaan seluruh kendala.</div>',
                unsafe_allow_html=True,
            )
            st.markdown(render_export_summary_html(d_res, ringkas, b_res), unsafe_allow_html=True)

            st.download_button(
                "Unduh Jadwal CSV",
                data=daftar.to_csv(index=False).encode("utf-8"),
                file_name="jadwal_terbaik.csv",
                mime="text/csv",
                width="stretch",
                key="dl_csv",
            )
            st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
            st.download_button(
                "Unduh Jadwal Excel (.xlsx)",
                data=buat_excel_bytes(hasil.terbaik, d_res, b_res),
                file_name="jadwal_terbaik.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                width="stretch",
                key="dl_xlsx",
            )

            detail_keras = jelaskan_pelanggaran(hasil.terbaik, d_res)
            if detail_keras:
                st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
                with st.expander(f"Lihat {len(detail_keras)} Detail Bentrok"):
                    for msg in detail_keras:
                        st.write(f"- {msg}")

    st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)

    # Tabs Tambahan dalam Sticker Card: Daftar Sesi & Hasil Eksperimen
    with st.container(border=True, key="toon_card_tabs"):
        tab_daftar, tab_eks = st.tabs(["Daftar Sesi Lengkap", "Hasil Eksperimen (30 Run)"])
        with tab_daftar:
            c_f1, c_f2 = st.columns([2.0, 1.5], gap="small")
            with c_f1:
                hari_pil = st.multiselect("Filter Hari", HARI, default=HARI)
            with c_f2:
                cari = st.text_input("Cari mata kuliah, kelas, dosen, atau ruang", "")
            df_tampil = daftar[daftar["hari"].isin(hari_pil)]
            if cari.strip():
                q = cari.strip().lower()
                mask = df_tampil.astype(str).apply(lambda col: col.str.lower().str.contains(q, regex=False)).any(axis=1)
                df_tampil = df_tampil[mask]
            st.dataframe(df_tampil, width="stretch", height=420, hide_index=True)

        with tab_eks:
            render_eksperimen_section(BASE_DIR)

st.markdown(
    """
    <footer class="toon-footer">
      <span>Optimasi Penjadwalan Kuliah · Kelompok 8 · Program Studi Teknik Informatika, Universitas Palangka Raya</span>
      <span>Seluruh operator Algoritma Genetika ditulis dari nol tanpa DEAP/PyGAD</span>
    </footer>
    """,
    unsafe_allow_html=True,
)
