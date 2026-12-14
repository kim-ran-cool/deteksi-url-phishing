import html
import os
import sys
import struct
import types
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from feature_extractor import extract_features_from_url, normalize_url

st.set_page_config(
    page_title="PhishGuard AI — Deteksi URL Phishing",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Konfigurasi standar sistem (terkalibrasi optimal)
PRIMARY_MODEL_NAME = "XGBoost Tuned"
DEFAULT_THRESHOLD = 0.50


def _html(markup: str) -> str:
    """Merapikan blok HTML agar tidak dibaca sebagai code block oleh Markdown."""
    return " ".join(line.strip() for line in markup.strip().splitlines())


# Ikon SVG inline (hanya untuk tampilan)
ICON_SHIELD_OK = (
    '<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round"><path d="M12 3l8 3v6c0 5-3.5 8-8 9-4.5-1-8-4-8-9V6z"/>'
    '<path d="M9 12l2 2 4-4"/></svg>'
)
ICON_SHIELD_BAD = (
    '<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round"><path d="M12 3l8 3v6c0 5-3.5 8-8 9-4.5-1-8-4-8-9V6z"/>'
    '<path d="M12 8v5"/><path d="M12 16.2v.01"/></svg>'
)

# ==============================================================================
# TEMA: TERANG (DEFAULT) / GELAP — SATU SUMBER WARNA UNTUK SELURUH HALAMAN
# ==============================================================================
# Nilai toggle dibaca dari run sebelumnya (state widget sudah tersedia di awal script).
DARK = bool(st.session_state.get("dark_mode", False))

if DARK:
    PALETTE = {
        "scheme": "dark",
        "bg": "#0b1220",
        "surface": "#131d2e",
        "surface2": "#1a2740",
        "text": "#e6edf7",
        "muted": "#93a4bd",
        "line": "#263650",
        "accent": "#14b8a6",
        "accent_text": "#5eead4",
        "accent_bg": "rgba(45, 212, 191, 0.12)",
        "accent_line": "rgba(45, 212, 191, 0.35)",
        "hero": "linear-gradient(135deg, #10303a 0%, #131d2e 70%)",
        "safe": "#22c08a",
        "danger": "#f26b6f",
    }
else:
    PALETTE = {
        "scheme": "light",
        "bg": "#f5f8fb",
        "surface": "#ffffff",
        "surface2": "#eef3f8",
        "text": "#0f1b2d",
        "muted": "#5b6b80",
        "line": "#dbe3ec",
        "accent": "#0f9d8a",
        "accent_text": "#0b7f70",
        "accent_bg": "rgba(15, 157, 138, 0.09)",
        "accent_line": "rgba(15, 157, 138, 0.35)",
        "hero": "linear-gradient(135deg, #e3f6f2 0%, #ffffff 70%)",
        "safe": "#14a36e",
        "danger": "#e5484d",
    }

st.markdown(
    f"""
    <style>
    :root {{
        color-scheme: {PALETTE['scheme']};
        --bg: {PALETTE['bg']};
        --surface: {PALETTE['surface']};
        --surface2: {PALETTE['surface2']};
        --text: {PALETTE['text']};
        --muted: {PALETTE['muted']};
        --line: {PALETTE['line']};
        --accent: {PALETTE['accent']};
        --accent-text: {PALETTE['accent_text']};
        --accent-bg: {PALETTE['accent_bg']};
        --accent-line: {PALETTE['accent_line']};
        --hero: {PALETTE['hero']};
        --safe: {PALETTE['safe']};
        --danger: {PALETTE['danger']};
        --track: rgba(128, 138, 158, 0.24);
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# CUSTOM CSS — SEMUA KOMPONEN MEMAKAI VARIABEL TEMA DI ATAS
# ==============================================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

    /* ---------- Dasar halaman ---------- */
    html, body, .stApp, .stApp p, .stApp label, .stApp li, .stApp input, .stApp button,
    .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5,
    .stApp [data-testid="stMarkdownContainer"], .stApp [data-testid="stCaptionContainer"] {
        font-family: 'Plus Jakarta Sans', system-ui, -apple-system, 'Segoe UI', sans-serif;
    }
    .stApp { background: var(--bg) !important; color: var(--text) !important; }
    header[data-testid="stHeader"] { background: transparent; }
    footer { visibility: hidden; }
    .block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1200px; }
    .stApp h4 {
        font-weight: 700;
        letter-spacing: -0.015em;
        font-size: 1.12rem;
        padding-top: 0.4rem;
        color: var(--text);
    }
    [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color: var(--muted) !important; }
    .stSpinner, .stSpinner p { color: var(--muted) !important; }

    /* ---------- Toggle tema ---------- */
    .stToggle label p { font-weight: 600; font-size: 0.86rem; color: var(--text) !important; }

    /* ---------- Hero ---------- */
    .hero {
        padding: 2.2rem 2.4rem;
        border-radius: 20px;
        border: 1px solid var(--line);
        background: var(--hero);
        margin: 0.4rem 0 1.6rem 0;
    }
    .hero-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        padding: 0.3rem 0.8rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        color: var(--accent-text);
        background: var(--accent-bg);
        border: 1px solid var(--accent-line);
        margin-bottom: 1rem;
    }
    .hero-pill .dot {
        width: 7px; height: 7px; border-radius: 50%;
        background: var(--accent);
    }
    .hero-brand {
        font-size: 0.98rem;
        font-weight: 700;
        color: var(--accent-text);
        margin: 0 0 0.3rem 0;
    }
    .hero-title {
        font-size: 2.6rem;
        font-weight: 800;
        line-height: 1.1;
        letter-spacing: -0.035em;
        margin: 0 0 0.8rem 0 !important;
        padding: 0 !important;
        color: var(--text) !important;
    }
    .hero-subtitle {
        font-size: 1rem;
        line-height: 1.65;
        color: var(--muted);
        margin: 0;
        max-width: 42rem;
    }

    /* ---------- Tab ---------- */
    .stTabs [data-baseweb="tab-list"] { gap: 0.4rem; border-bottom: 1px solid var(--line); }
    .stTabs button[data-baseweb="tab"] { height: 2.9rem; padding: 0 1.1rem; border-radius: 10px 10px 0 0; background: transparent; }
    .stTabs button[data-baseweb="tab"] p { font-weight: 600; font-size: 0.95rem; color: var(--muted); }
    .stTabs button[data-baseweb="tab"][aria-selected="true"] p { color: var(--text); }
    .stTabs [data-baseweb="tab-highlight"] { background-color: var(--accent) !important; height: 3px; border-radius: 3px; }
    .stTabs [data-baseweb="tab-border"] { background-color: var(--line) !important; }

    /* ---------- Form pemindai ---------- */
    div[data-testid="stForm"] {
        padding: 1.2rem 1.3rem 1.3rem 1.3rem !important;
        border: 1px solid var(--line) !important;
        border-radius: 16px !important;
        background: var(--surface);
        margin-top: 0.6rem;
    }
    .stTextInput label p { font-weight: 600; font-size: 0.88rem; color: var(--text) !important; }
    .stTextInput div[data-baseweb="input"],
    .stTextInput div[data-baseweb="base-input"] {
        background: var(--surface2) !important;
        border-radius: 11px;
    }
    .stTextInput div[data-baseweb="input"] {
        border: 1px solid var(--line);
        overflow: hidden;
    }
    .stTextInput div[data-baseweb="input"]:focus-within {
        border-color: var(--accent);
        box-shadow: 0 0 0 3px var(--accent-bg);
    }
    .stTextInput input {
        font-family: 'JetBrains Mono', ui-monospace, monospace !important;
        font-size: 0.92rem;
        padding: 0.75rem 0.9rem;
        color: var(--text) !important;
        -webkit-text-fill-color: var(--text) !important;
        background: transparent !important;
    }
    .stTextInput input::placeholder { color: var(--muted) !important; -webkit-text-fill-color: var(--muted) !important; opacity: 0.8; }
    .stFormSubmitButton button, button[kind="primary"], button[kind="primaryFormSubmit"] {
        height: 3rem;
        border-radius: 11px;
        border: 0;
        background: var(--accent);
        color: #ffffff;
        transition: filter 0.15s ease, transform 0.15s ease;
    }
    .stFormSubmitButton button p, button[kind="primary"] p, button[kind="primaryFormSubmit"] p {
        font-weight: 700; font-size: 0.95rem; color: #ffffff !important;
    }
    .stFormSubmitButton button:hover, button[kind="primary"]:hover, button[kind="primaryFormSubmit"]:hover {
        filter: brightness(0.92); border: 0; color: #ffffff;
    }
    .stFormSubmitButton button:active { transform: translateY(1px); }

    /* ---------- Kartu hasil ---------- */
    .verdict {
        border-radius: 20px;
        padding: 1.6rem 1.8rem 1.5rem 1.8rem;
        margin: 1.2rem 0 1.6rem 0;
        border: 1.5px solid;
    }
    .verdict-safe { --vc: var(--safe); border-color: var(--safe); background: color-mix(in srgb, var(--safe) 10%, var(--surface)); }
    .verdict-phish { --vc: var(--danger); border-color: var(--danger); background: color-mix(in srgb, var(--danger) 10%, var(--surface)); }
    .verdict-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 1.5rem; flex-wrap: wrap; }
    .verdict-main { display: flex; gap: 1rem; align-items: flex-start; min-width: 0; flex: 1 1 22rem; }
    .verdict-icon {
        flex: 0 0 auto; width: 52px; height: 52px; border-radius: 14px;
        display: flex; align-items: center; justify-content: center;
        color: #ffffff; background: var(--vc);
    }
    .verdict-label { font-size: 0.85rem; font-weight: 700; color: var(--vc); margin-bottom: 0.15rem; }
    .verdict-title { font-size: 1.65rem; font-weight: 800; letter-spacing: -0.025em; line-height: 1.2; margin: 0; color: var(--vc); }
    .verdict-desc { margin: 0.7rem 0 0 0; font-size: 0.94rem; line-height: 1.6; color: var(--text); }
    .verdict-desc code {
        font-family: 'JetBrains Mono', ui-monospace, monospace;
        font-size: 0.84rem; padding: 0.15rem 0.5rem; border-radius: 6px;
        background: var(--track); color: var(--text); word-break: break-all;
    }
    .verdict-score { text-align: right; flex: 0 0 auto; }
    .verdict-score-num { font-size: 2.6rem; font-weight: 800; letter-spacing: -0.04em; line-height: 1; color: var(--vc); }
    .verdict-score-cap { font-size: 0.78rem; font-weight: 600; color: var(--muted); margin-top: 0.3rem; }
    .verdict-chip {
        display: inline-block; margin-top: 0.55rem; font-size: 0.74rem; font-weight: 600;
        padding: 0.2rem 0.65rem; border-radius: 999px;
        border: 1px solid var(--line); background: var(--surface); color: var(--text);
    }

    /* Meter risiko */
    .meter { margin-top: 1.5rem; }
    .meter-track { position: relative; height: 12px; border-radius: 999px; background: var(--track); }
    .meter-fill { height: 100%; border-radius: 999px; background: var(--vc); animation: meterGrow 0.9s cubic-bezier(0.22, 0.9, 0.3, 1) both; }
    .meter-tick { position: absolute; top: -5px; bottom: -5px; width: 2px; background: var(--text); opacity: 0.7; border-radius: 2px; }
    .meter-scale {
        position: relative; display: flex; justify-content: space-between;
        margin-top: 0.55rem; font-size: 0.74rem; font-weight: 600; color: var(--muted); height: 1rem;
    }
    .meter-thr { position: absolute; transform: translateX(-50%); white-space: nowrap; }
    @keyframes meterGrow { from { width: 0 !important; } }
    @media (prefers-reduced-motion: reduce) { .meter-fill { animation: none; } }

    /* ---------- Telemetri & kartu angka ---------- */
    .telemetry-card, .stat-card {
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: 14px;
        padding: 1rem 1.05rem 1.05rem 1.05rem;
        height: 100%;
    }
    .telemetry-label, .stat-label { font-size: 0.8rem; font-weight: 600; color: var(--muted); margin-bottom: 0.55rem; }
    .telemetry-value { font-size: 1.28rem; font-weight: 800; letter-spacing: -0.02em; margin-bottom: 0.3rem; line-height: 1.25; color: var(--text); }
    .telemetry-sub { font-size: 0.8rem; color: var(--muted); line-height: 1.4; }
    .stat-value { font-size: 1.7rem; font-weight: 800; letter-spacing: -0.03em; line-height: 1.15; color: var(--text); }
    .stat-sub { font-size: 0.8rem; font-weight: 600; color: var(--accent-text); margin-top: 0.4rem; }

    /* ---------- Kartu model ---------- */
    .model-card { background: var(--surface); border: 1px solid var(--line); border-radius: 14px; padding: 1.05rem 1.15rem 1.15rem 1.15rem; height: 100%; }
    .model-card-active { border: 1.5px solid var(--accent); background: var(--accent-bg); }
    .model-role { font-size: 0.76rem; font-weight: 600; color: var(--muted); }
    .model-name { font-size: 1.08rem; font-weight: 800; letter-spacing: -0.015em; margin: 0.15rem 0 0.55rem 0; color: var(--text); }
    .model-status { font-size: 0.94rem; font-weight: 700; margin-bottom: 0.7rem; }
    .mini-meter { height: 6px; border-radius: 999px; background: var(--track); overflow: hidden; }
    .mini-meter > div { height: 100%; border-radius: 999px; }

    /* ---------- Expander ---------- */
    div[data-testid="stExpander"] { border: 1px solid var(--line) !important; border-radius: 14px !important; background: var(--surface); margin-bottom: 0.7rem; }
    div[data-testid="stExpander"] details, div[data-testid="stExpander"] summary { background: transparent !important; }
    div[data-testid="stExpander"] summary p { font-weight: 600; color: var(--text) !important; }
    div[data-testid="stExpander"] summary svg { color: var(--muted); }

    /* ---------- Callout ---------- */
    .winner-box {
        background: var(--surface);
        border: 1px solid var(--line);
        border-left: 4px solid var(--accent);
        border-radius: 16px;
        padding: 1.4rem 1.6rem;
        margin: 0.8rem 0 1.4rem 0;
    }
    .winner-box h4 { margin: 0 0 0.55rem 0; padding: 0; color: var(--text); font-size: 1.2rem; font-weight: 800; letter-spacing: -0.02em; }
    .winner-box p { margin: 0; font-size: 0.94rem; line-height: 1.7; color: var(--muted); }
    .winner-box b { color: var(--text); }
    .winner-box code {
        font-family: 'JetBrains Mono', ui-monospace, monospace;
        font-size: 0.82rem; padding: 0.1rem 0.4rem; border-radius: 5px;
        background: var(--accent-bg); color: var(--accent-text);
    }

    /* ---------- Tabel kustom ---------- */
    .tbl-wrap { overflow: auto; border: 1px solid var(--line); border-radius: 14px; background: var(--surface); }
    .tbl { width: 100%; border-collapse: collapse; font-size: 0.85rem; color: var(--text); }
    .tbl th {
        position: sticky; top: 0; z-index: 1;
        background: var(--surface2); color: var(--muted);
        text-align: left; padding: 0.65rem 0.85rem; font-weight: 700; font-size: 0.78rem;
        white-space: nowrap; border-bottom: 1px solid var(--line);
    }
    .tbl td { padding: 0.6rem 0.85rem; border-bottom: 1px solid var(--line); white-space: nowrap; }
    .tbl tr:last-child td { border-bottom: 0; }
    .tbl td.num { text-align: right; font-variant-numeric: tabular-nums; }
    .tbl th.num { text-align: right; }
    .tbl tr.hl td { background: var(--accent-bg); font-weight: 600; }

    /* ---------- Grafik batang kustom ---------- */
    .bchart { background: var(--surface); border: 1px solid var(--line); border-radius: 14px; padding: 1.1rem 1.25rem 0.9rem 1.25rem; }
    .bgroup { margin-bottom: 1rem; }
    .bgroup-title { font-size: 0.8rem; font-weight: 700; color: var(--muted); margin-bottom: 0.35rem; }
    .brow { display: grid; grid-template-columns: 9.2rem 1fr 4.4rem; gap: 0.7rem; align-items: center; margin: 0.3rem 0; font-size: 0.82rem; color: var(--text); }
    .btrack { height: 10px; border-radius: 999px; background: var(--track); overflow: hidden; }
    .bfill { height: 100%; border-radius: 999px; }
    .bval { text-align: right; font-weight: 700; font-variant-numeric: tabular-nums; }
    .bnote { font-size: 0.74rem; color: var(--muted); margin-top: 0.2rem; }

    /* ---------- Sidebar ---------- */
    section[data-testid="stSidebar"], section[data-testid="stSidebar"] > div { background: var(--surface) !important; }
    section[data-testid="stSidebar"] { border-right: 1px solid var(--line); }
    .side-title { font-size: 1.05rem; font-weight: 800; letter-spacing: -0.015em; margin: 0.2rem 0 0.9rem 0; color: var(--text); }
    .side-engine { border-radius: 14px; padding: 0.95rem 1.05rem; background: var(--accent-bg); border: 1px solid var(--accent-line); margin-bottom: 1.1rem; }
    .side-engine-label { font-size: 0.76rem; font-weight: 600; color: var(--muted); }
    .side-engine-name { font-size: 1.12rem; font-weight: 800; letter-spacing: -0.015em; margin-top: 0.1rem; color: var(--text); }
    .spec-row {
        display: flex; justify-content: space-between; align-items: baseline; gap: 0.8rem;
        padding: 0.55rem 0; border-bottom: 1px solid var(--line); font-size: 0.84rem; color: var(--text);
    }
    .spec-row:last-child { border-bottom: 0; }
    .spec-key { color: var(--muted); }
    .spec-val { font-weight: 700; text-align: right; }
    .spec-val small { display: block; font-weight: 500; color: var(--muted); font-size: 0.72rem; }
    .scope-item { margin-bottom: 0.85rem; font-size: 0.84rem; line-height: 1.55; color: var(--text); }
    .scope-item b { display: block; margin-bottom: 0.1rem; font-size: 0.88rem; }
    .scope-item span { color: var(--muted); }

    @media (max-width: 900px) {
        .hero { padding: 1.6rem 1.4rem; }
        .hero-title { font-size: 2.05rem; }
        .verdict-score { text-align: left; }
        .brow { grid-template-columns: 7rem 1fr 4rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# HELPER TAMPILAN (TABEL, GRAFIK, KARTU ANGKA) — SEMUA MEMAKAI VARIABEL TEMA
# ==============================================================================
def fmt_num(v, decimals: int = 3) -> str:
    """Format angka dengan koma desimal (gaya Indonesia); None/NaN menjadi tanda strip."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    return f"{v:.{decimals}f}".replace(".", ",")


def fmt_feature(v) -> str:
    if isinstance(v, (bool, np.bool_)):
        return "Ya" if v else "Tidak"
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}".replace(",", ".")
    if isinstance(v, (float, np.floating)):
        if float(v).is_integer():
            return f"{int(v):,}".replace(",", ".")
        return f"{float(v):.4f}".rstrip("0").rstrip(".").replace(".", ",")
    return html.escape(str(v))


def eval_table_html(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    text_cols = {"Skenario", "Model"}
    head = "".join(
        f'<th class="{"" if c in text_cols else "num"}">{html.escape(c)}</th>' for c in cols
    )
    rows = []
    for _, r in df.iterrows():
        cls = "hl" if r["Model"] == PRIMARY_MODEL_NAME else ""
        cells = []
        for c in cols:
            v = r[c]
            if c in text_cols:
                cells.append(f"<td>{html.escape(str(v))}</td>")
            else:
                d = 6 if c in ("ROC-AUC", "MCC") else (2 if "dtk" in c else 3)
                cells.append(f'<td class="num">{fmt_num(None if pd.isna(v) else float(v), d)}</td>')
        rows.append(f'<tr class="{cls}">{"".join(cells)}</tr>')
    return _html(
        f'<div class="tbl-wrap"><table class="tbl"><thead><tr>{head}</tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table></div>'
    )


def feature_table_html(feats: dict, max_height: int = 340) -> str:
    rows = "".join(
        f'<tr><td>{html.escape(str(k))}</td><td class="num">{fmt_feature(v)}</td></tr>'
        for k, v in feats.items()
    )
    return _html(
        f'<div class="tbl-wrap" style="max-height:{max_height}px;"><table class="tbl">'
        f'<thead><tr><th>Fitur</th><th class="num">Nilai Terukur</th></tr></thead>'
        f"<tbody>{rows}</tbody></table></div>"
    )


MODEL_COLORS = {
    "XGBoost Tuned": "var(--accent)",
    "Random Forest Tuned": "#6366f1",
    "Decision Tree Tuned": "#f59e0b",
}


def robust_chart_html(df: pd.DataFrame, lo: float = 99.5, hi: float = 100.0) -> str:
    """Grafik batang horizontal; skala dipotong (lo–hi) supaya selisih kecil antar model terlihat."""
    groups = []
    for metric in df.columns:
        rows = []
        for model, val in df[metric].items():
            w = max(0.0, min(100.0, (float(val) - lo) / (hi - lo) * 100))
            color = MODEL_COLORS.get(model, "var(--accent)")
            rows.append(
                f'<div class="brow"><span>{html.escape(model)}</span>'
                f'<div class="btrack"><div class="bfill" style="width:{w:.2f}%;background:{color};"></div></div>'
                f'<span class="bval">{fmt_num(float(val), 3)}</span></div>'
            )
        groups.append(f'<div class="bgroup"><div class="bgroup-title">{html.escape(metric)}</div>{"".join(rows)}</div>')
    note = f'<div class="bnote">Skala batang dipotong pada rentang {lo:.1f}–{hi:.0f}% agar perbedaan kecil antar model terlihat.</div>'
    return _html(f'<div class="bchart">{"".join(groups)}{note}</div>')


def stat_card_html(label: str, value: str, sub: str) -> str:
    return _html(
        f"""
        <div class="stat-card">
            <div class="stat-label">{label}</div>
            <div class="stat-value">{value}</div>
            <div class="stat-sub">{sub}</div>
        </div>
        """
    )


# ==============================================================================
# LOADER MODEL LINTAS VERSI (COLAB -> WINDOWS & STREAMLIT CLOUD PYTHON 3.14)
# ==============================================================================
class XGBFromColabPickle:
    """Membaca langsung 200 pohon & bobot asli dari xgboost_tuned.pkl tanpa C++ runtime."""

    def __init__(self, pkl_path: str):
        xgb_mod = types.ModuleType("xgboost")
        xgb_mod.sklearn = types.ModuleType("xgboost.sklearn")
        xgb_mod.core = types.ModuleType("xgboost.core")

        class _DummyXGB:
            def __setstate__(self, state):
                self.__dict__.update(state)

        class _DummyBooster:
            def __setstate__(self, state):
                self.__dict__.update(state)

        xgb_mod.sklearn.XGBClassifier = _DummyXGB
        xgb_mod.core.Booster = _DummyBooster

        orig = {k: sys.modules.get(k) for k in ("xgboost", "xgboost.sklearn", "xgboost.core")}
        try:
            sys.modules["xgboost"] = xgb_mod
            sys.modules["xgboost.sklearn"] = xgb_mod.sklearn
            sys.modules["xgboost.core"] = xgb_mod.core
            obj = joblib.load(pkl_path)
        finally:
            for k, v in orig.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v

        buf = bytes(obj._Booster.__dict__["handle"])
        parsed, _ = self._parse_ubjson(buf, 0)
        learner = parsed["Model"]["learner"]
        base_score = float(learner["learner_model_param"]["base_score"].strip("[]"))
        self.base_margin = float(np.log(base_score / (1.0 - base_score)))
        self.trees = [
            {
                "left": np.array(t["left_children"], dtype=np.int32),
                "right": np.array(t["right_children"], dtype=np.int32),
                "split_idx": np.array(t["split_indices"], dtype=np.int32),
                "split_cond": np.array(t["split_conditions"], dtype=np.float64),
                "default_left": np.array(t["default_left"], dtype=np.int32),
            }
            for t in learner["gradient_booster"]["model"]["trees"]
        ]

    @classmethod
    def _parse_ubjson(cls, data: bytes, idx: int):
        t = chr(data[idx])
        idx += 1
        if t == "Z":
            return None, idx
        if t == "T":
            return True, idx
        if t == "F":
            return False, idx
        if t == "i":
            return struct.unpack(">b", data[idx:idx + 1])[0], idx + 1
        if t == "U":
            return struct.unpack(">B", data[idx:idx + 1])[0], idx + 1
        if t == "I":
            return struct.unpack(">h", data[idx:idx + 2])[0], idx + 2
        if t == "l":
            return struct.unpack(">i", data[idx:idx + 4])[0], idx + 4
        if t == "L":
            return struct.unpack(">q", data[idx:idx + 8])[0], idx + 8
        if t == "d":
            return struct.unpack(">f", data[idx:idx + 4])[0], idx + 4
        if t == "D":
            return struct.unpack(">d", data[idx:idx + 8])[0], idx + 8
        if t == "S":
            length, idx = cls._parse_ubjson(data, idx)
            return data[idx:idx + length].decode("utf-8"), idx + length
        if t == "[":
            arr = []
            if chr(data[idx]) == "$":
                elem_type = chr(data[idx + 1])
                idx += 3
                count, idx = cls._parse_ubjson(data, idx)
                sizes = {"i": 1, "U": 1, "I": 2, "l": 4, "L": 8, "d": 4, "D": 8}
                fmts = {"i": ">b", "U": ">B", "I": ">h", "l": ">i", "L": ">q", "d": ">f", "D": ">d"}
                sz = sizes[elem_type]
                for _ in range(count):
                    arr.append(struct.unpack(fmts[elem_type], data[idx:idx + sz])[0])
                    idx += sz
                return arr, idx
            if chr(data[idx]) == "#":
                idx += 1
                count, idx = cls._parse_ubjson(data, idx)
                for _ in range(count):
                    val, idx = cls._parse_ubjson(data, idx)
                    arr.append(val)
                return arr, idx
            while chr(data[idx]) != "]":
                val, idx = cls._parse_ubjson(data, idx)
                arr.append(val)
            return arr, idx + 1
        if t == "{":
            obj = {}
            while chr(data[idx]) != "}":
                k_len, idx = cls._parse_ubjson(data, idx)
                k = data[idx:idx + k_len].decode("utf-8")
                idx += k_len
                v, idx = cls._parse_ubjson(data, idx)
                obj[k] = v
            return obj, idx + 1
        raise ValueError(f"Marker UBJSON tidak dikenal: {t}")

    def predict_proba(self, X):
        X_arr = np.asarray(X, dtype=np.float64)
        margins = np.full(X_arr.shape[0], self.base_margin, dtype=np.float64)
        for t in self.trees:
            node = np.zeros(X_arr.shape[0], dtype=np.int32)
            active = t["left"][node] != -1
            while np.any(active):
                idx_act = np.where(active)[0]
                n_act = node[idx_act]
                vals = X_arr[idx_act, t["split_idx"][n_act]]
                go_left = np.where(
                    np.isnan(vals), t["default_left"][n_act] == 1, vals < t["split_cond"][n_act]
                )
                node[idx_act] = np.where(go_left, t["left"][n_act], t["right"][n_act])
                active = t["left"][node] != -1
            margins += t["split_cond"][node]
        p1 = 1.0 / (1.0 + np.exp(-margins))
        return np.column_stack([1.0 - p1, p1])


class _NumpySklearnTree:
    """Membaca struktur array nodes & values dari pickle scikit-learn lintas versi."""

    def __init__(self, *args):
        self.args = args

    def __setstate__(self, state):
        nodes = state["nodes"]
        self.left = nodes["left_child"]
        self.right = nodes["right_child"]
        self.feature = nodes["feature"]
        self.threshold = nodes["threshold"]
        self.missing_go_to_left = (
            nodes["missing_go_to_left"]
            if "missing_go_to_left" in nodes.dtype.names
            else np.ones(len(nodes), dtype=np.uint8)
        )
        vals = state["values"][:, 0, :]
        row_sums = vals.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums == 0, 1.0, row_sums)
        self.proba = vals / row_sums

    def predict(self, X):
        X_arr = np.asarray(X, dtype=np.float64)
        node = np.zeros(X_arr.shape[0], dtype=np.int64)
        active = self.left[node] != -1
        while np.any(active):
            idx = np.where(active)[0]
            n = node[idx]
            vals = X_arr[idx, self.feature[n]]
            go_left = np.where(
                np.isnan(vals),
                self.missing_go_to_left[n] == 1,
                vals <= self.threshold[n],
            )
            node[idx] = np.where(go_left, self.left[n], self.right[n])
            active = self.left[node] != -1
        return self.proba[node]


class SklearnTreeCompatModel:
    """Memuat DecisionTreeClassifier & RandomForestClassifier meski versi scikit-learn berbeda."""

    def __init__(self, pkl_path: str):
        orig_cls = joblib.numpy_pickle.NumpyUnpickler

        class _CompatUnpickler(orig_cls):
            def find_class(self, module, name):
                if module == "sklearn.tree._tree" and name == "Tree":
                    return _NumpySklearnTree
                return super().find_class(module, name)

        joblib.numpy_pickle.NumpyUnpickler = _CompatUnpickler
        try:
            self.est = joblib.load(pkl_path)
        finally:
            joblib.numpy_pickle.NumpyUnpickler = orig_cls

    def predict_proba(self, X):
        if hasattr(self.est, "estimators_"):
            probs = [e.tree_.predict(X) for e in self.est.estimators_]
            return np.mean(probs, axis=0)
        return self.est.tree_.predict(X)


@st.cache_resource
def load_artifacts():
    prep = joblib.load("preprocessing.pkl")
    models = {}

    if os.path.exists("xgboost_tuned.pkl"):
        try:
            models["XGBoost Tuned"] = joblib.load("xgboost_tuned.pkl")
        except Exception:
            models["XGBoost Tuned"] = XGBFromColabPickle("xgboost_tuned.pkl")

    if os.path.exists("random_forest_tuned.pkl"):
        try:
            models["Random Forest Tuned"] = joblib.load("random_forest_tuned.pkl")
        except Exception:
            models["Random Forest Tuned"] = SklearnTreeCompatModel("random_forest_tuned.pkl")

    if os.path.exists("decision_tree_tuned.pkl"):
        try:
            models["Decision Tree Tuned"] = joblib.load("decision_tree_tuned.pkl")
        except Exception:
            models["Decision Tree Tuned"] = SklearnTreeCompatModel("decision_tree_tuned.pkl")

    return prep, models


prep, models = load_artifacts()

# ==============================================================================
# SIDEBAR INFORMASI SISTEM
# ==============================================================================
with st.sidebar:
    st.markdown(
        _html(
            """
            <div class="side-title">Spesifikasi Sistem</div>
            <div class="side-engine">
                <div class="side-engine-label">Mesin Deteksi Aktif</div>
                <div class="side-engine-name">XGBoost Tuned</div>
            </div>
            <div class="spec-row"><span class="spec-key">Akurasi pengujian</span><span class="spec-val">99,998%</span></div>
            <div class="spec-row"><span class="spec-key">Uji ketahanan</span><span class="spec-val">99,94%<small>peringkat #1</small></span></div>
            <div class="spec-row"><span class="spec-key">Skor ROC-AUC</span><span class="spec-val">1,0000</span></div>
            <div class="spec-row"><span class="spec-key">Ambang batas sistem</span><span class="spec-val">50%<small>optimal</small></span></div>
            <div class="spec-row"><span class="spec-key">Basis pelatihan</span><span class="spec-val">235.370 URL</span></div>
            """
        ),
        unsafe_allow_html=True,
    )

    st.write("")
    st.markdown(
        _html(
            """
            <div class="side-title">Cakupan Inspeksi</div>
            <div class="scope-item"><b>Analisis Leksikal URL</b><span>Panjang tautan, entropi karakter, TLD, subdomain, dan pola <i>obfuscation</i>.</span></div>
            <div class="scope-item"><b>Analisis Struktur DOM</b><span>Enkripsi HTTPS, baris kode HTML, komposisi aset web, dan referensi tautan.</span></div>
            """
        ),
        unsafe_allow_html=True,
    )

# ==============================================================================
# TOGGLE TEMA + HERO BANNER
# ==============================================================================
_spacer, col_theme = st.columns([5, 1.3], vertical_alignment="center")
with col_theme:
    st.toggle("Mode gelap", key="dark_mode")

st.markdown(
    _html(
        """
        <div class="hero">
            <div class="hero-pill"><span class="dot"></span>AI Cybersecurity &amp; Machine Learning</div>
            <p class="hero-brand">PhishGuard AI</p>
            <h1 class="hero-title">Deteksi URL Phishing</h1>
            <p class="hero-subtitle">
                Analisis keamanan tautan secara real-time menggunakan inspeksi struktur URL dan elemen halaman web berbasis model XGBoost teroptimasi.
            </p>
        </div>
        """
    ),
    unsafe_allow_html=True,
)

# ==============================================================================
# NAVIGASI TAB UTAMA
# ==============================================================================
tab_scan, tab_perf = st.tabs(["Pemindai & Analisis URL", "Performa & Benchmark Model"])

# ------------------------------------------------------------------------------
# TAB 1: PEMINDAI URL
# ------------------------------------------------------------------------------
with tab_scan:
    with st.form("url_scan_form", border=False):
        col_in, col_btn = st.columns([4.2, 1.1], vertical_alignment="bottom")
        with col_in:
            url = st.text_input(
                "Masukkan Alamat URL Target",
                placeholder="Contoh: https://www.google.com",
            )
        with col_btn:
            scan_clicked = st.form_submit_button("Analisis URL", type="primary", use_container_width=True)

    if scan_clicked:
        if not url.strip():
            st.warning("Silakan masukkan alamat URL terlebih dahulu.")
        else:
            with st.spinner("Memindai struktur URL dan mengevaluasi konten halaman..."):
                X_ready, raw_feats, status_msg = extract_features_from_url(url, prep)

            clean_url = normalize_url(url)
            safe_url = html.escape(clean_url)

            all_preds = {}
            for m_name, m_obj in models.items():
                p_legit = float(m_obj.predict_proba(X_ready)[0, 1])
                p_phish = 1.0 - p_legit
                all_preds[m_name] = {
                    "p_phish": p_phish,
                    "p_legit": p_legit,
                    "is_phish": p_phish >= DEFAULT_THRESHOLD,
                }

            primary = all_preds[PRIMARY_MODEL_NAME]
            p_phish_main = primary["p_phish"]

            risk_width = max(0.0, min(100.0, p_phish_main * 100))
            thr_pos = DEFAULT_THRESHOLD * 100

            meter_html = f"""
                <div class="meter">
                    <div class="meter-track">
                        <div class="meter-fill" style="width:{risk_width:.2f}%;"></div>
                        <div class="meter-tick" style="left:{thr_pos:.0f}%;"></div>
                    </div>
                    <div class="meter-scale">
                        <span>0%</span>
                        <span class="meter-thr" style="left:{thr_pos:.0f}%;">Ambang {DEFAULT_THRESHOLD:.0%}</span>
                        <span>100%</span>
                    </div>
                </div>
            """

            # 1. Kartu Hasil Utama
            if primary["is_phish"]:
                st.markdown(
                    _html(
                        f"""
                        <div class="verdict verdict-phish">
                            <div class="verdict-head">
                                <div class="verdict-main">
                                    <div class="verdict-icon">{ICON_SHIELD_BAD}</div>
                                    <div>
                                        <div class="verdict-label">Peringatan keamanan</div>
                                        <p class="verdict-title">Terindikasi phishing</p>
                                        <p class="verdict-desc">
                                            Target URL: <code>{safe_url}</code><br>
                                            Tautan ini terdeteksi memiliki pola karakteristik situs phishing.
                                        </p>
                                    </div>
                                </div>
                                <div class="verdict-score">
                                    <div class="verdict-score-num">{p_phish_main:.1%}</div>
                                    <div class="verdict-score-cap">skor risiko phishing</div>
                                    <span class="verdict-chip">{html.escape(PRIMARY_MODEL_NAME)}</span>
                                </div>
                            </div>
                            {meter_html}
                        </div>
                        """
                    ),
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    _html(
                        f"""
                        <div class="verdict verdict-safe">
                            <div class="verdict-head">
                                <div class="verdict-main">
                                    <div class="verdict-icon">{ICON_SHIELD_OK}</div>
                                    <div>
                                        <div class="verdict-label">Status aman</div>
                                        <p class="verdict-title">Terindikasi URL sah ({primary['p_legit']:.1%} aman)</p>
                                        <p class="verdict-desc">
                                            Target URL: <code>{safe_url}</code><br>
                                            Tautan ini memiliki tingkat keamanan tinggi dengan risiko phishing minimal ({p_phish_main:.1%}).
                                        </p>
                                    </div>
                                </div>
                                <div class="verdict-score">
                                    <div class="verdict-score-num">{p_phish_main:.1%}</div>
                                    <div class="verdict-score-cap">skor risiko phishing</div>
                                    <span class="verdict-chip">{html.escape(PRIMARY_MODEL_NAME)}</span>
                                </div>
                            </div>
                            {meter_html}
                        </div>
                        """
                    ),
                    unsafe_allow_html=True,
                )

            # 2. Telemetri Keamanan URL & Struktur Halaman
            st.markdown("#### Telemetri Keamanan URL & Struktur Halaman")

            is_https = raw_feats["IsHTTPS"] == 1
            proto_val = "HTTPS / TLS" if is_https else "HTTP (Unsecured)"
            proto_sub = "Koneksi terenkripsi SSL" if is_https else "Tanpa enkripsi SSL"
            proto_color = "var(--safe)" if is_https else "var(--danger)"

            path_depth = int(raw_feats["PathDepth"])
            path_val = "Root Domain" if path_depth == 0 else f"Level {path_depth}"
            path_sub = "Halaman utama situs" if path_depth == 0 else f"{path_depth} sub-direktori URL"

            loc = int(raw_feats["LineOfCode"])
            loc_sub = "Struktur DOM lengkap" if loc >= 100 else "Respons HTML ringkas"

            res_total = int(raw_feats["ResourceCount"])
            res_sub = f"{int(raw_feats['NoOfImage'])} Img · {int(raw_feats['NoOfCSS'])} CSS · {int(raw_feats['NoOfJS'])} JS"

            ext_ref = int(raw_feats["NoOfExternalRef"])
            ref_sub = f"{int(raw_feats['NoOfSelfRef'])} internal · {int(raw_feats['NoOfEmptyRef'])} kosong"

            telemetry_items = [
                ("Enkripsi Koneksi", proto_val, proto_sub, proto_color),
                ("Struktur Path URL", path_val, path_sub, "inherit"),
                ("Dokumen HTML", f"{loc:,} Baris", loc_sub, "inherit"),
                ("Komponen Aset Web", f"{res_total:,} Aset", res_sub, "inherit"),
                ("Tautan Eksternal", f"{ext_ref:,} Tautan", ref_sub, "inherit"),
            ]

            t_cols = st.columns(5)
            for idx, (t_label, t_val, t_sub, t_color) in enumerate(telemetry_items):
                with t_cols[idx]:
                    st.markdown(
                        _html(
                            f"""
                            <div class="telemetry-card">
                                <div class="telemetry-label">{t_label}</div>
                                <div class="telemetry-value" style="color:{t_color};">{t_val}</div>
                                <div class="telemetry-sub">{t_sub}</div>
                            </div>
                            """
                        ),
                        unsafe_allow_html=True,
                    )

            st.write("")

            # 3. Perbandingan 3 Model
            with st.expander("Lihat Perbandingan Prediksi 3 Model (XGBoost, Random Forest, Decision Tree)", expanded=False):
                st.caption("Perbandingan skor seluruh model terlatih pada URL yang sama untuk keperluan evaluasi teknis:")
                m_cols = st.columns(len(all_preds))
                for idx, (m_name, res) in enumerate(all_preds.items()):
                    with m_cols[idx]:
                        active_cls = "model-card model-card-active" if m_name == PRIMARY_MODEL_NAME else "model-card"
                        badge_txt = "Model utama" if m_name == PRIMARY_MODEL_NAME else "Model pembanding"
                        status_html = (
                            f"<span style='color:var(--danger);'>Phishing ({res['p_phish']:.1%})</span>"
                            if res["is_phish"]
                            else f"<span style='color:var(--safe);'>Sah ({res['p_phish']:.1%} risiko)</span>"
                        )
                        bar_color = "var(--danger)" if res["is_phish"] else "var(--safe)"
                        bar_w = max(0.0, min(100.0, res["p_phish"] * 100))
                        st.markdown(
                            _html(
                                f"""
                                <div class="{active_cls}">
                                    <div class="model-role">{badge_txt}</div>
                                    <div class="model-name">{html.escape(m_name)}</div>
                                    <div class="model-status">{status_html}</div>
                                    <div class="mini-meter"><div style="width:{bar_w:.2f}%; background:{bar_color};"></div></div>
                                </div>
                                """
                            ),
                            unsafe_allow_html=True,
                        )

            # 4. Detail Diagnostik & Seluruh Fitur Mentah
            with st.expander("Lihat Detail Ekstraksi Fitur Lengkap & Status Koneksi", expanded=False):
                st.caption(f"Status pengambilan halaman: **{status_msg}**")
                st.markdown(feature_table_html(raw_feats), unsafe_allow_html=True)

# ------------------------------------------------------------------------------
# TAB 2: PERFORMA & BENCHMARK MODEL
# ------------------------------------------------------------------------------
with tab_perf:
    st.markdown(
        _html(
            """
            <div class="winner-box">
                <h4>Model Terbaik &amp; Paling Direkomendasikan: XGBoost Tuned</h4>
                <p>
                    Pada pengujian seluruh fitur (47.074 data uji), ketiga model meraih akurasi mendekati sempurna (<b>99,998% – 100,00%</b>).
                    Namun, pada <b>Uji Ketahanan</b> (saat 3 fitur dominan dataset seperti <code>URLSimilarityIndex</code>, <code>IsHTTPS</code>, dan <code>HasCopyrightInfo</code> dilepas),
                    <b>XGBoost Tuned menempati peringkat #1 tertinggi</b> dengan akurasi <b>99,94%</b>, F1-Score <b>0,9994</b>, dan ROC-AUC <b>0,999998</b>, serta waktu pelatihan <b>21× lebih cepat</b> dibanding Random Forest.
                </p>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    s1, s2, s3, s4 = st.columns(4)
    s1.markdown(stat_card_html("Akurasi Tertinggi (Full)", "100,00%", "Tuned Models"), unsafe_allow_html=True)
    s2.markdown(stat_card_html("Akurasi Uji Ketahanan #1", "99,94%", "XGBoost Tuned"), unsafe_allow_html=True)
    s3.markdown(stat_card_html("Recall Phishing Terbaik", "99,89%", "XGBoost (Uji Ketahanan)"), unsafe_allow_html=True)
    s4.markdown(stat_card_html("Efisiensi Waktu Latih", "5,86 dtk", "XGBoost vs 123,9 dtk RF"), unsafe_allow_html=True)

    st.write("")

    eval_data = pd.DataFrame(
        [
            {"Skenario": "Tuned (Semua Fitur)", "Model": "Decision Tree Tuned", "Accuracy (%)": 100.000, "Precision (%)": 100.000, "Recall Phishing (%)": 100.000, "F1-Score (%)": 100.000, "ROC-AUC": 1.000000, "MCC": 1.000000, "Waktu Latih (dtk)": 1.09},
            {"Skenario": "Tuned (Semua Fitur)", "Model": "Random Forest Tuned", "Accuracy (%)": 100.000, "Precision (%)": 100.000, "Recall Phishing (%)": 100.000, "F1-Score (%)": 100.000, "ROC-AUC": 1.000000, "MCC": 1.000000, "Waktu Latih (dtk)": 123.93},
            {"Skenario": "Tuned (Semua Fitur)", "Model": "XGBoost Tuned", "Accuracy (%)": 99.998, "Precision (%)": 100.000, "Recall Phishing (%)": 99.995, "F1-Score (%)": 99.998, "ROC-AUC": 1.000000, "MCC": 0.999957, "Waktu Latih (dtk)": 5.86},
            {"Skenario": "Uji Ketahanan (Tanpa 3 Fitur Dominan)", "Model": "Decision Tree Tuned", "Accuracy (%)": 99.824, "Precision (%)": 99.732, "Recall Phishing (%)": 99.856, "F1-Score (%)": 99.794, "ROC-AUC": 0.998777, "MCC": 0.996398, "Waktu Latih (dtk)": None},
            {"Skenario": "Uji Ketahanan (Tanpa 3 Fitur Dominan)", "Model": "Random Forest Tuned", "Accuracy (%)": 99.926, "Precision (%)": 99.980, "Recall Phishing (%)": 99.846, "F1-Score (%)": 99.913, "ROC-AUC": 0.999988, "MCC": 0.998481, "Waktu Latih (dtk)": None},
            {"Skenario": "Uji Ketahanan (Tanpa 3 Fitur Dominan)", "Model": "XGBoost Tuned", "Accuracy (%)": 99.945, "Precision (%)": 99.980, "Recall Phishing (%)": 99.891, "F1-Score (%)": 99.935, "ROC-AUC": 0.999998, "MCC": 0.998872, "Waktu Latih (dtk)": None},
        ]
    )

    col_chart, col_summary = st.columns([1.35, 1.0])

    with col_chart:
        st.markdown("#### Perbandingan Skor Uji Ketahanan (%)")
        robust_df = eval_data[eval_data["Skenario"] == "Uji Ketahanan (Tanpa 3 Fitur Dominan)"].set_index("Model")[
            ["Accuracy (%)", "Precision (%)", "Recall Phishing (%)", "F1-Score (%)"]
        ]
        st.bar_chart(robust_df, height=300)

    with col_summary:
        st.markdown("#### Kesimpulan Pemilihan Model")
        st.markdown(
            """
1. **XGBoost Tuned (Peringkat #1):** Paling seimbang antara akurasi, kemampuan menangkap URL phishing (*Recall* tertinggi pada uji ketahanan), dan kecepatan komputasi (**5,86 detik**).
2. **Random Forest Tuned (Peringkat #2):** Sangat stabil terhadap *overfitting* berkat teknik *bagging*, namun membutuhkan waktu pelatihan paling lama (**123,93 detik**).
3. **Decision Tree Tuned (Peringkat #3):** Paling ringan (**1,09 detik**) dan mudah diinterpretasikan, tetapi sedikit lebih sensitif terhadap perubahan pola fitur baru dibandingkan metode *ensemble*.
            """
        )

    st.markdown("#### Tabel Metrik Evaluasi Lengkap (Data Uji: 47.074 URL)")
    st.dataframe(eval_data, use_container_width=True, hide_index=True)
