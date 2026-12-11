"""Interface interativa em Streamlit — Hybrid Music RecSys"""

from __future__ import annotations

import base64
from collections import Counter
from html import escape
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from rapidfuzz import fuzz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler, normalize

from src.audio_features import (
    AUDIO_FEATURE_COLUMNS,
    extract_track_audio_features,
)
from src.external_apis import (
    DEFAULT_ARTIST_COUNTRY_CACHE,
    enrich_dataframe_with_countries,
    search_deezer_track_media,
)
from src.ingestion import (
    DEFAULT_EXPORTIFY_DIR,
    load_exportify_csv,
    normalize_track_text,
)
from src.pipeline import (
    DEFAULT_MASTER_PATH,
    save_parquet_atomic,
)

st.set_page_config(
    page_title="Hybrid Music RecSys — Macintosh System 7",
    page_icon="🖥️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Tokens extraídos diretamente do Classic Macintosh UI Kit (Figma)
MAC_TOKENS = {
    "black": "#000000",
    "white": "#ffffff",
    "grey_1": "#f3f3f3",
    "grey_3": "#dadada",
    "grey_5": "#c0c0c0",
    "grey_6": "#a5a5a5",
    "grey_8": "#777777",
    "accent_1": "#dadaff",
    "accent_2": "#b3b3da",
    "accent_3": "#8787b3",
    "accent_4": "#545487",
    "blueberry": "#0000e7",
    "vibrant_green": "#00cd00",
    "hot_pink": "#ff00b3",
    "tangerine": "#ff8700",
    "lifeguard": "#e70000",
    "lemon": "#ffff99",
}

MAC_CHART_PALETTE = [
    "#545487",  # Accent 4
    "#0000e7",  # Blueberry
    "#ff00b3",  # Hot pink
    "#00cd00",  # Vibrant green
    "#ff8700",  # Tangerine
    "#8787b3",  # Accent 3
    "#e70000",  # Lifeguard
    "#3f3f3f",  # Grey 10
    "#b3b3da",  # Accent 2
]

# Mapeamento ISO-2 (MusicBrainz) -> (ISO-3 Plotly, Nome legível)
ISO2_TO_ISO3: dict[str, tuple[str, str]] = {
    "AR": ("ARG", "Argentina"),
    "AT": ("AUT", "Austria"),
    "AU": ("AUS", "Australia"),
    "BE": ("BEL", "Belgium"),
    "BR": ("BRA", "Brazil"),
    "CA": ("CAN", "Canada"),
    "CH": ("CHE", "Switzerland"),
    "CL": ("CHL", "Chile"),
    "CN": ("CHN", "China"),
    "CO": ("COL", "Colombia"),
    "CU": ("CUB", "Cuba"),
    "CZ": ("CZE", "Czechia"),
    "DE": ("DEU", "Germany"),
    "DK": ("DNK", "Denmark"),
    "DO": ("DOM", "Dominican Republic"),
    "EC": ("ECU", "Ecuador"),
    "EG": ("EGY", "Egypt"),
    "ES": ("ESP", "Spain"),
    "FI": ("FIN", "Finland"),
    "FR": ("FRA", "France"),
    "GB": ("GBR", "United Kingdom"),
    "GR": ("GRC", "Greece"),
    "HK": ("HKG", "Hong Kong"),
    "HR": ("HRV", "Croatia"),
    "HU": ("HUN", "Hungary"),
    "ID": ("IDN", "Indonesia"),
    "IE": ("IRL", "Ireland"),
    "IL": ("ISR", "Israel"),
    "IN": ("IND", "India"),
    "IS": ("ISL", "Iceland"),
    "IT": ("ITA", "Italy"),
    "JM": ("JAM", "Jamaica"),
    "JP": ("JPN", "Japan"),
    "KR": ("KOR", "South Korea"),
    "LB": ("LBN", "Lebanon"),
    "LT": ("LTU", "Lithuania"),
    "LV": ("LVA", "Latvia"),
    "MA": ("MAR", "Morocco"),
    "MX": ("MEX", "Mexico"),
    "MY": ("MYS", "Malaysia"),
    "NG": ("NGA", "Nigeria"),
    "NL": ("NLD", "Netherlands"),
    "NO": ("NOR", "Norway"),
    "NZ": ("NZL", "New Zealand"),
    "PE": ("PER", "Peru"),
    "PH": ("PHL", "Philippines"),
    "PL": ("POL", "Poland"),
    "PR": ("PRI", "Puerto Rico"),
    "PT": ("PRT", "Portugal"),
    "RO": ("ROU", "Romania"),
    "RS": ("SRB", "Serbia"),
    "RU": ("RUS", "Russia"),
    "SE": ("SWE", "Sweden"),
    "SG": ("SGP", "Singapore"),
    "TH": ("THA", "Thailand"),
    "TR": ("TUR", "Turkey"),
    "TW": ("TWN", "Taiwan"),
    "UA": ("UKR", "Ukraine"),
    "US": ("USA", "United States"),
    "UY": ("URY", "Uruguay"),
    "VE": ("VEN", "Venezuela"),
    "ZA": ("ZAF", "South Africa"),
}

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=Pixelify+Sans:wght@400;500;600;700&display=swap');

    :root {
        --mac-black: #000000;
        --mac-white: #ffffff;
        --mac-grey-1: #f3f3f3;
        --mac-grey-2: #e7e7e7;
        --mac-grey-3: #dadada;
        --mac-grey-6: #a5a5a5;
        --mac-grey-8: #777777;
        --mac-accent-1: #dadaff;
        --mac-accent-2: #b3b3da;
        --mac-accent-3: #8787b3;
        --mac-accent-4: #545487;
        --mac-sticky-bg: #ffff99;
        --mac-sticky-border: #d4a600;
        --mac-font-display: 'Pixelify Sans', 'Chicago', monospace;
        --mac-font-mono: 'IBM Plex Mono', 'Monaco', monospace;
    }

    /* Desktop 8-bit Classic Macintosh (padrão quadriculado turquesa do kit) */
    [data-testid="stAppViewContainer"] {
        background-color: #5ea5a5;
        background-image:
            linear-gradient(90deg, rgba(0, 0, 0, 0.14) 1px, transparent 1px),
            linear-gradient(rgba(0, 0, 0, 0.14) 1px, transparent 1px),
            linear-gradient(90deg, rgba(255, 255, 255, 0.14) 1px, transparent 1px),
            linear-gradient(rgba(255, 255, 255, 0.14) 1px, transparent 1px);
        background-size: 8px 8px;
        background-position: 0 0, 0 0, 1px 1px, 1px 1px;
        font-family: var(--mac-font-mono) !important;
        color: var(--mac-black);
    }

    [data-testid="stAppViewContainer"] p,
    [data-testid="stAppViewContainer"] li,
    [data-testid="stAppViewContainer"] input,
    [data-testid="stAppViewContainer"] textarea,
    [data-testid="stAppViewContainer"] [data-baseweb="select"],
    [data-testid="stAppViewContainer"] [data-baseweb="select"] span,
    [data-testid="stAppViewContainer"] [data-baseweb="select"] div {
        font-family: var(--mac-font-mono) !important;
    }

    /* Header padrão do Streamlit transparente */
    [data-testid="stHeader"] {
        background: transparent !important;
    }

    /* Janela principal dentro do Desktop */
    .block-container {
        background: var(--mac-white);
        border: 1px solid var(--mac-black);
        box-shadow: 2px 2px 0px var(--mac-black);
        padding: 0 1.4rem 1.8rem 1.4rem !important;
        margin-top: 1rem !important;
        margin-bottom: 2rem !important;
        max-width: 1220px !important;
    }

    /* Barra de Menu System 7 no topo da janela (sempre visível com os 3 ícones 8-bit do Figma) */
    .mac-menubar {
        height: 28px;
        background: var(--mac-white);
        border-bottom: 1px solid var(--mac-black);
        margin: 0 -1.4rem 0 -1.4rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 0 10px;
        font-family: var(--mac-font-display) !important;
        font-size: 16px;
        color: var(--mac-black);
        user-select: none;
    }
    .mac-menubar-left {
        display: flex;
        align-items: center;
        gap: 14px;
    }
    .mac-menubar-item {
        padding: 1px 7px;
        font-family: var(--mac-font-display) !important;
        display: inline-flex;
        align-items: center;
    }
    .mac-menubar-item.active {
        background: var(--mac-black);
        color: var(--mac-white);
    }
    .mac-menubar-right {
        font-family: var(--mac-font-mono) !important;
        font-size: 12px;
        display: flex;
        align-items: center;
        gap: 10px;
    }
    .mac-icon-slot {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 18px;
        height: 18px;
    }

    /* Title Bar clássica com 6 listras horizontais + Close Box + Zoom Box */
    .mac-titlebar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        height: 24px;
        background: var(--mac-white);
        border-bottom: 1px solid var(--mac-black);
        margin: 0 -1.4rem 0 -1.4rem;
        padding: 0 8px;
        position: relative;
    }
    .mac-titlebar-stripes {
        position: absolute;
        left: 26px;
        right: 26px;
        top: 5px;
        bottom: 5px;
        background-image: repeating-linear-gradient(
            to bottom,
            var(--mac-black) 0px,
            var(--mac-black) 1px,
            var(--mac-white) 1px,
            var(--mac-white) 2px
        );
        z-index: 1;
    }
    .mac-titlebar-box {
        width: 13px;
        height: 13px;
        background: var(--mac-accent-1);
        border: 1px solid var(--mac-black);
        box-shadow: inset 1px 1px 0 var(--mac-white), inset -1px -1px 0 var(--mac-accent-3);
        z-index: 2;
        flex-shrink: 0;
    }
    .mac-titlebar-text {
        background: var(--mac-white);
        padding: 0 10px;
        font-family: var(--mac-font-display) !important;
        font-size: 16px;
        font-weight: 700;
        color: var(--mac-black);
        z-index: 2;
        letter-spacing: 0.3px;
    }

    /* Info bar estilo Finder (3 colunas + linha dupla na base) */
    .mac-infobar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin: 0 -1.4rem 1rem -1.4rem;
        padding: 4px 12px 5px 12px;
        background: var(--mac-white);
        border-bottom: 3px double var(--mac-black);
        font-family: var(--mac-font-mono) !important;
        font-size: 12px;
        color: var(--mac-black);
    }

    /* Sidebar como uma paleta flutuante System 7 */
    [data-testid="stSidebar"] {
        background: var(--mac-grey-1) !important;
        border-right: 1px solid var(--mac-black) !important;
    }
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] label p {
        font-family: var(--mac-font-display) !important;
        color: var(--mac-black) !important;
    }

    /* Títulos, Headings e Labels de widgets */
    h1, h2, h3, h4, h5, h6,
    [data-testid="stWidgetLabel"],
    [data-testid="stWidgetLabel"] p,
    [data-testid="stWidgetLabel"] label {
        font-family: var(--mac-font-display) !important;
        color: var(--mac-black) !important;
        letter-spacing: 0.2px;
    }

    /* Tabs estilo controles Macintosh (inclui <p> e <span> internos!) */
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        border-bottom: 1px solid var(--mac-black);
        padding-bottom: 0;
        background: var(--mac-white);
    }
    .stTabs [data-baseweb="tab"],
    .stTabs [data-baseweb="tab"] p,
    .stTabs [data-baseweb="tab"] span,
    .stTabs [data-baseweb="tab"] div {
        font-family: var(--mac-font-display) !important;
        font-size: 16px !important;
        font-weight: 600 !important;
    }
    .stTabs [data-baseweb="tab"] {
        color: var(--mac-black) !important;
        background: var(--mac-white) !important;
        border: 1px solid var(--mac-black) !important;
        border-bottom: none !important;
        border-radius: 4px 4px 0 0 !important;
        padding: 6px 14px !important;
        margin-bottom: -1px !important;
    }
    .stTabs [aria-selected="true"],
    .stTabs [aria-selected="true"] p,
    .stTabs [aria-selected="true"] span,
    .stTabs [aria-selected="true"] div {
        background: var(--mac-black) !important;
        color: var(--mac-white) !important;
    }
    .stTabs [data-baseweb="tab-highlight"] {
        display: none !important;
    }

    /* Botões clássicos HIG 1992 (Push Button + Default Ring para primary) */
    .stButton > button,
    .stButton > button p,
    .stButton > button span {
        font-family: var(--mac-font-display) !important;
        font-size: 15px !important;
    }
    .stButton > button {
        color: var(--mac-black) !important;
        background: var(--mac-white) !important;
        border: 1px solid var(--mac-black) !important;
        border-radius: 5px !important;
        box-shadow: 1px 1px 0px var(--mac-black) !important;
        padding: 4px 14px !important;
        transition: none !important;
    }
    .stButton > button:hover,
    .stButton > button:hover p,
    .stButton > button:hover span {
        background: var(--mac-black) !important;
        color: var(--mac-white) !important;
    }
    .stButton > button[kind="primary"] {
        box-shadow: 0 0 0 2px var(--mac-white), 0 0 0 4px var(--mac-black) !important;
        margin: 4px 0 !important;
    }

    /* Inputs e Selectboxes com borda preta 1px e sombra seca */
    [data-baseweb="input"] > div,
    [data-baseweb="select"] > div {
        border: 1px solid var(--mac-black) !important;
        border-radius: 0px !important;
        background: var(--mac-white) !important;
        box-shadow: 1px 1px 0px var(--mac-black) !important;
        color: var(--mac-black) !important;
    }

    /* Containers / Fieldsets */
    [data-testid="stVerticalBlockBorderWrapper"] {
        border: 1px solid var(--mac-black) !important;
        border-radius: 0px !important;
        background: var(--mac-white) !important;
        box-shadow: 2px 2px 0px var(--mac-black) !important;
    }

    /* Métricas como mini-caixas do Finder */
    [data-testid="stMetric"] {
        background: var(--mac-grey-1);
        border: 1px solid var(--mac-black);
        box-shadow: 1px 1px 0px var(--mac-black);
        padding: 8px 12px;
    }
    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] p {
        font-family: var(--mac-font-display) !important;
        color: var(--mac-black) !important;
        font-size: 14px !important;
    }
    [data-testid="stMetricValue"],
    [data-testid="stMetricValue"] div {
        font-family: var(--mac-font-mono) !important;
        color: var(--mac-black) !important;
    }

    /* Badges & Sticky Notes */
    .tag-pill {
        display: inline-block;
        padding: 2px 8px;
        margin: 2px 4px 2px 0;
        border-radius: 0px;
        font-family: var(--mac-font-mono) !important;
        font-size: 0.78rem;
        color: var(--mac-black);
        background: var(--mac-accent-1);
        border: 1px solid var(--mac-black);
        box-shadow: 1px 1px 0px var(--mac-black);
    }
    .tag-pill-common {
        display: inline-block;
        padding: 2px 8px;
        margin: 2px 4px 2px 0;
        border-radius: 0px;
        font-family: var(--mac-font-mono) !important;
        font-size: 0.78rem;
        font-weight: 600;
        color: var(--mac-black);
        background: var(--mac-sticky-bg);
        border: 1px solid var(--mac-black);
        box-shadow: 1px 1px 0px var(--mac-black);
    }
    .source-pill {
        display: inline-block;
        padding: 2px 8px;
        margin: 2px 4px 2px 0;
        border-radius: 0px;
        font-family: var(--mac-font-display) !important;
        font-size: 0.85rem;
        color: var(--mac-white);
        background: var(--mac-black);
        border: 1px solid var(--mac-black);
    }

    /* Capa do álbum com moldura 1px + sombra pixelada */
    .cover-wrap {
        display: flex;
        justify-content: center;
        align-items: center;
        padding: 6px 0 10px 0;
    }
    .cover-wrap img {
        border: 2px solid var(--mac-black);
        box-shadow: 3px 3px 0px var(--mac-black);
        max-width: 248px;
        width: 100%;
        background: var(--mac-white);
    }
    .cover-placeholder {
        width: 220px;
        height: 220px;
        border: 2px solid var(--mac-black);
        box-shadow: 3px 3px 0px var(--mac-black);
        background: repeating-linear-gradient(
            45deg,
            var(--mac-grey-1),
            var(--mac-grey-1) 6px,
            var(--mac-grey-3) 6px,
            var(--mac-grey-3) 12px
        );
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-items: center;
        color: var(--mac-black);
        font-size: 2.6rem;
        margin: 6px auto 10px auto;
    }

    /* Card de faixa similar estilo Mini Window System 7 */
    .sim-card {
        padding: 0;
        border: 1px solid var(--mac-black);
        box-shadow: 2px 2px 0px var(--mac-black);
        background: var(--mac-white);
        min-height: 128px;
    }
    .sim-card-header {
        background: var(--mac-accent-1);
        border-bottom: 1px solid var(--mac-black);
        padding: 3px 8px;
        font-family: var(--mac-font-mono) !important;
        font-size: 0.74rem;
        font-weight: 600;
        color: var(--mac-black);
        display: flex;
        justify-content: space-between;
    }
    .sim-card-body {
        padding: 8px 10px;
    }

    /* Sticky note amarela clássica (do kit Misc. -> Sticky) */
    .mac-sticky {
        background: var(--mac-sticky-bg);
        border: 1px solid var(--mac-sticky-border);
        box-shadow: 2px 2px 0px rgba(0, 0, 0, 0.35);
        padding: 0;
        margin-top: 8px;
    }
    .mac-sticky-bar {
        height: 10px;
        background: #f5d800;
        border-bottom: 1px solid var(--mac-sticky-border);
    }
    .mac-sticky-content {
        padding: 8px 10px;
        font-family: var(--mac-font-mono) !important;
        font-size: 0.82rem;
        color: var(--mac-black);
    }

    /* Sub-janela interna */
    .mac-subwindow-bar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        height: 20px;
        background: var(--mac-white);
        border-bottom: 1px solid var(--mac-black);
        margin: -1rem -1rem 0.8rem -1rem;
        padding: 0 8px;
        position: relative;
    }
    .mac-subwindow-stripes {
        position: absolute;
        left: 22px;
        right: 22px;
        top: 4px;
        bottom: 4px;
        background-image: repeating-linear-gradient(
            to bottom,
            var(--mac-black) 0px,
            var(--mac-black) 1px,
            var(--mac-white) 1px,
            var(--mac-white) 2px
        );
    }
    .mac-subwindow-title {
        background: var(--mac-white);
        padding: 0 8px;
        font-family: var(--mac-font-display) !important;
        font-size: 14px;
        font-weight: 700;
        z-index: 2;
        margin: 0 auto;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _format_duration(seconds: Any) -> str:
    if seconds is None or pd.isna(seconds):
        return "—"
    total = int(round(float(seconds)))
    mins, secs = divmod(total, 60)
    return f"{mins}:{secs:02d}"


def _render_pills(items: list[str], css_class: str) -> str:
    if not items:
        return "<span style='color:#777777; font-size:0.82rem;'>Nenhum</span>"
    return "".join(f"<span class='{css_class}'>{escape(item)}</span>" for item in items)


def _extract_tags_list(row: pd.Series) -> list[str]:
    raw_tags = str(row.get("tags") or "").strip()
    tags = [t.strip() for t in raw_tags.split(",") if t.strip()]
    if not tags and pd.notna(row.get("genre")) and str(row.get("genre")).strip():
        tags = [str(row.get("genre")).strip().lower()]
    return tags


def _svg_data_uri(svg_path: Path) -> str:
    if not svg_path.exists():
        return ""
    encoded = base64.b64encode(svg_path.read_bytes()).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"


def _render_mac_window_chrome(title: str, total_tracks: int, audio_count: int, tagged_count: int) -> None:
    icons_dir = Path("assets/icons")
    apple_uri = _svg_data_uri(icons_dir / "apple_8bit.svg")
    help_uri = _svg_data_uri(icons_dir / "help_8bit.svg")
    finder_uri = _svg_data_uri(icons_dir / "finder_8bit.svg")

    apple_img = (
        f"<img src='{apple_uri}' width='16' height='16' alt='Mac' style='display:block;' />"
        if apple_uri
        else "<b>■</b>"
    )
    help_img = (
        f"<img src='{help_uri}' width='16' height='16' alt='Help' style='display:block;' />"
        if help_uri
        else ""
    )
    finder_img = (
        f"<img src='{finder_uri}' width='12' height='15' alt='Finder' style='display:block;' />"
        if finder_uri
        else ""
    )

    st.markdown(
        f"""
        <div class="mac-menubar">
            <div class="mac-menubar-left">
                <span class="mac-menubar-item"><span class="mac-icon-slot">{apple_img}</span></span>
                <span class="mac-menubar-item active">Music RecSys</span>
                <span class="mac-menubar-item">File</span>
                <span class="mac-menubar-item">Edit</span>
                <span class="mac-menubar-item">View</span>
                <span class="mac-menubar-item">Special</span>
            </div>
            <div class="mac-menubar-right">
                <span>System 7.1 • HIG 1992</span>
                <span class="mac-icon-slot" title="Ajuda">{help_img}</span>
                <span class="mac-icon-slot" title="Finder">{finder_img}</span>
            </div>
        </div>
        <div class="mac-titlebar">
            <div class="mac-titlebar-box"></div>
            <div class="mac-titlebar-stripes"></div>
            <div class="mac-titlebar-text">{escape(title)}</div>
            <div class="mac-titlebar-box"></div>
        </div>
        <div class="mac-infobar">
            <span>{total_tracks:,} items</span>
            <span>{audio_count} com análise de áudio</span>
            <span>{tagged_count} com tags</span>
        </div>
        """.replace(",", "."),
        unsafe_allow_html=True,
    )


def _render_subwindow_bar(title: str) -> None:
    st.markdown(
        f"""
        <div class="mac-subwindow-bar">
            <div class="mac-titlebar-box" style="width:10px; height:10px;"></div>
            <div class="mac-subwindow-stripes"></div>
            <div class="mac-subwindow-title">{escape(title)}</div>
            <div class="mac-titlebar-box" style="width:10px; height:10px;"></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _apply_mac_plotly_style(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        paper_bgcolor=MAC_TOKENS["white"],
        plot_bgcolor=MAC_TOKENS["white"],
        font=dict(family="IBM Plex Mono, Geneva, monospace", color=MAC_TOKENS["black"], size=12),
        title_font=dict(family="Pixelify Sans, monospace", color=MAC_TOKENS["black"], size=16),
        height=height,
        margin=dict(l=14, r=14, t=42, b=14),
    )
    fig.update_xaxes(showline=True, linewidth=1, linecolor=MAC_TOKENS["black"], gridcolor=MAC_TOKENS["grey_3"])
    fig.update_yaxes(showline=True, linewidth=1, linecolor=MAC_TOKENS["black"], gridcolor=MAC_TOKENS["grey_3"])
    return fig


@st.cache_data(show_spinner=False)
def load_library_data(master_path: str = str(DEFAULT_MASTER_PATH)) -> pd.DataFrame:
    path = Path(master_path)
    if not path.exists():
        fallback = Path("data/processed/unified_library.parquet")
        if fallback.exists():
            path = fallback
        else:
            return pd.DataFrame()
    return pd.read_parquet(path)


@st.cache_data(show_spinner=False)
def load_exportify_playlists(
    exportify_dir: str = str(DEFAULT_EXPORTIFY_DIR),
) -> dict[str, pd.DataFrame]:
    root = Path(exportify_dir)
    if not root.exists() or not root.is_dir():
        return {}

    playlists: dict[str, pd.DataFrame] = {}
    for csv_file in sorted(root.rglob("*.csv")):
        std_df = load_exportify_csv(csv_file)
        if std_df.empty:
            continue

        try:
            raw = pd.read_csv(csv_file, encoding="utf-8-sig")
            lower_map = {c.strip().lower(): c for c in raw.columns}
            cover_col = lower_map.get("url da imagem do álbum") or lower_map.get("album image url")
            preview_col = lower_map.get("url de prévia da faixa") or lower_map.get("track preview url")
            pop_col = lower_map.get("popularidade") or lower_map.get("popularity")

            std_df["cover_url"] = raw[cover_col].values if (cover_col and len(raw) == len(std_df)) else None
            std_df["exportify_preview_url"] = (
                raw[preview_col].values if (preview_col and len(raw) == len(std_df)) else None
            )
            std_df["popularity"] = (
                pd.to_numeric(raw[pop_col], errors="coerce").values
                if (pop_col and len(raw) == len(std_df))
                else None
            )
        except Exception:
            std_df["cover_url"] = None
            std_df["exportify_preview_url"] = None
            std_df["popularity"] = None

        playlists[csv_file.stem] = std_df

    return playlists


@st.cache_data(show_spinner=False, ttl=3600)
def fetch_deezer_media_cached(artist: str, title: str) -> dict[str, str | None]:
    return search_deezer_track_media(artist=artist, title=title)


@st.cache_data(show_spinner=False)
def compute_hybrid_similarity(
    audio_df: pd.DataFrame,
    audio_weight: float = 0.7,
) -> tuple[list[str], np.ndarray]:
    """Calcula matriz de similaridade de cosseno combinando 32 features acústicas + tags TF-IDF"""
    if audio_df.empty or len(audio_df) < 2:
        return [], np.empty((0, 0))

    avail_cols = [c for c in AUDIO_FEATURE_COLUMNS if c in audio_df.columns]
    if not avail_cols:
        return [], np.empty((0, 0))

    work = audio_df.reset_index(drop=True)
    audio_mat = work[avail_cols].copy()
    audio_mat = audio_mat.fillna(audio_mat.median(numeric_only=True)).fillna(0.0)

    scaled_audio = StandardScaler().fit_transform(audio_mat.to_numpy(dtype=np.float64))
    norm_audio = normalize(scaled_audio, norm="l2")

    tag_texts = (
        work["tags"].fillna("").astype(str).tolist()
        if "tags" in work.columns
        else [""] * len(work)
    )
    has_any_tags = any(t.strip() for t in tag_texts)

    if has_any_tags:
        tfidf = TfidfVectorizer(token_pattern=r"[^,]+", lowercase=True)
        tag_mat = tfidf.fit_transform([t.replace(", ", ",") for t in tag_texts]).toarray()
        norm_tags = normalize(tag_mat, norm="l2")
        combined = np.hstack(
            [np.sqrt(audio_weight) * norm_audio, np.sqrt(1.0 - audio_weight) * norm_tags]
        )
    else:
        combined = norm_audio

    sim_matrix = cosine_similarity(combined)
    track_ids = work["track_id"].astype(str).tolist()
    return track_ids, sim_matrix


def get_top_similar_tracks(
    track_id: str,
    audio_df: pd.DataFrame,
    top_k: int = 5,
) -> pd.DataFrame:
    """Retorna as Top-K músicas mais similares na própria biblioteca (por áudio + tags), sem duplicatas"""
    track_ids, sim_matrix = compute_hybrid_similarity(audio_df)
    if not track_ids or track_id not in track_ids:
        return pd.DataFrame()

    work = audio_df.reset_index(drop=True)
    idx = track_ids.index(track_id)
    scores = sim_matrix[idx].copy()
    scores[idx] = -1.0

    seed_artist = normalize_track_text(work.iloc[idx].get("artist"))
    seed_title = normalize_track_text(work.iloc[idx].get("title"))
    seen_pairs: list[tuple[str, str]] = [(seed_artist, seed_title)]

    picked_indices: list[int] = []
    for cand_idx in np.argsort(scores)[::-1]:
        if scores[cand_idx] < 0:
            break
        c_artist = normalize_track_text(work.iloc[cand_idx].get("artist"))
        c_title = normalize_track_text(work.iloc[cand_idx].get("title"))

        is_dup = False
        for s_artist, s_title in seen_pairs:
            if c_artist == s_artist and c_title and s_title:
                if c_title == s_title or (
                    min(len(c_title), len(s_title)) >= 5
                    and fuzz.token_sort_ratio(c_title, s_title) >= 80.0
                ):
                    is_dup = True
                    break
        if is_dup:
            continue

        seen_pairs.append((c_artist, c_title))
        picked_indices.append(int(cand_idx))
        if len(picked_indices) >= top_k:
            break

    result = work.iloc[picked_indices].copy()
    result["similarity_pct"] = [round(max(0.0, float(scores[i])) * 100.0, 1) for i in picked_indices]
    return result


def get_pair_similarity(track_id_a: str, track_id_b: str, audio_df: pd.DataFrame) -> float | None:
    track_ids, sim_matrix = compute_hybrid_similarity(audio_df)
    if not track_ids or track_id_a not in track_ids or track_id_b not in track_ids:
        return None
    i = track_ids.index(track_id_a)
    j = track_ids.index(track_id_b)
    return round(max(0.0, float(sim_matrix[i, j])) * 100.0, 1)


def analyze_single_track_and_persist(
    row: pd.Series,
    master_path: Path = DEFAULT_MASTER_PATH,
) -> bool:
    """Extrai os 32 descritores acústicos de uma faixa sob demanda e salva no Parquet master"""
    if not master_path.exists():
        return False

    file_path = row.get("file_path")
    duration = row.get("duration")
    features = extract_track_audio_features(
        file_path=None if pd.isna(file_path) else str(file_path),
        artist=None if pd.isna(row.get("artist")) else str(row.get("artist")),
        title=None if pd.isna(row.get("title")) else str(row.get("title")),
        duration=None if pd.isna(duration) else float(duration),
        use_deezer_fallback=True,
    )
    if features is None:
        return False

    master_df = pd.read_parquet(master_path)
    tid = str(row.get("track_id") or "")
    matches = master_df.index[master_df["track_id"].astype(str) == tid].tolist()
    if not matches:
        return False

    target_idx = matches[0]
    for key, val in features.items():
        if key not in master_df.columns:
            master_df[key] = None
        master_df.at[target_idx, key] = val

    # Preenche duração via Deezer caso estivesse ausente (ex: faixa vinda só de scrobbles)
    if pd.isna(master_df.at[target_idx, "duration"]):
        media = search_deezer_track_media(
            artist=None if pd.isna(row.get("artist")) else str(row.get("artist")),
            title=None if pd.isna(row.get("title")) else str(row.get("title")),
        )
        if media.get("duration"):
            master_df.at[target_idx, "duration"] = float(media["duration"])

    save_parquet_atomic(master_df, master_path)
    load_library_data.clear()
    compute_hybrid_similarity.clear()
    return True


def _radar_axes_values(rows: list[pd.Series], audio_df: pd.DataFrame) -> tuple[list[str], list[list[float]]]:
    metrics = [
        ("bpm", "BPM"),
        ("rms_mean", "Energia"),
        ("spectral_centroid_mean", "Brilho"),
        ("zcr_mean", "ZCR"),
        ("rms_std", "Dinâmica"),
    ]
    labels: list[str] = []
    series_vals: list[list[float]] = [[] for _ in rows]

    for col, label in metrics:
        if col not in audio_df.columns:
            continue
        series = audio_df[col].dropna()
        if series.empty:
            continue
        p5 = float(np.percentile(series, 5))
        p95 = float(np.percentile(series, 95))
        span = max(p95 - p5, 1e-6)

        labels.append(label)
        for r_idx, row in enumerate(rows):
            raw_v = float(row[col]) if pd.notna(row.get(col)) else float(series.mean())
            series_vals[r_idx].append(float(np.clip((raw_v - p5) / span, 0.0, 1.0) * 100.0))

    if labels:
        labels.append(labels[0])
        for vals in series_vals:
            vals.append(vals[0])

    return labels, series_vals


def build_acoustic_radar(track_row: pd.Series, audio_df: pd.DataFrame) -> go.Figure:
    """Radar estilo System 7 (paleta Periwinkle/Preto) comparando faixa com a média da biblioteca"""
    avg_row = pd.Series(
        {
            c: audio_df[c].mean()
            for c in ["bpm", "rms_mean", "spectral_centroid_mean", "zcr_mean", "rms_std"]
            if c in audio_df.columns
        }
    )
    labels, [avg_vals, track_vals] = _radar_axes_values([avg_row, track_row], audio_df)

    fig = go.Figure()
    fig.add_trace(
        go.Scatterpolar(
            r=avg_vals,
            theta=labels,
            fill="toself",
            name="Média Biblioteca",
            line=dict(color=MAC_TOKENS["grey_8"], width=1.5, dash="dot"),
            fillcolor="rgba(165, 165, 165, 0.18)",
        )
    )
    fig.add_trace(
        go.Scatterpolar(
            r=track_vals,
            theta=labels,
            fill="toself",
            name="Faixa Selecionada",
            line=dict(color=MAC_TOKENS["accent_4"], width=2.2),
            fillcolor="rgba(135, 135, 179, 0.35)",
        )
    )
    fig.update_layout(
        polar=dict(
            bgcolor=MAC_TOKENS["white"],
            radialaxis=dict(visible=True, range=[0, 100], showticklabels=False, gridcolor=MAC_TOKENS["grey_3"], linecolor=MAC_TOKENS["black"]),
            angularaxis=dict(gridcolor=MAC_TOKENS["grey_3"], linecolor=MAC_TOKENS["black"]),
        ),
        font=dict(family="IBM Plex Mono, monospace", color=MAC_TOKENS["black"], size=11),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.22, xanchor="center", x=0.5),
        margin=dict(l=28, r=28, t=18, b=36),
        height=295,
        paper_bgcolor=MAC_TOKENS["white"],
    )
    return fig


def build_comparison_radar(row_a: pd.Series, row_b: pd.Series, audio_df: pd.DataFrame) -> go.Figure:
    """Radar sobreposto comparando Faixa A vs. Faixa B na paleta 8-bit Macintosh."""
    labels, [vals_a, vals_b] = _radar_axes_values([row_a, row_b], audio_df)
    name_a = f"{row_a.get('artist', '')} — {row_a.get('title', '')}"
    name_b = f"{row_b.get('artist', '')} — {row_b.get('title', '')}"

    fig = go.Figure()
    fig.add_trace(
        go.Scatterpolar(
            r=vals_a,
            theta=labels,
            fill="toself",
            name=name_a,
            line=dict(color=MAC_TOKENS["accent_4"], width=2.4),
            fillcolor="rgba(84, 84, 135, 0.28)",
        )
    )
    fig.add_trace(
        go.Scatterpolar(
            r=vals_b,
            theta=labels,
            fill="toself",
            name=name_b,
            line=dict(color=MAC_TOKENS["hot_pink"], width=2.4),
            fillcolor="rgba(255, 0, 179, 0.16)",
        )
    )
    fig.update_layout(
        polar=dict(
            bgcolor=MAC_TOKENS["white"],
            radialaxis=dict(visible=True, range=[0, 100], showticklabels=False, gridcolor=MAC_TOKENS["grey_3"], linecolor=MAC_TOKENS["black"]),
            angularaxis=dict(gridcolor=MAC_TOKENS["grey_3"], linecolor=MAC_TOKENS["black"]),
        ),
        font=dict(family="IBM Plex Mono, monospace", color=MAC_TOKENS["black"], size=11),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.22, xanchor="center", x=0.5),
        margin=dict(l=28, r=28, t=18, b=42),
        height=350,
        paper_bgcolor=MAC_TOKENS["white"],
    )
    return fig


def render_track_spotlight(
    row: pd.Series,
    audio_df: pd.DataFrame,
    *,
    cover_hint: str | None = None,
    preview_hint: str | None = None,
    key_prefix: str = "lib",
    show_similar: bool = True,
) -> None:
    """Janela de detalhe da música no estilo Classic Macintosh com capa central, radar e Top 5 similares"""
    artist = str(row.get("artist") or "Artista desconhecido")
    title = str(row.get("title") or "Sem título")
    album = str(row.get("album") or "—")
    year = int(row["year"]) if pd.notna(row.get("year")) else "—"
    playcount = int(row["playcount"]) if pd.notna(row.get("playcount")) else 1
    duration_str = _format_duration(row.get("duration"))
    tid = str(row.get("track_id") or "")

    sources = [s.strip() for s in str(row.get("source") or "").split(",") if s.strip()]
    tags = _extract_tags_list(row)

    cover_url = cover_hint if cover_hint and pd.notna(cover_hint) else None
    preview_url = (
        str(row.get("preview_url"))
        if pd.notna(row.get("preview_url")) and str(row.get("preview_url")).strip()
        else (preview_hint if preview_hint and pd.notna(preview_hint) else None)
    )

    if not cover_url or not preview_url or duration_str == "—":
        media = fetch_deezer_media_cached(artist, title)
        cover_url = cover_url or media.get("cover_url")
        preview_url = preview_url or media.get("preview_url")
        if duration_str == "—" and media.get("duration"):
            duration_str = _format_duration(media["duration"])
        if album == "—" and media.get("album_title"):
            album = str(media["album_title"])

    with st.container(border=True):
        _render_subwindow_bar(f"Track Inspector — {title}")
        col_meta, col_cover, col_audio = st.columns([1.25, 1.2, 1.45], gap="large")

        with col_meta:
            st.markdown(f"### {title}")
            st.markdown(f"**{artist}**")
            st.caption(f"Álbum: {album}  |  Ano: {year}  |  Duração: {duration_str}")

            m1, m2 = st.columns(2)
            m1.metric("Playcount", f"{playcount}")
            bpm_val = f"{row['bpm']:.1f}" if pd.notna(row.get("bpm")) else "—"
            m2.metric("BPM", bpm_val)

            st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
            st.markdown("**Fontes**", unsafe_allow_html=True)
            st.markdown(_render_pills(sources, "source-pill"), unsafe_allow_html=True)

            st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
            st.markdown("**Gêneros & Tags**", unsafe_allow_html=True)
            st.markdown(_render_pills(tags, "tag-pill"), unsafe_allow_html=True)

        with col_cover:
            if cover_url:
                st.markdown(
                    f"<div class='cover-wrap'><img src='{escape(cover_url)}' alt='Capa de {escape(album)}' /></div>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown("<div class='cover-placeholder'>♫</div>", unsafe_allow_html=True)

            if preview_url:
                st.audio(preview_url, format="audio/mp3")
            else:
                st.caption("Preview de 30s indisponível para esta faixa.")

        with col_audio:
            if pd.notna(row.get("bpm")) and not audio_df.empty:
                st.markdown("**Perfil Acústico (vs. sua biblioteca)**")
                st.plotly_chart(
                    build_acoustic_radar(row, audio_df),
                    width="stretch",
                    config={"displayModeBar": False},
                )
                a1, a2, a3 = st.columns(3)
                a1.caption(f"RMS: `{row['rms_mean']:.3f}`")
                a2.caption(f"Brilho: `{row['spectral_centroid_mean']:.0f} Hz`")
                a3.caption(f"ZCR: `{row['zcr_mean']:.3f}`")
            else:
                st.markdown("**Perfil Acústico**")
                st.markdown(
                    """
                    <div class="mac-sticky">
                        <div class="mac-sticky-bar"></div>
                        <div class="mac-sticky-content">
                            <b>Nota:</b> Esta faixa ainda não possui os 32 descritores acústicos extraídos.
                            Clique abaixo para analisar o preview de 30s da Deezer agora mesmo!
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
                if st.button(
                    "Analisar áudio (30s Deezer) agora",
                    key=f"analyze_{key_prefix}_{tid}",
                    type="primary",
                    width="stretch",
                ):
                    with st.spinner("Baixando preview de 30s da Deezer e extraindo features com librosa..."):
                        ok = analyze_single_track_and_persist(row)
                    if ok:
                        st.success("Features acústicas extraídas e salvas em `library_master.parquet`!")
                        st.rerun()
                    else:
                        st.error("Não foi possível encontrar um preview válido na Deezer para esta faixa.")

    if show_similar and pd.notna(row.get("bpm")) and len(audio_df) > 1:
        sim_df = get_top_similar_tracks(tid, audio_df, top_k=5)
        if not sim_df.empty:
            st.markdown("#### Mais parecidas na sua biblioteca (Áudio + Tags)")
            sim_cols = st.columns(len(sim_df))
            for col, (_, s_row) in zip(sim_cols, sim_df.iterrows()):
                s_artist = escape(str(s_row.get("artist") or "Desconhecido"))
                s_title = escape(str(s_row.get("title") or "Sem título"))
                s_bpm = f"{s_row['bpm']:.0f} BPM" if pd.notna(s_row.get("bpm")) else ""
                s_score = s_row["similarity_pct"]
                s_tags = escape(", ".join(_extract_tags_list(s_row)[:2]) or "—")
                col.markdown(
                    f"""
                    <div class='sim-card'>
                        <div class='sim-card-header'>
                            <span>{s_score:.1f}% match</span>
                            <span>{s_bpm}</span>
                        </div>
                        <div class='sim-card-body'>
                            <div style='font-family:var(--mac-font-display); font-weight:700; font-size:0.95rem; line-height:1.2;'>{s_title}</div>
                            <div style='font-size:0.82rem; margin-top:3px;'>{s_artist}</div>
                            <div style='font-family:var(--mac-font-mono); font-size:0.72rem; color:#545487; margin-top:6px;'>{s_tags}</div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


def render_library_tab(df: pd.DataFrame, audio_df: pd.DataFrame, cover_lookup: dict[str, str]) -> None:
    if df.empty:
        st.warning("Nenhum dataset encontrado em `data/processed/library_master.parquet`.")
        return

    with st.sidebar:
        st.markdown("### Control Panel")
        query = st.text_input("Buscar música, artista ou álbum", placeholder="Ex: Charli xcx, Lana, Dreams...")

        all_sources = ["mp3", "exportify", "scrobbles", "listenbrainz"]
        selected_sources = st.multiselect("Filtrar por fonte", all_sources, default=[])

        tag_counter: Counter[str] = Counter()
        if "tags" in df.columns:
            for val in df["tags"].dropna():
                for tag in str(val).split(","):
                    t = tag.strip()
                    if t:
                        tag_counter[t] += 1
        top_tags = [t for t, _ in tag_counter.most_common(60)]
        selected_tags = st.multiselect("Filtrar por gênero / tag", top_tags, default=[])

        only_audio = st.checkbox("Apenas faixas com análise acústica", value=False)
        sort_by = st.selectbox(
            "Ordenar por",
            ["Mais ouvidas (playcount)", "BPM (maior → menor)", "Alfabética (artista)", "Mais recentes (ano)"],
        )

        st.markdown(
            """
            <div class="mac-sticky">
                <div class="mac-sticky-bar"></div>
                <div class="mac-sticky-content">
                    <b>Dica System 7:</b><br/>
                    Faixas com <b>[Áudio]</b> já têm os 32 descritores acústicos (BPM, energia, timbre) extraídos e radar pronto.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    filtered = df.copy()
    if query.strip():
        q = query.strip().lower()
        mask = (
            filtered["title"].fillna("").str.lower().str.contains(q, regex=False)
            | filtered["artist"].fillna("").str.lower().str.contains(q, regex=False)
            | filtered["album"].fillna("").str.lower().str.contains(q, regex=False)
        )
        filtered = filtered[mask]

    if selected_sources:
        src_mask = filtered["source"].fillna("").apply(
            lambda s: any(sel in s.split(",") for sel in selected_sources)
        )
        filtered = filtered[src_mask]

    if selected_tags and "tags" in filtered.columns:
        tag_mask = filtered["tags"].fillna("").apply(
            lambda s: any(t in [x.strip() for x in str(s).split(",")] for t in selected_tags)
        )
        filtered = filtered[tag_mask]

    if only_audio and "bpm" in filtered.columns:
        filtered = filtered[filtered["bpm"].notna()]

    if sort_by == "Mais ouvidas (playcount)":
        filtered = filtered.sort_values(by=["playcount", "title"], ascending=[False, True])
    elif sort_by == "BPM (maior → menor)" and "bpm" in filtered.columns:
        filtered = filtered.sort_values(by=["bpm", "playcount"], ascending=[False, False], na_position="last")
    elif sort_by == "Alfabética (artista)":
        filtered = filtered.sort_values(by=["artist", "title"], ascending=[True, True], na_position="last")
    elif sort_by == "Mais recentes (ano)":
        filtered = filtered.sort_values(by=["year", "playcount"], ascending=[False, False], na_position="last")

    filtered = filtered.reset_index(drop=True)
    st.caption(f"Mostrando **{len(filtered)}** de **{len(df)}** itens encontrados.")

    if filtered.empty:
        st.info("Nenhuma música encontrada com esses filtros.")
        return

    labels = [
        f"{'[Áudio] ' if pd.notna(row.get('bpm')) else ''}{row['artist'] or 'Desconhecido'} — {row['title']} ({int(row['playcount']) if pd.notna(row['playcount']) else 1} plays)"
        for _, row in filtered.iterrows()
    ]
    selected_idx = st.selectbox(
        "Selecione uma música para abrir no Track Inspector",
        options=range(len(filtered)),
        format_func=lambda i: labels[i],
    )

    selected_row = filtered.iloc[selected_idx]
    tid = str(selected_row.get("track_id") or "")
    render_track_spotlight(selected_row, audio_df, cover_hint=cover_lookup.get(tid), key_prefix="lib")

    st.markdown("#### List View — Catálogo Filtrado")
    display_cols = [
        c
        for c in ["artist", "title", "album", "year", "playcount", "bpm", "tags", "source"]
        if c in filtered.columns
    ]
    st.dataframe(
        filtered[display_cols],
        width="stretch",
        hide_index=True,
        height=360,
    )


def render_comparator_tab(audio_df: pd.DataFrame, cover_lookup: dict[str, str]) -> None:
    st.markdown("### Comparador Acústico & Semântico (Faixa A vs. Faixa B)")
    if len(audio_df) < 2:
        st.info("É necessário ter pelo menos 2 faixas com análise acústica para comparar.")
        return

    comp_df = audio_df.sort_values(by=["playcount", "title"], ascending=[False, True]).reset_index(drop=True)
    labels = [
        f"{row['artist'] or 'Desconhecido'} — {row['title']} ({row['bpm']:.0f} BPM)"
        for _, row in comp_df.iterrows()
    ]

    sel_a, sel_b = st.columns(2)
    with sel_a:
        idx_a = st.selectbox("Faixa A (Accent Periwinkle)", range(len(comp_df)), index=0, format_func=lambda i: labels[i], key="cmp_a")
    with sel_b:
        idx_b = st.selectbox(
            "Faixa B (Hot Pink 8-bit)",
            range(len(comp_df)),
            index=min(1, len(comp_df) - 1),
            format_func=lambda i: labels[i],
            key="cmp_b",
        )

    row_a = comp_df.iloc[idx_a]
    row_b = comp_df.iloc[idx_b]
    tid_a = str(row_a["track_id"])
    tid_b = str(row_b["track_id"])

    sim_pct = get_pair_similarity(tid_a, tid_b, comp_df)
    tags_a = set(_extract_tags_list(row_a))
    tags_b = set(_extract_tags_list(row_b))
    common_tags = sorted(tags_a & tags_b)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Similaridade Híbrida", f"{sim_pct:.1f}%" if sim_pct is not None else "—")
    m2.metric("Diferença de BPM", f"{abs(float(row_a['bpm']) - float(row_b['bpm'])):.1f}")
    m3.metric("Diferença de Energia", f"{abs(float(row_a['rms_mean']) - float(row_b['rms_mean'])):.3f}")
    m4.metric("Tags em Comum", f"{len(common_tags)}")

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

    with st.container(border=True):
        _render_subwindow_bar("Compare Window")
        col_left, col_mid, col_right = st.columns([1.0, 1.5, 1.0], gap="medium")

        def _render_side(col: Any, row: pd.Series, tid: str, accent: str) -> None:
            artist = str(row.get("artist") or "Desconhecido")
            title = str(row.get("title") or "Sem título")
            cover = cover_lookup.get(tid)
            preview = str(row.get("preview_url")) if pd.notna(row.get("preview_url")) and str(row.get("preview_url")).strip() else None
            if not cover or not preview:
                media = fetch_deezer_media_cached(artist, title)
                cover = cover or media.get("cover_url")
                preview = preview or media.get("preview_url")

            with col:
                st.markdown(
                    f"<div style='text-align:center; font-family:var(--mac-font-display); font-size:1.1rem; font-weight:700; color:{accent};'>{escape(title)}</div>",
                    unsafe_allow_html=True,
                )
                st.markdown(f"<div style='text-align:center; font-weight:600; font-size:0.9rem;'>{escape(artist)}</div>", unsafe_allow_html=True)
                if cover:
                    st.markdown(f"<div class='cover-wrap'><img src='{escape(cover)}' /></div>", unsafe_allow_html=True)
                else:
                    st.markdown("<div class='cover-placeholder'>♫</div>", unsafe_allow_html=True)
                if preview:
                    st.audio(preview, format="audio/mp3")
                st.caption(f"BPM: `{row['bpm']:.1f}` | RMS: `{row['rms_mean']:.3f}` | Brilho: `{row['spectral_centroid_mean']:.0f} Hz`")
                st.markdown(_render_pills(_extract_tags_list(row), "tag-pill"), unsafe_allow_html=True)

        _render_side(col_left, row_a, tid_a, MAC_TOKENS["accent_4"])
        with col_mid:
            st.plotly_chart(
                build_comparison_radar(row_a, row_b, comp_df),
                width="stretch",
                config={"displayModeBar": False},
            )
            if common_tags:
                st.markdown("**Tags em comum:**", unsafe_allow_html=True)
                st.markdown(_render_pills(common_tags, "tag-pill-common"), unsafe_allow_html=True)
            else:
                st.caption("Sem tags idênticas — a afinidade vem do perfil acústico.")
        _render_side(col_right, row_b, tid_b, MAC_TOKENS["hot_pink"])


def render_exportify_tab(df: pd.DataFrame, audio_df: pd.DataFrame, playlists: dict[str, pd.DataFrame]) -> None:
    if not playlists:
        st.info("Nenhum arquivo `.csv` encontrado em `data/raw/exportify/`.")
        return

    st.markdown("### Pastas / Playlists Importadas do Exportify")

    summary_cols = st.columns(min(len(playlists), 5))
    for col, (name, p_df) in zip(summary_cols, playlists.items()):
        total_min = int(round(p_df["duration"].dropna().sum() / 60.0)) if "duration" in p_df.columns else 0
        col.metric(f"{name}.csv", f"{len(p_df)} faixas", f"{total_min} min")

    selected_name = st.selectbox("Abrir pasta Exportify", list(playlists.keys()))
    p_df = playlists[selected_name].copy()

    if not df.empty and "track_id" in df.columns:
        enrich_cols = [
            c
            for c in [
                "track_id",
                "playcount",
                "tags",
                "bpm",
                "rms_mean",
                "rms_std",
                "spectral_centroid_mean",
                "zcr_mean",
                "source",
                "preview_url",
                "file_path",
            ]
            if c in df.columns
        ]
        master_lookup = df[enrich_cols].drop_duplicates("track_id")
        merged = p_df.drop(columns=[c for c in ["playcount", "source", "file_path"] if c in p_df.columns]).merge(
            master_lookup,
            on="track_id",
            how="left",
        )
        merged["playcount"] = merged["playcount"].fillna(1).astype("Int64")
        merged["source"] = merged["source"].fillna("exportify")
    else:
        merged = p_df

    covers = [c for c in merged["cover_url"].dropna().unique().tolist() if str(c).startswith("http")][:8]
    if covers:
        st.markdown("**Icon View — Capas da Playlist**")
        img_cols = st.columns(len(covers))
        for col, url in zip(img_cols, covers):
            col.markdown(
                f"<img src='{escape(url)}' style='width:100%; border:1px solid #000; box-shadow:2px 2px 0 #000;' />",
                unsafe_allow_html=True,
            )

    st.divider()

    track_labels = [
        f"{'[Áudio] ' if pd.notna(row.get('bpm')) else ''}{row['artist'] or 'Desconhecido'} — {row['title']}"
        for _, row in merged.iterrows()
    ]
    sel_i = st.selectbox(
        f"Inspecionar faixa de `{selected_name}.csv`",
        options=range(len(merged)),
        format_func=lambda i: track_labels[i],
        key=f"exp_select_{selected_name}",
    )
    sel_row = merged.iloc[sel_i]
    render_track_spotlight(
        sel_row,
        audio_df,
        cover_hint=sel_row.get("cover_url"),
        preview_hint=sel_row.get("exportify_preview_url"),
        key_prefix=f"exp_{selected_name}",
    )

    st.markdown(f"#### List View — `{selected_name}.csv`")
    show_cols = [
        c
        for c in ["artist", "title", "album", "year", "playcount", "bpm", "tags", "popularity"]
        if c in merged.columns
    ]
    st.dataframe(merged[show_cols], width="stretch", hide_index=True, height=360)


def render_overview_tab(df: pd.DataFrame, audio_df: pd.DataFrame) -> None:
    if df.empty:
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Faixas Únicas", f"{len(df):,}".replace(",", "."))
    c2.metric("Artistas Únicos", f"{df['artist'].dropna().nunique():,}".replace(",", "."))
    with_tags = int((df["tags"].fillna("").astype(str).str.strip() != "").sum()) if "tags" in df.columns else 0
    c3.metric("Com Tags", f"{with_tags} ({100 * with_tags / len(df):.0f}%)")
    c4.metric("Com Áudio MIR", f"{len(audio_df)} ({100 * len(audio_df) / len(df):.0f}%)")

    if not audio_df.empty and {"bpm", "rms_mean"}.issubset(audio_df.columns):
        map_df = audio_df.copy()
        map_df["primary_tag"] = map_df.apply(
            lambda r: (_extract_tags_list(r)[0] if _extract_tags_list(r) else "sem tag"),
            axis=1,
        )
        top_map_tags = set(map_df["primary_tag"].value_counts().head(8).index)
        map_df["vibe_tag"] = map_df["primary_tag"].apply(lambda t: t if t in top_map_tags else "outros")
        map_df["playcount_size"] = map_df["playcount"].fillna(1).clip(lower=1, upper=150).astype(float)

        fig_map = px.scatter(
            map_df,
            x="bpm",
            y="rms_mean",
            color="vibe_tag",
            size="playcount_size",
            color_discrete_sequence=MAC_CHART_PALETTE,
            hover_name="title",
            hover_data={
                "artist": True,
                "bpm": ":.1f",
                "rms_mean": ":.3f",
                "playcount": True,
                "tags": True,
                "playcount_size": False,
                "vibe_tag": False,
            },
            title=f"Mapa Sonoro — BPM x Energia ({len(map_df)} faixas)",
            labels={"bpm": "Andamento (BPM)", "rms_mean": "Energia (RMS)", "vibe_tag": "Gênero Principal"},
        )
        fig_map.update_traces(marker=dict(line=dict(width=1, color=MAC_TOKENS["black"])))
        st.plotly_chart(_apply_mac_plotly_style(fig_map, height=440), width="stretch")

    left, right = st.columns(2)
    with left:
        top_artists = (
            df.dropna(subset=["artist"])
            .groupby("artist")["playcount"]
            .sum()
            .sort_values(ascending=False)
            .head(15)
            .reset_index()
        )
        fig_art = px.bar(
            top_artists.iloc[::-1],
            x="playcount",
            y="artist",
            orientation="h",
            title="Top 15 Artistas (Playcount)",
            color_discrete_sequence=[MAC_TOKENS["accent_4"]],
        )
        fig_art.update_traces(marker_line_color=MAC_TOKENS["black"], marker_line_width=1)
        fig_art.update_layout(yaxis_title="")
        st.plotly_chart(_apply_mac_plotly_style(fig_art, height=400), width="stretch")

    with right:
        tag_counts: Counter[str] = Counter()
        if "tags" in df.columns:
            for val in df["tags"].dropna():
                for tag in str(val).split(","):
                    t = tag.strip()
                    if t:
                        tag_counts[t] += 1
        top_tags_df = pd.DataFrame(tag_counts.most_common(15), columns=["tag", "count"])
        if not top_tags_df.empty:
            fig_tags = px.bar(
                top_tags_df.iloc[::-1],
                x="count",
                y="tag",
                orientation="h",
                title="Top 15 Gêneros & Tags",
                color_discrete_sequence=[MAC_TOKENS["accent_3"]],
            )
            fig_tags.update_traces(marker_line_color=MAC_TOKENS["black"], marker_line_width=1)
            fig_tags.update_layout(yaxis_title="")
            st.plotly_chart(_apply_mac_plotly_style(fig_tags, height=400), width="stretch")

    b_left, b_right = st.columns(2)
    with b_left:
        years = df["year"].dropna().astype(int)
        years = years[(years >= 1950) & (years <= 2030)]
        if not years.empty:
            decades = ((years // 10) * 10).astype(str) + "s"
            dec_df = decades.value_counts().sort_index().reset_index()
            dec_df.columns = ["decade", "count"]
            fig_dec = px.bar(
                dec_df,
                x="decade",
                y="count",
                title="Distribuição por Década",
                color_discrete_sequence=[MAC_TOKENS["blueberry"]],
            )
            fig_dec.update_traces(marker_line_color=MAC_TOKENS["black"], marker_line_width=1)
            fig_dec.update_layout(xaxis_title="")
            st.plotly_chart(_apply_mac_plotly_style(fig_dec, height=340), width="stretch")

    with b_right:
        src_counts = df["source"].value_counts().head(10).reset_index()
        src_counts.columns = ["source", "count"]
        fig_src = px.bar(
            src_counts.iloc[::-1],
            x="count",
            y="source",
            orientation="h",
            title="Sobreposição entre Fontes",
            color_discrete_sequence=[MAC_TOKENS["grey_8"]],
        )
        fig_src.update_traces(marker_line_color=MAC_TOKENS["black"], marker_line_width=1)
        fig_src.update_layout(yaxis_title="")
        st.plotly_chart(_apply_mac_plotly_style(fig_src, height=340), width="stretch")


def build_mac_world_map(
    country_agg: pd.DataFrame,
    metric_col: str,
    metric_label: str,
) -> go.Figure:
    """Mapa mundi estático retrô inspirado no Map Control Panel do Macintosh System 7 (oceano #88ffdf, continentes #000)."""
    fig = go.Figure(
        data=go.Choropleth(
            locations=country_agg["iso3"],
            z=country_agg[metric_col],
            text=country_agg["hover_text"],
            hoverinfo="text",
            colorscale=[
                [0.0, "#dadaff"],
                [0.35, "#8787b3"],
                [0.7, "#ff00b3"],
                [1.0, "#ffff00"],
            ],
            marker_line_color="#000000",
            marker_line_width=0.9,
            colorbar=dict(
                title=dict(text=metric_label, font=dict(family="Pixelify Sans, monospace", color="#000000")),
                tickfont=dict(family="IBM Plex Mono, monospace", color="#000000", size=11),
                outlinecolor="#000000",
                outlinewidth=1,
                thickness=14,
                len=0.82,
            ),
        )
    )
    fig.update_geos(
        projection_type="equirectangular",
        lataxis=dict(range=[-58, 82]),
        showframe=True,
        framecolor="#000000",
        framewidth=2,
        showcoastlines=True,
        coastlinecolor="#000000",
        coastlinewidth=0.8,
        showland=True,
        landcolor="#000000",
        showocean=True,
        oceancolor="#88ffdf",
        showcountries=True,
        countrycolor="#222222",
        countrywidth=0.5,
        showlakes=True,
        lakecolor="#88ffdf",
        bgcolor="#88ffdf",
    )
    fig.update_layout(
        dragmode=False,
        margin=dict(l=4, r=4, t=8, b=4),
        height=460,
        paper_bgcolor="#ffffff",
        font=dict(family="IBM Plex Mono, monospace", color="#000000"),
    )
    return fig


def render_map_tab(df: pd.DataFrame) -> None:
    """Aba Map inspirada no Map Control Panel do Macintosh System 7 (v7.0)."""
    if df.empty:
        st.warning("Nenhum dataset carregado.")
        return

    has_country_col = "artist_country_code" in df.columns
    mapped_df = (
        df[df["artist_country_code"].notna() & (df["artist_country_code"].astype(str).str.len() == 2)].copy()
        if has_country_col
        else pd.DataFrame()
    )

    with st.container(border=True):
        _render_subwindow_bar("Map — v7.0")

        if mapped_df.empty:
            st.markdown(
                """
                <div class="mac-sticky">
                    <div class="mac-sticky-bar"></div>
                    <div class="mac-sticky-content">
                        <b>Mapa ainda sem países coletados!</b><br/>
                        Clique no botão abaixo para buscar o país dos seus <b>Top 50 artistas mais ouvidos</b> no MusicBrainz (~1 min)
                        ou rode no terminal:<br/>
                        <code>python -m src.external_apis --enrich-countries --max-artists 150</code>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
            if st.button("Buscar países dos Top 50 artistas agora (~1 min)", type="primary"):
                with st.spinner("Consultando MusicBrainz (1 req/s) e salvando cache..."):
                    enrich_dataframe_with_countries(
                        df,
                        artist_cache_path=DEFAULT_ARTIST_COUNTRY_CACHE,
                        output_path=DEFAULT_MASTER_PATH,
                        max_artists=50,
                    )
                    load_library_data.clear()
                st.success("Países salvos em `library_master.parquet`!")
                st.rerun()
            return

        # Agrega por país
        mapped_df["iso2"] = mapped_df["artist_country_code"].astype(str).str.upper()
        mapped_df["iso3"] = mapped_df["iso2"].map(lambda c: ISO2_TO_ISO3.get(c, (None, None))[0])
        mapped_df["country_label"] = mapped_df.apply(
            lambda r: ISO2_TO_ISO3.get(r["iso2"], (None, r.get("artist_country") or r["iso2"]))[1],
            axis=1,
        )
        valid_geo = mapped_df[mapped_df["iso3"].notna()].copy()

        country_rows: list[dict[str, Any]] = []
        for (iso2, iso3, c_name), grp in valid_geo.groupby(["iso2", "iso3", "country_label"]):
            artist_plays = (
                grp.dropna(subset=["artist"])
                .groupby("artist")["playcount"]
                .sum()
                .sort_values(ascending=False)
            )
            top3 = ", ".join(artist_plays.head(3).index.tolist())
            total_plays = int(grp["playcount"].sum())
            n_artists = int(artist_plays.shape[0])
            n_tracks = int(len(grp))
            hover = (
                f"<b>{c_name} ({iso2})</b><br>"
                f"Plays: {total_plays:,}<br>"
                f"Artistas: {n_artists} | Faixas: {n_tracks}<br>"
                f"Top 3: {top3}"
            ).replace(",", ".")
            country_rows.append(
                {
                    "iso2": iso2,
                    "iso3": iso3,
                    "country": c_name,
                    "plays": total_plays,
                    "artists": n_artists,
                    "tracks": n_tracks,
                    "top3": top3,
                    "hover_text": hover,
                }
            )

        country_agg = pd.DataFrame(country_rows).sort_values(by="plays", ascending=False).reset_index(drop=True)

        # Métricas topo estilo Control Panel
        total_artists_lib = int(df["artist"].dropna().nunique())
        mapped_artists_count = int(valid_geo["artist"].dropna().nunique())
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("País #1", f"{country_agg.iloc[0]['country']} ({country_agg.iloc[0]['iso2']})")
        m2.metric("Países no Mapa", f"{len(country_agg)}")
        m3.metric("Artistas Mapeados", f"{mapped_artists_count} / {total_artists_lib}")
        m4.metric("Plays Mapeados", f"{int(valid_geo['playcount'].sum()):,}".replace(",", "."))

        ctrl_left, ctrl_right = st.columns([1.4, 1.0])
        with ctrl_left:
            metric_choice = st.radio(
                "Colorir mapa por",
                ["Total de Plays", "Artistas Únicos"],
                horizontal=True,
                key="map_metric",
            )
        with ctrl_right:
            st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
            if st.button("Expandir +50 artistas no MusicBrainz", key="map_expand_50", width="stretch"):
                with st.spinner("Buscando próximos 50 artistas mais ouvidos no MusicBrainz..."):
                    enrich_dataframe_with_countries(
                        df,
                        artist_cache_path=DEFAULT_ARTIST_COUNTRY_CACHE,
                        output_path=DEFAULT_MASTER_PATH,
                        max_artists=50,
                    )
                    load_library_data.clear()
                st.success("Novos países adicionados ao mapa!")
                st.rerun()

        metric_col = "plays" if metric_choice == "Total de Plays" else "artists"
        fig_map = build_mac_world_map(
            country_agg,
            metric_col=metric_col,
            metric_label=metric_choice,
        )
        st.plotly_chart(
            fig_map,
            width="stretch",
            config={"displayModeBar": False, "scrollZoom": False, "doubleClick": False},
        )

        # Painel inferior estilo Map Control Panel ("Find Country")
        st.markdown("#### Find Country — Explorar Artistas por País")
        col_find, col_list = st.columns([1.0, 1.8], gap="large")

        with col_find:
            country_options = country_agg["country"].tolist()
            selected_country = st.selectbox("Location (País)", country_options, key="map_find_country")
            sel_summary = country_agg[country_agg["country"] == selected_country].iloc[0]
            st.markdown(
                f"""
                <div class="mac-sticky">
                    <div class="mac-sticky-bar"></div>
                    <div class="mac-sticky-content">
                        <b>{escape(str(sel_summary['country']))} ({sel_summary['iso2']})</b><br/>
                        Plays: <b>{int(sel_summary['plays']):,}</b><br/>
                        Artistas: <b>{int(sel_summary['artists'])}</b> | Faixas: <b>{int(sel_summary['tracks'])}</b><br/>
                        Destaques: {escape(str(sel_summary['top3']))}
                    </div>
                </div>
                """.replace(",", "."),
                unsafe_allow_html=True,
            )

        with col_list:
            sub = valid_geo[valid_geo["country_label"] == selected_country]
            artist_table = (
                sub.groupby("artist", as_index=False)
                .agg(
                    playcount=("playcount", "sum"),
                    faixas=("title", "count"),
                    origem=("artist_origin", lambda s: next((str(x) for x in s if pd.notna(x) and str(x).strip()), "—")),
                    tags=("tags", lambda s: next((str(x) for x in s if pd.notna(x) and str(x).strip()), "—")),
                )
                .sort_values(by="playcount", ascending=False)
            )
            st.dataframe(artist_table, width="stretch", hide_index=True, height=260)


def main() -> None:
    df = load_library_data()
    audio_df = df[df["bpm"].notna()].copy() if (not df.empty and "bpm" in df.columns) else pd.DataFrame()
    playlists = load_exportify_playlists()
    with_tags = int((df["tags"].fillna("").astype(str).str.strip() != "").sum()) if (not df.empty and "tags" in df.columns) else 0

    _render_mac_window_chrome(
        title="Macintosh HD — Hybrid Music RecSys",
        total_tracks=len(df),
        audio_count=len(audio_df),
        tagged_count=with_tags,
    )

    cover_lookup: dict[str, str] = {}
    for p_df in playlists.values():
        if "track_id" in p_df.columns and "cover_url" in p_df.columns:
            for tid, url in zip(p_df["track_id"], p_df["cover_url"]):
                if pd.notna(tid) and pd.notna(url) and str(url).startswith("http"):
                    cover_lookup[str(tid)] = str(url)

    tab_lib, tab_cmp, tab_exp, tab_map, tab_stats = st.tabs(
        [
            "Minha Biblioteca",
            "Comparar Músicas",
            "Exportify",
            "Mapa Países",
            "Visão Geral",
        ]
    )

    with tab_lib:
        render_library_tab(df, audio_df, cover_lookup)

    with tab_cmp:
        render_comparator_tab(audio_df, cover_lookup)

    with tab_exp:
        render_exportify_tab(df, audio_df, playlists)

    with tab_map:
        render_map_tab(df)

    with tab_stats:
        render_overview_tab(df, audio_df)


if __name__ == "__main__":
    main()
