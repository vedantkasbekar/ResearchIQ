# ui_components.py
# All reusable Streamlit UI rendering functions:
# - CSS / theme injection
# - Header banner
# - Metrics row
# - Summary section
# - Query & answer section
# - Chart rendering
# - History panel

import streamlit as st
import pandas as pd
from datetime import datetime

from data_processing import (
    build_summary_bar_figure,
    build_chart_figure,
    detect_visualization_need,
    generate_audio,
    get_history,
    get_history_count,
    translate_text,
    LANGUAGES,
)
from ai_engine import summarize_articles, generate_chat_response
from credibility import average_score
from rag_engine import get_or_build_index, generate_rag_response

# GEMINI API KEY INPUT
def setup_gemini_api_key():
    """
    Compact API key input box in the sidebar.
    Returns the API key (from input or file fallback).
    Stores in session state to avoid re-entry.
    """
    if "gemini_api_key" not in st.session_state:
        st.session_state["gemini_api_key"] = ""

    api_key = st.text_input(
        "API Key",
        type="password",
        value=st.session_state.get("gemini_api_key", ""),
        key="gemini_key_input",
        placeholder="sk-...",
        label_visibility="collapsed",
    )

    # Store in session state
    if api_key:
        st.session_state["gemini_api_key"] = api_key

    # Fallback: try to read from file if no input
    if not api_key:
        try:
            with open("Gemini_API", "r") as f:
                api_key = f.read().strip()
                st.session_state["gemini_api_key"] = api_key
                st.markdown(
                    '<p style="color:#10b981;font-size:.65rem;margin-top:-8px;">✓ File loaded</p>',
                    unsafe_allow_html=True,
                )
        except FileNotFoundError:
            pass

    return api_key

# CSS / THEME
def inject_global_styles(theme: str = "dark"):
    is_light = theme == "light"

    # ── Colour tokens ──────────────────────────────────────────
    if is_light:
        # ── Sand & Teal light theme ───────────────────────────
        # Surfaces: layered warm parchment / cream / stone
        # Accent 1 (teal):   #0d9488  links, highlights, chips
        # Accent 2 (amber):  #b45309  metric values, borders
        # Accent 3 (indigo): #4f46e5  translate, confirm
        # Text ink:          #1c1917  deep warm black
        app_bg = "#f5f0e8"
        sidebar_bg = "#ede8de"
        sidebar_border = "#c9bfa8"
        text_primary = "#1c1917"
        text_secondary = "#44403c"
        text_muted = "#78716c"
        border_color = "#d6cfc2"
        card_bg = "#faf7f2"
        card_border = "#e0d9ce"
        input_bg = "#f5f0e8"
        answer_bg = "#f0faf9"
        answer_border = "#99d6cf"
        answer_left = "#0d9488"
        summary_bg = "#fefce8"
        summary_left = "#d97706"
        chat_win_bg = "#f5f0e8"
        bubble_user_bg = "#ccfbf1"
        bubble_user_br = "#5eead4"
        bubble_ai_bg = "#faf7f2"
        bubble_ai_br = "#d6cfc2"
        bubble_ai_left = "#0d9488"
        metric_bg = "#faf7f2"
        metric_val = "#b45309"
        metric_label = "#78716c"
        hist_row_bg = "#f5f0e8"
        hist_ts = "#a8a29e"
        hist_q = "#44403c"
        chip_bg = "#ccfbf1"
        chip_border = "#5eead4"
        chip_text = "#0f766e"
        divider = "#d6cfc2"
        scrollbar_bg = "#ede8de"
        scrollbar_thumb = "#c9bfa8"
        expander_bg = "#faf7f2"
        related_bg = "#f0faf9"
        related_top = "#0d9488"
        related_card = "#faf7f2"
        related_card_br = "#99d6cf"
        header_grad = "linear-gradient(135deg,#faf7f2 0%,#f0faf9 55%,#fefce8 100%)"
        header_border = "#99d6cf"
        confirm_bg = "#eef2ff"
        confirm_border = "#a5b4fc"
        confirm_left = "#4f46e5"
        confirm_text = "#3730a3"
        inline_link_bg = "#ccfbf1"
        inline_link_br = "#5eead4"
        inline_link_cl = "#0f766e"
        trans_bg = "#eef2ff"
        trans_left = "#4f46e5"
        trans_border = "#a5b4fc"
        btn_bg = "#0d9488"
        btn_border = "#0f766e"
        btn_text = "#ffffff"
        btn_hover_bg = "#0f766e"
        btn_hover_text = "#ffffff"
    else:
        app_bg = "#0f1117"
        sidebar_bg = "#161b27"
        sidebar_border = "#1e2a3a"
        text_primary = "#e2e8f0"
        text_secondary = "#94a3b8"
        text_muted = "#475569"
        border_color = "#1e2a3a"
        card_bg = "#161b27"
        card_border = "#1e2a3a"
        input_bg = "#0f1117"
        answer_bg = "#0a1628"
        answer_border = "#1e3a5f"
        answer_left = "#0ea5e9"
        summary_bg = "#0d1420"
        summary_left = "#2563eb"
        chat_win_bg = "#0a0f1a"
        bubble_user_bg = "#1e3a5f"
        bubble_user_br = "#2563eb44"
        bubble_ai_bg = "#0d1420"
        bubble_ai_br = "#1e3a5f"
        bubble_ai_left = "#0ea5e9"
        metric_bg = "#161b27"
        metric_val = "#60a5fa"
        metric_label = "#475569"
        hist_row_bg = "#0d1420"
        hist_ts = "#475569"
        hist_q = "#94a3b8"
        chip_bg = "#1e3a5f22"
        chip_border = "#1e3a5f"
        chip_text = "#60a5fa"
        divider = "#1e2a3a"
        scrollbar_bg = "#0f1117"
        scrollbar_thumb = "#1e2a3a"
        expander_bg = "#161b27"
        related_bg = "#080f1c"
        related_top = "#0ea5e9"
        related_card = "#0d1a2d"
        related_card_br = "#1e3a5f44"
        header_grad = "linear-gradient(135deg,#0f1f3d 0%,#0d2137 60%,#071525 100%)"
        header_border = "#1e3a5f"
        confirm_bg = "#1a1020"
        confirm_border = "#7c3aed44"
        confirm_left = "#7c3aed"
        confirm_text = "#c4b5fd"
        inline_link_bg = "#0a1628"
        inline_link_br = "#1e3a5f"
        inline_link_cl = "#60a5fa"
        trans_bg = "#0d1a2d"
        trans_left = "#6366f1"
        trans_border = "#4f46e522"
        btn_bg = "#1e3a5f"
        btn_border = "#2563eb55"
        btn_text = "#e2e8f0"
        btn_hover_bg = "#2563eb"
        btn_hover_text = "#ffffff"

    st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Merriweather:wght@400;700&display=swap');

html, body, [class*="css"] {{ font-family: 'Inter', sans-serif; }}
.stApp {{ background-color: {app_bg} !important; color: {text_primary} !important; }}

[data-testid="stSidebar"] {{ background: {sidebar_bg} !important; border-right: 1px solid {sidebar_border} !important; }}
[data-testid="stSidebar"] * {{ color: {text_secondary} !important; }}
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {{ color: {text_muted} !important; letter-spacing:.05em; font-size:.8rem !important; text-transform:uppercase; }}

.riq-header {{
    background: {header_grad};
    border: 1px solid {header_border}; border-radius: 12px;
    padding: 28px 36px; margin-bottom: 28px;
    display: flex; align-items: center; gap: 24px;
}}
.riq-header-text h1 {{
    font-family:'Merriweather',serif !important; font-size:1.75rem !important;
    font-weight:700 !important; color:{text_primary} !important;
    margin:0 0 4px 0 !important; letter-spacing:-.01em;
}}
.riq-header-text p {{ font-size:.9rem; color:{text_muted}; margin:0; font-weight:400; }}
.riq-badge {{
    display:inline-block; background:{chip_bg}; color:{chip_text} !important;
    font-size:.7rem; font-weight:600; letter-spacing:.08em; text-transform:uppercase;
    padding:3px 10px; border-radius:20px; margin-bottom:8px; border:1px solid {chip_border}33;
}}

.riq-card {{ background:{card_bg}; border:1px solid {card_border}; border-radius:10px; padding:24px 28px; margin-bottom:20px; }}
.riq-card-title {{
    font-size:.7rem; font-weight:600; letter-spacing:.1em; text-transform:uppercase;
    color:{text_muted}; margin-bottom:14px; display:flex; align-items:center; gap:8px;
}}
.riq-card-title::before {{
    content:''; display:inline-block; width:3px; height:14px;
    background:#2563eb; border-radius:2px;
}}

.riq-summary-box {{
    background:{summary_bg}; border:1px solid {answer_border}; border-left:3px solid {summary_left};
    border-radius:8px; padding:20px 24px; font-size:.93rem; line-height:1.75; color:{text_primary};
}}

.riq-answer-box {{
    background:{answer_bg}; border:1px solid {answer_border}; border-left:4px solid {answer_left};
    border-radius:8px; padding:22px 26px; font-size:.95rem; line-height:1.8;
    color:{text_primary}; margin-top:16px;
}}

.riq-query-wrap {{ background:{card_bg}; border:1px solid {card_border}; border-radius:10px; padding:20px 24px 16px; margin-bottom:18px; }}

.riq-chip {{
    display:inline-flex; align-items:center; gap:6px;
    background:{chip_bg}; border:1px solid {chip_border}; color:{chip_text} !important;
    font-size:.75rem; font-weight:500; padding:4px 12px; border-radius:20px; margin:4px 4px 4px 0;
}}
.riq-chip.green {{ background:#14532d22; border-color:#166534; color:#4ade80 !important; }}
.riq-chip.amber {{ background:#78350f22; border-color:#92400e; color:#fbbf24 !important; }}

.riq-divider {{ border:none; border-top:1px solid {divider}; margin:24px 0; }}

.stButton > button {{
    background:{btn_bg} !important; color:{btn_text} !important;
    border:1px solid {btn_border} !important; border-radius:7px !important;
    font-size:.85rem !important; font-weight:500 !important;
    padding:8px 18px !important; transition:all .2s ease !important; letter-spacing:.02em;
}}
.stButton > button:hover {{ background:{btn_hover_bg} !important; border-color:#3b82f6 !important; color:{btn_hover_text} !important; }}

.riq-metric {{ background:{metric_bg}; border:1px solid {card_border}; border-radius:8px; padding:16px 20px; text-align:center; }}
.riq-metric-val {{ font-size:1.6rem; font-weight:700; color:{metric_val}; line-height:1; }}
.riq-metric-label {{ font-size:.72rem; color:{metric_label}; text-transform:uppercase; letter-spacing:.08em; margin-top:4px; }}

.riq-history-row {{ background:{hist_row_bg}; border:1px solid {card_border}; border-radius:8px; padding:14px 18px; margin-bottom:10px; font-size:.88rem; }}
.riq-history-ts {{ color:{hist_ts}; font-size:.75rem; margin-bottom:4px; }}
.riq-history-q  {{ color:{hist_q}; font-weight:500; }}

[data-testid="stSidebar"] .stTextInput input,
[data-testid="stSidebar"] .stSelectbox select {{
    background:{input_bg} !important; border:1px solid {card_border} !important;
    color:{text_primary} !important; border-radius:6px !important; font-size:.85rem !important;
}}
[data-testid="stSidebar"] .stSlider > div > div {{ background:#2563eb !important; }}

::-webkit-scrollbar {{ width:5px; }}
::-webkit-scrollbar-track {{ background:{scrollbar_bg}; }}
::-webkit-scrollbar-thumb {{ background:{scrollbar_thumb}; border-radius:4px; }}

.js-plotly-plot {{ border-radius:8px; overflow:hidden; }}

.streamlit-expanderHeader {{
    background:{expander_bg} !important; border:1px solid {card_border} !important;
    border-radius:8px !important; color:{text_secondary} !important; font-size:.85rem !important;
}}

div[data-testid="stButton"]:has(button[key="sum_translate_icon"]) > button,
div[data-testid="stButton"]:has(button[key="ans_translate_icon"]) > button {{
    background:{card_bg} !important; border:1px solid {card_border} !important;
    color:#6366f1 !important; padding:3px 9px !important; font-size:.82rem !important;
    min-height:0 !important; border-radius:6px !important; line-height:1 !important;
}}
div[data-testid="stButton"]:has(button[key="sum_translate_icon"]) > button:hover,
div[data-testid="stButton"]:has(button[key="ans_translate_icon"]) > button:hover {{
    background:{card_border} !important; border-color:#6366f1 !important;
}}

div[data-testid="stDialog"] > div {{
    background:{trans_bg} !important; border:1px solid {trans_border} !important; border-radius:12px !important;
}}
div[data-testid="stDialog"] h2 {{ color:{text_primary} !important; font-size:1rem !important; }}
div[data-testid="stDialog"] label {{ color:{text_secondary} !important; font-size:.82rem !important; }}

div[data-testid="stButton"]:has(button[key="sum_go_btn"]) > button,
div[data-testid="stButton"]:has(button[key="ans_go_btn"]) > button {{
    background:#6366f1 !important; border:none !important; color:#fff !important;
    padding:3px 14px !important; font-size:.75rem !important; min-height:0 !important; border-radius:5px !important;
}}
div[data-testid="stButton"]:has(button[key="sum_go_btn"]) > button:hover,
div[data-testid="stButton"]:has(button[key="ans_go_btn"]) > button:hover {{
    background:#4f46e5 !important;
}}

.riq-translated-lang {{
    font-size:.7rem; font-weight:600; letter-spacing:.1em;
    text-transform:uppercase; color:#6366f1;
    display:flex; align-items:center; gap:6px; margin-top:10px;
}}
.riq-translated-box {{
    background:{trans_bg}; border:1px solid {trans_border}; border-left:4px solid {trans_left};
    border-radius:8px; padding:18px 22px; font-size:.93rem; line-height:1.8; color:{text_primary}; margin-top:6px;
}}

div[data-testid="stButton"]:has(button[key="close_sum_translation"]) > button,
div[data-testid="stButton"]:has(button[key="close_ans_translation"]) > button {{
    background:transparent !important; border-color:{card_border} !important;
    color:{text_muted} !important; padding:2px 10px !important; font-size:.72rem !important; min-height:0 !important;
}}

.riq-mode-bar {{ display:flex; gap:8px; margin-bottom:18px; }}
.riq-mode-tab {{
    padding:7px 20px; border-radius:20px; font-size:.8rem; font-weight:600;
    letter-spacing:.04em; cursor:pointer; border:1px solid {card_border};
    background:{card_bg}; color:{text_muted}; transition:all .2s;
}}
.riq-mode-tab.active {{ background:{chip_bg}; color:{chip_text}; border-color:#2563eb; }}

.riq-chat-window {{
    background:{chat_win_bg}; border:1px solid {card_border}; border-radius:12px;
    padding:20px 16px; margin-bottom:16px; max-height:520px;
    overflow-y:auto; display:flex; flex-direction:column; gap:14px;
}}
.riq-bubble-wrap-user {{ display:flex; justify-content:flex-end; }}
.riq-bubble-wrap-ai   {{ display:flex; justify-content:flex-start; }}

.riq-bubble-user {{
    background:{bubble_user_bg}; border:1px solid {bubble_user_br};
    border-radius:16px 16px 4px 16px; padding:11px 16px; max-width:72%;
    font-size:.9rem; color:{text_primary}; line-height:1.6;
}}
.riq-bubble-ai {{
    background:{bubble_ai_bg}; border:1px solid {bubble_ai_br}; border-left:3px solid {bubble_ai_left};
    border-radius:4px 16px 16px 16px; padding:13px 18px; max-width:84%;
    font-size:.9rem; color:{text_primary}; line-height:1.75;
}}
.riq-bubble-meta {{ font-size:.68rem; color:{text_muted}; margin-top:5px; text-align:right; }}
.riq-bubble-meta.left {{ text-align:left; }}
.riq-chat-input-row {{ display:flex; gap:10px; align-items:flex-end; }}
.riq-chat-actions {{ display:flex; gap:8px; margin-bottom:10px; align-items:center; }}
.riq-turn-count {{ font-size:.72rem; color:{text_muted}; margin-left:auto; font-weight:500; letter-spacing:.04em; }}

.riq-confirm-banner {{
    background:{confirm_bg}; border:1px solid {confirm_border}; border-left:3px solid {confirm_left};
    border-radius:8px; padding:14px 18px; margin-bottom:14px;
    font-size:.88rem; color:{confirm_text};
}}

.riq-related-panel {{
    background:{related_bg}; border:1px solid {related_card_br}; border-top:2px solid {related_top};
    border-radius:10px; padding:16px 20px 12px; margin-top:20px;
}}
.riq-related-header {{
    font-size:.68rem; font-weight:700; letter-spacing:.12em;
    text-transform:uppercase; color:{related_top};
    display:flex; align-items:center; gap:8px; margin-bottom:12px;
}}
.riq-related-card {{
    background:{related_card}; border:1px solid {related_card_br};
    border-radius:8px; padding:11px 14px; margin-bottom:8px; transition:border-color .2s;
}}
.riq-related-card:hover {{ border-color:#2563eb88; }}
.riq-related-title {{
    font-size:.88rem; font-weight:600; color:{"#0d9488" if is_light else "#2563eb"};
    text-decoration:none; display:block; margin-bottom:4px;
    white-space:nowrap; overflow:hidden; text-overflow:ellipsis;
}}
.riq-related-title:hover {{ color:{"#0f766e" if is_light else "#1d4ed8"}; text-decoration:underline; }}
.riq-related-reason {{ font-size:.78rem; color:{text_muted}; line-height:1.5; }}
.riq-related-url {{ font-size:.7rem; color:{hist_ts}; margin-top:3px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}

.riq-inline-links {{
    display:flex; flex-wrap:wrap; gap:6px; align-items:center;
    margin-top:12px; padding-top:10px; border-top:1px solid {card_border};
}}
.riq-inline-links-label {{
    font-size:.67rem; font-weight:700; letter-spacing:.09em;
    text-transform:uppercase; color:{text_muted}; margin-right:4px; white-space:nowrap;
}}
.riq-inline-link {{
    display:inline-flex; align-items:center;
    background:{inline_link_bg}; border:1px solid {inline_link_br};
    border-radius:20px; padding:3px 11px; font-size:.75rem; font-weight:500;
    color:{inline_link_cl} !important; text-decoration:none; white-space:nowrap;
    max-width:220px; overflow:hidden; text-overflow:ellipsis;
    transition:background .15s, border-color .15s;
}}
.riq-inline-link:hover {{
    background:{chip_bg}; border-color:#3b82f6; color:{btn_hover_bg} !important; text-decoration:none;
}}

.riq-bubble-ai mark {{
    background:{"rgba(13,148,136,0.15)" if is_light else "rgba(250,204,21,0.22)"};
    color:{"#0f766e" if is_light else "#ca8a04"};
    border-radius:3px; padding:0 2px; font-weight:600;
    border-bottom:1px solid {"#5eead4" if is_light else "rgba(250,204,21,0.4)"};
}}

div[data-testid="stButton"]:has(button[key="chat_clear_confirm"]) > button {{
    background:#7c3aed !important; border-color:#7c3aed !important; color:#fff !important;
}}
div[data-testid="stButton"]:has(button[key="chat_new_btn"]) > button {{
    background:{card_bg} !important; border-color:{card_border} !important;
    color:{text_secondary} !important; font-size:.78rem !important; padding:5px 14px !important;
}}
div[data-testid="stButton"]:has(button[key="chat_continue_btn"]) > button {{
    background:{card_bg} !important; border-color:#2563eb !important;
    color:#2563eb !important; font-size:.78rem !important; padding:5px 14px !important;
}}
div[data-testid="stButton"]:has(button[key="chat_send_btn"]) > button {{
    background:#2563eb !important; border-color:#3b82f6 !important;
    color:#fff !important; font-size:.9rem !important; padding:8px 22px !important;
}}

/* Theme toggle button — always distinct */
div[data-testid="stButton"]:has(button[key="theme_toggle_btn"]) > button {{
    background:{"#ccfbf1" if is_light else "#0f2744"} !important;
    border-color:{"#0d9488" if is_light else "#334155"} !important;
    color:{"#0f766e" if is_light else "#94a3b8"} !important;
    font-size:.8rem !important;
    font-weight:600 !important;
}}
div[data-testid="stButton"]:has(button[key="theme_toggle_btn"]) > button:hover {{
    background:{"#0d9488" if is_light else "#1e3a5f"} !important;
    color:{"#ffffff" if is_light else "#60a5fa"} !important;
}}

/* ── File uploader ── */
[data-testid="stFileUploader"] {{
    background:{card_bg} !important;
    border:2px dashed {chip_border} !important;
    border-radius:10px !important;
}}
[data-testid="stFileUploader"] * {{ color:{text_secondary} !important; }}
[data-testid="stFileUploaderDropzone"] {{
    background:{card_bg} !important;
}}
[data-testid="stFileUploaderDropzone"] p,
[data-testid="stFileUploaderDropzone"] span {{
    color:{text_muted} !important;
}}
[data-testid="stFileUploaderDropzone"] button {{
    background:{btn_bg} !important;
    color:{btn_text} !important;
    border:1px solid {btn_border} !important;
    border-radius:6px !important;
}}

/* ── Slider thumb and track ── */
[data-testid="stSlider"] [data-baseweb="slider"] [role="slider"] {{
    background:{btn_bg} !important;
    border-color:{btn_border} !important;
}}
[data-testid="stSlider"] div[data-baseweb="slider"] > div:nth-child(1) > div:nth-child(2) {{
    background:{btn_bg} !important;
}}

/* ── Selectbox / dropdown ── */
[data-baseweb="select"] > div {{
    background:{input_bg} !important;
    border-color:{card_border} !important;
    color:{text_primary} !important;
}}
[data-baseweb="select"] span {{
    color:{text_primary} !important;
}}
[data-baseweb="popover"] ul {{
    background:{card_bg} !important;
    border:1px solid {card_border} !important;
}}
[data-baseweb="popover"] li:hover {{
    background:{chip_bg} !important;
}}

/* ── Text inputs (main area) ── */
[data-baseweb="input"] > div {{
    background:{input_bg} !important;
    border-color:{card_border} !important;
}}
[data-baseweb="input"] input {{
    background:{input_bg} !important;
    color:{text_primary} !important;
}}
[data-baseweb="textarea"] > div {{
    background:{input_bg} !important;
    border-color:{card_border} !important;
    color:{text_primary} !important;
}}

/* ── Checkbox ── */
[data-testid="stCheckbox"] label span {{
    color:{text_primary} !important;
}}

/* ── st.success / st.error / st.info banners ── */
[data-testid="stAlert"] {{
    background:{card_bg} !important;
    border-color:{card_border} !important;
    color:{text_primary} !important;
}}

/* ── Dataframe / table ── */
[data-testid="stDataFrame"] iframe {{
    filter:{"invert(0)" if not is_light else "none"};
}}
.stDataFrame {{
    background:{card_bg} !important;
}}

/* ── Expander content area ── */
[data-testid="stExpander"] details > div {{
    background:{card_bg} !important;
    border-color:{card_border} !important;
}}

/* ── Caption / small text ── */
[data-testid="stCaptionContainer"] p {{
    color:{text_muted} !important;
}}

/* ── Audio player ── */
audio {{
    filter:{"invert(0.85) hue-rotate(160deg)" if is_light else "none"};
    border-radius:8px;
}}
</style>
""", unsafe_allow_html=True)

# HEADER BANNER
def render_header():
    st.markdown("""
<div class="riq-header">
  <div style="font-size:2.6rem;line-height:1">🔬</div>
  <div class="riq-header-text">
    <div class="riq-badge">AI-Powered Research</div>
    <h1>ResearchIQ — Intelligent Research Assistant</h1>
    <p>Extract insights, generate summaries, and query complex documents with precision using Gemini AI.</p>
  </div>
</div>
""", unsafe_allow_html=True)

# METRICS ROW
def render_metrics(context: str):
    word_count = len(context.split())
    hist_count = get_history_count()

    # Avg credibility from sidebar-computed scores
    cred_results = st.session_state.get("cred_results", [])
    avg_cred = average_score(cred_results)

    # Colour the credibility KPI by grade
    if avg_cred is None:
        cred_val, cred_color = "—", "#475569"
    elif avg_cred >= 80:
        cred_val, cred_color = f"{avg_cred}%", "#22c55e"
    elif avg_cred >= 65:
        cred_val, cred_color = f"{avg_cred}%", "#84cc16"
    elif avg_cred >= 50:
        cred_val, cred_color = f"{avg_cred}%", "#f59e0b"
    elif avg_cred >= 35:
        cred_val, cred_color = f"{avg_cred}%", "#f97316"
    else:
        cred_val, cred_color = f"{avg_cred}%", "#ef4444"

    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        st.markdown(
            f'<div class="riq-metric"><div class="riq-metric-val">{word_count:,}</div>'
            f'<div class="riq-metric-label">Words Indexed</div></div>',
            unsafe_allow_html=True,
        )
    with m2:
        url_count = len([u for u in st.session_state.get("urls", []) if u.strip()])
        st.markdown(
            f'<div class="riq-metric"><div class="riq-metric-val">{url_count}</div>'
            f'<div class="riq-metric-label">URL Sources</div></div>',
            unsafe_allow_html=True,
        )
    with m3:
        doc_count = len(st.session_state.get("docs", []))
        st.markdown(
            f'<div class="riq-metric"><div class="riq-metric-val">{doc_count}</div>'
            f'<div class="riq-metric-label">Documents</div></div>',
            unsafe_allow_html=True,
        )
    with m4:
        st.markdown(
            f'<div class="riq-metric"><div class="riq-metric-val">{int(hist_count)}</div>'
            f'<div class="riq-metric-label">Past Queries</div></div>',
            unsafe_allow_html=True,
        )
    with m5:
        st.markdown(
            f'<div class="riq-metric">'
            f'<div class="riq-metric-val" style="color:{cred_color};">{cred_val}</div>'
            f'<div class="riq-metric-label">Avg Credibility</div></div>',
            unsafe_allow_html=True,
        )

# TRANSLATE DIALOGS  (modal pop-ups triggered by 🌐 icon)
def _render_translate_popover(scope: str):
    """
    Renders a compact inline popover tab directly below the 🌐 icon.
    Uses st.columns to keep it narrow and pill-shaped so it feels like
    a floating tooltip/tab rather than a full-width panel.
    Compatible with ALL Streamlit versions — zero external dependencies.
    `scope` is either 'summary' or 'answer'.
    """
    open_key = "sum_translate_open" if scope == "summary" else "ans_translate_open"
    select_key = "sum_lang_select" if scope == "summary" else "ans_lang_select"
    go_key = "sum_go_btn" if scope == "summary" else "ans_go_btn"
    cancel_key = "sum_cancel_btn" if scope == "summary" else "ans_cancel_btn"

    # Narrow left-anchored popover: [popover content | empty space]
    pop_col, _ = st.columns([3, 5])
    with pop_col:
        st.markdown("""
<div style="
    background:#0d1a2d;
    border:1px solid #4f46e5;
    border-top:2px solid #6366f1;
    border-radius:10px;
    padding:12px 14px 10px;
    margin-top:4px;
    box-shadow:0 8px 24px rgba(0,0,0,.5);
">
  <div style="font-size:.72rem;font-weight:700;letter-spacing:.09em;
              text-transform:uppercase;color:#6366f1;margin-bottom:10px;">
    🌐 &nbsp;Select Language
  </div>
</div>
""", unsafe_allow_html=True)

        lang_name = st.selectbox(
            "Language",
            options=list(LANGUAGES.keys()),
            index=list(LANGUAGES.keys()).index("English"),
            key=select_key,
            label_visibility="collapsed",
        )

        btn_a, btn_b = st.columns(2)
        with btn_a:
            go = st.button("Translate →", use_container_width=True, key=go_key)
        with btn_b:
            cancel = st.button("✕ Close", use_container_width=True, key=cancel_key)

    if cancel:
        st.session_state[open_key] = False
        st.rerun()

    if go:
        lang_code = LANGUAGES[lang_name]
        if lang_code == "en":
            st.warning("Already in English — pick a different language.")
        else:
            src_text = st.session_state.get("summary" if scope == "summary" else "answer", "")
            with st.spinner(f"Translating to {lang_name}…"):
                result = translate_text(src_text, lang_code)
            if scope == "summary":
                st.session_state["translated_summary"] = result
                st.session_state["translated_summary_lang"] = lang_name
            else:
                st.session_state["translated_answer"] = result
                st.session_state["translated_answer_lang"] = lang_name
            st.session_state[open_key] = False
            st.rerun()

# SUMMARY SECTION
def render_summary_section(context: str):
    st.markdown('<div class="riq-card-title">Research Summary</div>', unsafe_allow_html=True)

    if not st.session_state.get("summary"):
        with st.spinner("Generating structured summary..."):
            st.session_state["summary"] = summarize_articles(context)

    summary = st.session_state["summary"]

    with st.expander("Expand / Collapse Summary", expanded=True):
        st.markdown(f'<div class="riq-summary-box">{summary}</div>', unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)
        _render_summary_visualization(context)

        # ── Translate Summary — icon toggles inline popover ──
        _icon_col, _spacer = st.columns([1, 11])
        with _icon_col:
            if st.button("🌐", key="sum_translate_icon", help="Translate summary"):
                st.session_state["sum_translate_open"] = not st.session_state.get("sum_translate_open", False)
                st.rerun()

        if st.session_state.get("sum_translate_open", False):
            _render_translate_popover("summary")

        if st.session_state.get("translated_summary") and st.session_state.get("translated_summary_lang"):
            h_col1, h_col2 = st.columns([5, 1])
            with h_col1:
                st.markdown(
                    f'<div class="riq-translated-lang">📄 {st.session_state["translated_summary_lang"]}</div>',
                    unsafe_allow_html=True,
                )
            with h_col2:
                if st.button("✕ Close", key="close_sum_translation", use_container_width=True):
                    st.session_state.pop("translated_summary", None)
                    st.session_state.pop("translated_summary_lang", None)
            if st.session_state.get("translated_summary"):
                st.markdown(
                    f'<div class="riq-translated-box">{st.session_state["translated_summary"]}</div>',
                    unsafe_allow_html=True,
                )

    # Audio
    col_a, _ = st.columns([1, 5])
    with col_a:
        if st.button("Generate Audio"):
            with st.spinner("Synthesising audio..."):
                st.session_state["audio"] = generate_audio(summary)

    if "audio" in st.session_state:
        st.audio(st.session_state["audio"], format="audio/mp3")


def _render_summary_visualization(context: str):
    kind, data = build_summary_bar_figure(context)
    if kind is None:
        return
    st.markdown('<div class="riq-card-title">Content Analysis</div>', unsafe_allow_html=True)
    if kind == "chart":
        st.plotly_chart(data, use_container_width=True)
    else:
        st.dataframe(data, use_container_width=True)


# CHART RENDERING
def render_chart(context: str, vis_type: str):
    result = build_chart_figure(context, vis_type)
    if result is None:
        return
    if isinstance(result, pd.DataFrame):
        st.dataframe(result.sort_values("Mentions", ascending=False), use_container_width=True)
    else:
        st.plotly_chart(result, use_container_width=True)

# RELATED ARTICLES RENDERER
def _render_related_articles(articles: list):
    """Render the related articles panel. Does nothing if list is empty.
    Filters out any article whose URL matches the user's indexed source URLs.
    """
    if not articles:
        return

    # Build a set of normalised source URLs to exclude
    source_urls = st.session_state.get("urls", []) or []

    def _normalise(u: str) -> str:
        return u.lower().rstrip("/").replace("https://", "").replace("http://", "").replace("www.", "")

    excluded = {_normalise(u) for u in source_urls if u.strip()}

    # Drop any suggested article whose URL matches a source the user already provided
    articles = [
        a for a in articles
        if _normalise(a.get("url", "")) not in excluded
    ]

    if not articles:
        return

    cards_html = ""
    for a in articles:
        title = a.get("title", "Untitled").replace("<", "&lt;").replace(">", "&gt;")
        url = a.get("url", "#")
        reason = a.get("reason", "").replace("<", "&lt;").replace(">", "&gt;")
        short_url = url.replace("https://", "").replace("http://", "")[:60]
        cards_html += f"""
<div class="riq-related-card">
  <a class="riq-related-title" href="{url}" target="_blank" rel="noopener noreferrer"
     title="{url}">🔗 {title}</a>
  <div class="riq-related-reason">{reason}</div>
  <div class="riq-related-url">{short_url}</div>
</div>"""

    st.markdown(f"""
<div class="riq-related-panel">
  <div class="riq-related-header">
    📚 &nbsp;Related Reading &nbsp;·&nbsp; {len(articles)} suggestion{"s" if len(articles) != 1 else ""}
  </div>
  {cards_html}
</div>""", unsafe_allow_html=True)

# QUERY & ANSWER SECTION  (Single Q&A  +  Chat Mode)
# KEYWORD HIGHLIGHTER  (no API — pure regex)
import re as _re

_STOPWORDS = {
    "a", "an", "the", "is", "it", "in", "on", "at", "to", "of", "for", "and", "or", "but",
    "not", "with", "by", "as", "be", "was", "are", "were", "has", "have", "had", "do",
    "does", "did", "this", "that", "these", "those", "what", "which", "who", "how",
    "when", "where", "why", "will", "can", "could", "would", "should", "may", "might",
    "from", "into", "about", "than", "then", "so", "if", "its", "i", "you", "we", "they",
    "he", "she", "me", "my", "your", "our", "their", "his", "her", "any", "all", "no",
    "up", "out", "there", "here", "just", "also", "more", "some", "been", "get", "please",
    "tell", "give", "show", "explain", "describe", "list", "summarise", "summarize",
}

def _extract_keywords(question: str) -> list[str]:
    """
    Extract meaningful keywords from a user question.
    Strips stopwords, punctuation, and short tokens.
    Returns a deduplicated list sorted longest-first to avoid nested replacements.
    """
    tokens = _re.findall(r"[a-zA-Z]{3,}", question)
    seen, keywords = set(), []
    for t in tokens:
        low = t.lower()
        if low not in _STOPWORDS and low not in seen:
            seen.add(low)
            keywords.append(t)
    # Sort longest first — prevents partial replacements inside longer words
    return sorted(keywords, key=len, reverse=True)

def highlight_keywords(text: str, question: str) -> str:
    """
    Wrap occurrences of question keywords in <mark> tags inside answer text.
    Safe: skips tokens already inside HTML tags; case-insensitive matching.
    """
    if not question.strip() or not text.strip():
        return text
    keywords = _extract_keywords(question)
    if not keywords:
        return text

    # Split on HTML tags so we only touch text nodes, not tag attributes/content
    parts = _re.split(r"(<[^>]+>)", text)
    result = []
    for part in parts:
        if part.startswith("<"):
            result.append(part)  # HTML tag — leave untouched
        else:
            for kw in keywords:
                part = _re.sub(
                    r"(?<![a-zA-Z])(" + _re.escape(kw) + r")(?![a-zA-Z])",
                    r"<b>\1</b>",
                    part,
                    flags=_re.IGNORECASE,
                )
            result.append(part)
    return "".join(result)

def _related_links_html(related: list) -> str:
    """Build compact inline link chips rendered inside an AI bubble."""
    if not related:
        return ""
    source_urls = st.session_state.get("urls", []) or []

    def _norm(u: str) -> str:
        return u.lower().rstrip("/").replace("https://", "").replace("http://", "").replace("www.", "")

    excluded = {_norm(u) for u in source_urls if u.strip()}
    related = [a for a in related if _norm(a.get("url", "")) not in excluded]
    if not related:
        return ""
    chips = ""
    for a in related:
        title = a.get("title", "Reference").replace("<", "&lt;").replace(">", "&gt;")
        url = a.get("url", "#")
        reason = a.get("reason", "").replace("<", "&lt;").replace(">", "&gt;")
        chips += (
            f'<a class="riq-inline-link" href="{url}" target="_blank" '
            f'rel="noopener noreferrer" title="{reason}">🔗 {title}</a>'
        )
    return f'<div class="riq-inline-links"><span class="riq-inline-links-label">📚 Related</span>{chips}</div>'

def _chat_bubble_html(messages: list) -> str:
    """Render the full chat history as styled HTML bubbles."""
    html_parts = ['<div class="riq-chat-window" id="riq-chat-end">']
    last_user_question = ""
    for msg in messages:
        role = msg["role"]
        text = msg["content"].replace("\n", "<br>")
        ts = msg.get("ts", "")
        related = msg.get("related", [])
        if role == "user":
            last_user_question = msg["content"]
            html_parts.append(f"""
<div class="riq-bubble-wrap-user">
  <div>
    <div class="riq-bubble-user">{text}</div>
    <div class="riq-bubble-meta">{ts}</div>
  </div>
</div>""")
        else:
            highlighted = highlight_keywords(text, last_user_question)
            links_html = _related_links_html(related)
            html_parts.append(f"""
<div class="riq-bubble-wrap-ai">
  <div style="max-width:84%">
    <div class="riq-bubble-ai">{highlighted}{links_html}</div>
    <div class="riq-bubble-meta left">ResearchIQ · {ts}</div>
  </div>
</div>""")
    html_parts.append("</div>")
    # Auto-scroll to bottom
    html_parts.append("""
<script>
  const w = document.getElementById("riq-chat-end");
  if(w) w.scrollTop = w.scrollHeight;
</script>""")
    return "".join(html_parts)


def render_query_section(context: str, conn, cur, summary: str):
    """Chat mode is the only query interface."""
    _render_chat_mode(context, conn, cur, summary)

#  MODE SWITCH CALLBACKS  (module-level, not closures)
#  Must be defined outside the render function so Streamlit
#  can reliably reference them across reruns via on_click.

def _switch_to_rag():
    st.session_state["chat_mode"] = "rag"
    st.session_state.pop("rag_index", None)


def _switch_to_gemini():
    st.session_state["chat_mode"] = "gemini"

#  CHAT MODE
def _render_chat_mode(context: str, conn, cur, summary: str):
    """Full conversational chat with persistent message history."""

    # ── Initialise state ──
    if "chat_messages" not in st.session_state:
        st.session_state["chat_messages"] = []
    if "chat_mode" not in st.session_state:
        st.session_state["chat_mode"] = "gemini"  # default: Gemini full-context

    messages: list = st.session_state["chat_messages"]
    turn_count = sum(1 for m in messages if m["role"] == "user")


    #  MODE SELECTOR  — shown above the chat every time
    is_light = st.session_state.get("theme", "dark") == "light"

    # colour tokens per theme
    if is_light:
        card_bg = "#faf7f2";
        card_br = "#e0d9ce"
        sel_bg = "#ffffff";
        sel_br = "#0d9488";
        sel_txt = "#0d9488"
        uns_bg = "#f5f0e8";
        uns_br = "#d6cfc2";
        uns_txt = "#78716c"
        badge_rag = "#ccfbf1";
        badge_rag_br = "#5eead4";
        badge_rag_tx = "#0f766e"
        badge_gem = "#fef3c7";
        badge_gem_br = "#fcd34d";
        badge_gem_tx = "#92400e"
        note_col = "#78716c"
    else:
        card_bg = "#0d1a2d";
        card_br = "#1e3a5f"
        sel_bg = "#0a1628";
        sel_br = "#2563eb";
        sel_txt = "#60a5fa"
        uns_bg = "#0d1420";
        uns_br = "#1e2a3a";
        uns_txt = "#475569"
        badge_rag = "#052e16";
        badge_rag_br = "#166534";
        badge_rag_tx = "#4ade80"
        badge_gem = "#2c1a00";
        badge_gem_br = "#92400e";
        badge_gem_tx = "#fbbf24"
        note_col = "#475569"

    current_mode = st.session_state["chat_mode"]

    # ── Compact inline mode toggle bar ──
    rag_sel = current_mode == "rag"
    gem_sel = current_mode == "gemini"

    rag_pill_style = (
        f"background:{sel_bg};border:2px solid {sel_br};color:{sel_txt};"
        f"font-weight:700;"
    ) if rag_sel else (
        f"background:{uns_bg};border:1px solid {uns_br};color:{uns_txt};"
        f"font-weight:500;"
    )
    gem_pill_style = (
        f"background:{sel_bg};border:2px solid {sel_br};color:{sel_txt};"
        f"font-weight:700;"
    ) if gem_sel else (
        f"background:{uns_bg};border:1px solid {uns_br};color:{uns_txt};"
        f"font-weight:500;"
    )

    st.markdown(
        f'<div style="display:flex;align-items:center;gap:8px;margin-bottom:12px;">'
        f'<span style="font-size:.68rem;font-weight:700;letter-spacing:.08em;'
        f'text-transform:uppercase;color:{note_col};white-space:nowrap;">⚙️ Mode</span>'
        f'<div style="display:flex;gap:6px;flex-wrap:wrap;">'
        # RAG pill
        f'<div style="{rag_pill_style}border-radius:20px;padding:3px 12px;'
        f'font-size:.75rem;display:inline-flex;align-items:center;gap:5px;">'
        f'🧠 RAG'
        f'<span style="background:{badge_rag};border:1px solid {badge_rag_br};'
        f'border-radius:10px;padding:0 6px;font-size:.58rem;font-weight:700;'
        f'color:{badge_rag_tx};">Faster</span>'
        + (f'<span style="color:{sel_br};font-size:.7rem;">✓</span>' if rag_sel else '')
        + f'</div>'
        # Gemini pill
        f'<div style="{gem_pill_style}border-radius:20px;padding:3px 12px;'
        f'font-size:.75rem;display:inline-flex;align-items:center;gap:5px;">'
        f'⚡ Gemini full-context'
        f'<span style="background:{badge_gem};border:1px solid {badge_gem_br};'
        f'border-radius:10px;padding:0 6px;font-size:.58rem;font-weight:700;'
        f'color:{badge_gem_tx};">Default</span>'
        + (f'<span style="color:{sel_br};font-size:.7rem;">✓</span>' if gem_sel else '')
        + f'</div>'
        f'</div></div>',
        unsafe_allow_html=True,
    )

    mode_col1, mode_col2, mode_spacer = st.columns([1.4, 1.8, 4.8])
    with mode_col1:
        rag_btn = st.button(
            "✓ RAG" if rag_sel else "Select RAG",
            key="select_rag_btn",
            use_container_width=True,
            type="primary" if rag_sel else "secondary",
            on_click=_switch_to_rag if not rag_sel else None,
        )
        if rag_btn and not rag_sel:
            st.rerun()
    with mode_col2:
        gem_btn = st.button(
            "✓ Gemini" if gem_sel else "Select Gemini",
            key="select_gem_btn",
            use_container_width=True,
            type="primary" if gem_sel else "secondary",
            on_click=_switch_to_gemini if not gem_sel else None,
        )
        if gem_btn and not gem_sel:
            st.rerun()

    # Re-read mode after potential rerun
    current_mode = st.session_state["chat_mode"]

    # ── Build RAG index if RAG mode is active and index not yet built ──
    if current_mode == "rag" and "rag_index" not in st.session_state:
        api_key = open("Gemini_API", "r").read().strip()
        with st.spinner("🧠 Building RAG index — chunking and embedding your content…"):
            try:
                st.session_state["rag_index"] = get_or_build_index(context, api_key)
                st.success("RAG index ready. Ask your question below.")
            except Exception as e:
                # Do NOT reset chat_mode here — that's what caused the
                # "RAG selection reverts to Gemini" bug.
                # Leave the mode as "rag" so the user sees the failure
                # and can retry, rather than silently falling back.
                st.error(
                    f"⚠️ RAG index build failed: {e}\n\n"
                    "Your sources may be too large or the embedding API is unavailable. "
                    "You can switch to Gemini full-context mode above, or try again."
                )


    #  CHAT INTERFACE
    st.markdown('<div class="riq-card-title">Chat with your Research</div>', unsafe_allow_html=True)

    act_col1, act_col2 = st.columns([1.2, 6.4])
    with act_col1:
        if st.button("🗑 New Chat", key="chat_new_btn", use_container_width=True):
            st.session_state["chat_confirm_clear"] = True
            st.rerun()
    with act_col2:
        if turn_count:
            mode_label = "🧠 RAG" if current_mode == "rag" else "⚡ Gemini"
            st.markdown(
                f'<div class="riq-turn-count">💬 {turn_count} turn{"s" if turn_count != 1 else ""} · {mode_label}</div>',
                unsafe_allow_html=True,
            )

    # ── Confirm-clear banner ──
    if st.session_state.get("chat_confirm_clear", False):
        st.markdown("""
<div class="riq-confirm-banner">
  ⚠️ &nbsp;This will clear the entire conversation. This cannot be undone.
</div>""", unsafe_allow_html=True)
        cc1, cc2, cc3 = st.columns([1.2, 1.2, 6])
        with cc1:
            if st.button("✓ Yes, clear", key="chat_clear_confirm", use_container_width=True):
                st.session_state["chat_messages"] = []
                st.session_state["chat_confirm_clear"] = False
                st.rerun()
        with cc2:
            if st.button("✕ Keep it", key="chat_clear_cancel", use_container_width=True):
                st.session_state["chat_confirm_clear"] = False
                st.rerun()

    # ── Chat window ──
    with st.container():
        if messages:
            st.markdown(_chat_bubble_html(messages), unsafe_allow_html=True)
        else:
            mode_hint = (
                "🧠 RAG mode active — only the most relevant chunks will be sent to Gemini."
                if current_mode == "rag"
                else "⚡ Gemini full-context mode — entire content sent on every message."
            )
            st.markdown(
                f'<div style="background:{"#0a0f1a" if not is_light else "#f0faf9"};'
                f'border:1px dashed {"#1e2a3a" if not is_light else "#99d6cf"};'
                f'border-radius:12px;padding:40px 20px;text-align:center;'
                f'color:{"#334155" if not is_light else "#78716c"};'
                f'font-size:.88rem;margin-bottom:16px;">'
                f'💬 &nbsp;Start the conversation — ask anything about your indexed content.'
                f'<br><span style="font-size:.75rem;opacity:.7;margin-top:6px;display:block;">{mode_hint}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )

        inp_col, btn_col = st.columns([8, 1])
        with inp_col:
            user_input = st.text_input(
                "Message",
                key="chat_input",
                placeholder="Ask a follow-up question…",
                label_visibility="collapsed",
            )
        with btn_col:
            send = st.button("➤", key="chat_send_btn", use_container_width=True, help="Send")

    # ── Send message ──
    if send and user_input.strip():
        ts = datetime.now().strftime("%H:%M")
        messages.append({"role": "user", "content": user_input.strip(), "ts": ts})

        history_window = messages[-20:]
        conversation_context = "\n".join(
            f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}"
            for m in history_window[:-1]
        )

        with st.spinner("Thinking…"):
            if current_mode == "rag" and "rag_index" in st.session_state:
                api_key = open("Gemini_API", "r").read().strip()
                ai_reply, related = generate_rag_response(
                    rag=st.session_state["rag_index"],
                    question=user_input.strip(),
                    api_key=api_key,
                    history=conversation_context,
                    k=5,
                )
            else:
                ai_reply, related = generate_chat_response(
                    context=context,
                    question=user_input.strip(),
                    history=conversation_context,
                )

        messages.append({
            "role": "assistant",
            "content": ai_reply,
            "ts": datetime.now().strftime("%H:%M"),
            "related": related,
        })
        st.session_state["chat_messages"] = messages

        # Persist to DB
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        sources = ", ".join(filter(None, [
            ", ".join(st.session_state.get("urls", [])),
            ", ".join(st.session_state.get("docs", [])),
        ]))
        cur.execute("INSERT INTO history VALUES (?,?,?,?,?)",
                    (timestamp, sources, user_input.strip(), ai_reply, summary))
        conn.commit()

        st.rerun()

# HISTORY PANEL
def render_history_panel():
    st.markdown('<hr class="riq-divider">', unsafe_allow_html=True)
    st.markdown('<div class="riq-card-title">Session History</div>', unsafe_allow_html=True)
    hist = get_history(limit=25)
    hist.columns = ["Timestamp", "Sources", "Question", "Answer", "Summary"]
    if not hist.empty:
        for _, row in hist.iterrows():
            with st.expander(f"{row['Timestamp']}  —  {row['Question'][:80]}"):
                st.markdown(f"**Question:** {row['Question']}")
                st.markdown("**Answer:**")
                st.markdown(
                    f'<div class="riq-answer-box" style="font-size:.88rem">{row["Answer"]}</div>',
                    unsafe_allow_html=True,
                )
                st.markdown(f"**Sources:** `{row['Sources']}`")
    else:
        st.info("No query history available for this session.")