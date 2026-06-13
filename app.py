# Run this file: streamlit run app.py
# Main Streamlit entry point for ResearchIQ.
# Responsibilities:
# - Page config
# - Sidebar (source inputs, upload, controls)
# - Orchestrates all UI sections via ui_components
# - Calls data_processing for content loading

import warnings
warnings.filterwarnings("ignore", message=".*torch.classes.*")

import streamlit as st
from datetime import datetime

from data_processing import load_content, load_content_with_counts, conn, cur
from credibility import score_urls, average_score
from dashboard import render_dashboard
from ui_components import (
    inject_global_styles,
    render_header,
    render_metrics,
    render_summary_section,
    render_query_section,
    render_history_panel,
    setup_gemini_api_key,
)

# PAGE CONFIG  (must be the very first Streamlit call)
st.set_page_config(
    page_title="ResearchIQ — Intelligent Research Assistant",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Initialise theme (default: dark) ──
if "theme" not in st.session_state:
    st.session_state["theme"] = "dark"

# ── Inject CSS theme (passes current theme) ──
inject_global_styles(st.session_state["theme"])

# SIDEBAR
with st.sidebar:
    # ── Theme toggle ──
    is_dark = st.session_state["theme"] == "dark"
    theme_label = "☀️  Light" if is_dark else "🌙  Dark"
    col_t1, col_t2 = st.columns([1, 1])
    with col_t1:
        if st.button(theme_label, use_container_width=True, key="theme_toggle_btn",
                     help="Toggle theme"):
            st.session_state["theme"] = "light" if is_dark else "dark"
            st.rerun()
    with col_t2:
        if st.button("🔄 Reset", use_container_width=True, key="reset_sidebar_btn",
                     help="Reset app"):
            st.session_state.clear()
            st.rerun()

    st.markdown('<hr style="border-color:#1e2a3a;margin:6px 0">', unsafe_allow_html=True)

    # ── Gemini API Key Input (Compact) ──
    st.markdown('<div style="font-size:.8rem;font-weight:600;margin-bottom:4px;">🔑 API Key</div>',
                unsafe_allow_html=True)
    api_key = setup_gemini_api_key()
    st.markdown('<hr style="border-color:#1e2a3a;margin:6px 0">', unsafe_allow_html=True)

    # ── Dashboard toggle (Aesthetic) ──
    st.markdown(
        '''<style>
        .dashboard-btn { 
            background: linear-gradient(135deg, #2563eb 0%, #1e40af 100%);
            border-radius: 8px;
            padding: 8px 12px;
            text-align: center;
            font-weight: 600;
            font-size: .9rem;
            cursor: pointer;
            transition: all .2s;
        }
        .dashboard-btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 4px 12px rgba(37,99,235,0.3);
        }
        </style>''',
        unsafe_allow_html=True,
    )
    if st.button("📊 Dashboard", use_container_width=True, key="dashboard_btn",
                 help="View session analytics"):
        st.session_state["show_dashboard"] = not st.session_state.get("show_dashboard", False)

    st.markdown('<hr style="border-color:#1e2a3a;margin:6px 0">', unsafe_allow_html=True)

    # ── URL Sources (Thin slider) ──
    st.markdown('<div style="font-size:.8rem;font-weight:600;margin-bottom:4px;">📡 Sources</div>',
                unsafe_allow_html=True)
    st.markdown('''<style>
    .stSlider > div > div > div > div {
        height: 3px !important;
    }
    </style>''', unsafe_allow_html=True)
    num_urls = st.slider("URLs", 1, 8, 2, label_visibility="collapsed")
    urls = []
    for i in range(num_urls):
        u = st.text_input(f"URL {i+1}", key=f"url_{i}", placeholder="https://...",
                          label_visibility="collapsed")
        urls.append(u)

    st.markdown('<hr style="border-color:#1e2a3a;margin:6px 0">', unsafe_allow_html=True)

    # ── Document Upload (Compact) ──
    st.markdown('<div style="font-size:.8rem;font-weight:600;margin-bottom:4px;">📄 Documents</div>',
                unsafe_allow_html=True)
    uploaded_files = st.file_uploader(
        "Attach documents",
        type=["pdf", "txt", "docx"],
        accept_multiple_files=True,
        help="PDF, TXT, DOCX",
        label_visibility="collapsed",
    )

    st.markdown('<hr style="border-color:#1e2a3a;margin:6px 0">', unsafe_allow_html=True)

    # ── Action Buttons ──
    col1, col2 = st.columns(2)
    with col1:
        process_btn = st.button("🔍 Analyse", use_container_width=True)
    with col2:
        if st.button("Clear", use_container_width=True):
            st.session_state.clear()
            st.rerun()

    st.markdown('<hr style="border-color:#1e2a3a;margin:6px 0">', unsafe_allow_html=True)
    show_history = st.checkbox("📜 History", label_visibility="collapsed")

    # ── Active Source Chips with credibility scores ──
    active_urls = [u for u in urls if u.strip()]
    url_word_counts = st.session_state.get("url_word_counts", {})

    def _resolve_wc(r_url: str) -> int | None:
        """Look up word count tolerating minor URL variations (trailing slash, scheme)."""
        if r_url in url_word_counts:
            return url_word_counts[r_url]
        # Normalize: strip trailing slash, try with/without https://
        stripped = r_url.rstrip("/")
        for key in url_word_counts:
            if key.rstrip("/") == stripped:
                return url_word_counts[key]
        # Last resort: match by shared suffix (handles scheme mismatch)
        for key in url_word_counts:
            if key.rstrip("/").endswith(stripped.lstrip("https://").lstrip("http://")) \
               or stripped.rstrip("/").endswith(key.rstrip("/").lstrip("https://").lstrip("http://")):
                return url_word_counts[key]
        return None

    if active_urls or uploaded_files:
        st.markdown("**Active Sources**")
        if active_urls:
            cred_results = score_urls(active_urls)
            # Cache scores for KPI use
            st.session_state["cred_results"] = cred_results
            already_analysed = bool(url_word_counts)
            for r in cred_results:
                domain = r.domain[:26]
                wc = _resolve_wc(r.url)

                # Word-count badge — three states:
                #  • green  : analysed, words extracted
                #  • orange : analysed, but 0 words (load failed)
                #  • grey   : not yet analysed
                if wc is not None and wc > 0:
                    wc_badge = (
                        f'<span style="display:inline-flex;align-items:center;gap:3px;'
                        f'background:#052e16;border:1px solid #166534;'
                        f'border-radius:20px;padding:2px 9px;font-size:.68rem;'
                        f'font-weight:700;color:#4ade80;margin-left:5px;" '
                        f'title="{wc:,} words extracted from this source">'
                        f'📝 {wc:,} words</span>'
                    )
                elif wc == 0 and already_analysed:
                    wc_badge = (
                        f'<span style="display:inline-flex;align-items:center;gap:3px;'
                        f'background:#2c1a00;border:1px solid #92400e;'
                        f'border-radius:20px;padding:2px 9px;font-size:.68rem;'
                        f'font-weight:700;color:#fbbf24;margin-left:5px;" '
                        f'title="No words could be extracted from this URL">'
                        f'⚠️ 0 words</span>'
                    )
                else:
                    wc_badge = (
                        f'<span style="display:inline-flex;align-items:center;gap:3px;'
                        f'background:#1e2a3a;border:1px solid #334155;'
                        f'border-radius:20px;padding:2px 9px;font-size:.68rem;'
                        f'font-weight:600;color:#64748b;margin-left:5px;" '
                        f'title="Click Analyse to extract word count">'
                        f'📝 not analysed</span>'
                    )

                st.markdown(
                    f'<div style="margin:4px 0 2px;">'
                    f'<span class="riq-chip">🔗 {domain}</span>'
                    f'<span style="display:inline-flex;align-items:center;gap:4px;'
                    f'background:{r.color}18;border:1px solid {r.color}55;'
                    f'border-radius:20px;padding:2px 9px;font-size:.7rem;'
                    f'font-weight:700;color:{r.color};margin-left:5px;">'
                    f'{r.total}% {r.grade}'
                    f'</span></div>'
                    f'<div style="margin:2px 0 4px 2px;">{wc_badge}</div>',
                    unsafe_allow_html=True,
                )

        for f in (uploaded_files or []):
            st.markdown(f'<span class="riq-chip green">📄 {f.name}</span>', unsafe_allow_html=True)

# HEADER BANNER
render_header()

# DASHBOARD  (toggle via sidebar button)
if st.session_state.get("show_dashboard", False):
    render_dashboard()
    st.stop()

# PROCESS CONTENT  (on "Analyse" click)
if process_btn:
    with st.spinner("Retrieving and indexing content — please wait..."):
        context_text, url_word_counts = load_content_with_counts(tuple(urls), uploaded_files or [])

    if context_text.strip():
        st.session_state.update({
            "context": context_text,
            "urls": urls,
            "docs": [f.name for f in (uploaded_files or [])],
            "summary": None,
            "url_word_counts": url_word_counts,
        })
        st.success("Content successfully indexed. You may now generate a summary or submit queries.")
    else:
        st.error("No content could be retrieved. Please verify your sources and try again.")

# MAIN PANEL
if "context" in st.session_state and st.session_state["context"].strip():
    context = st.session_state["context"]

    # Metrics
    render_metrics(context)
    st.markdown('<hr class="riq-divider">', unsafe_allow_html=True)

    # Summary + audio
    render_summary_section(context)
    st.markdown('<hr class="riq-divider">', unsafe_allow_html=True)

    # Query + answer + PDF download + DB save
    render_query_section(
        context=context,
        conn=conn,
        cur=cur,
        summary=st.session_state.get("summary", ""),
    )

# HISTORY PANEL
if show_history:
    render_history_panel()