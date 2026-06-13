# dashboard.py
# Session Analytics Dashboard for ResearchIQ.
# Renders a full-screen overlay with:
# - KPI summary cards
# - Query frequency over time (line)
# - Top topics queried (horizontal bar)
# - Sources used (donut)
# - Recent queries table

import re
from collections import Counter
from datetime import datetime

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from data_processing import get_history, conn

def _is_light() -> bool:
    return st.session_state.get("theme", "dark") == "light"

def _theme() -> dict:
    if _is_light():
        return dict(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#f0faf9",
            font=dict(color="#44403c", family="Inter", size=12),
            xaxis=dict(gridcolor="#d6cfc2", linecolor="#c9bfa8", zeroline=False),
            yaxis=dict(gridcolor="#d6cfc2", linecolor="#c9bfa8", zeroline=False),
            margin=dict(t=24, b=24, l=16, r=16),
        )
    return dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#0d1420",
        font=dict(color="#94a3b8", family="Inter", size=12),
        xaxis=dict(gridcolor="#1e2a3a", linecolor="#1e2a3a", zeroline=False),
        yaxis=dict(gridcolor="#1e2a3a", linecolor="#1e2a3a", zeroline=False),
        margin=dict(t=24, b=24, l=16, r=16),
    )

def _bar_scale() -> list:
    return ["#99d6cf","#0d9488","#0f766e"] if _is_light() else ["#1e3a5f","#2563eb","#60a5fa"]

def _palette() -> list:
    if _is_light():
        return ["#0d9488","#d97706","#4f46e5","#db2777","#16a34a","#ea580c","#7c3aed","#0284c7"]
    return ["#2563eb","#0ea5e9","#6366f1","#8b5cf6","#ec4899","#f59e0b","#10b981","#ef4444"]

# Keep static refs for any external code that may reference them
_THEME      = {}   # resolved at call time via _theme()
_BLUE_SCALE = []   # resolved at call time via _bar_scale()
_PALETTE    = []   # resolved at call time via _palette()

# Research-domain keywords used for topic extraction
_TOPIC_KEYWORDS = [
    "climate", "economy", "health", "policy", "technology", "education",
    "energy", "security", "finance", "research", "market", "science",
    "data", "ai", "machine learning", "environment", "geopolitics",
    "trade", "inflation", "biotech", "cyber", "governance",
]


# DATA HELPERS
def _load_all_history() -> pd.DataFrame:
    """Return full history table; always columns: timestamp, urls, question, answer, summary."""
    try:
        df = pd.read_sql("SELECT * FROM history ORDER BY timestamp ASC", conn)
        df.columns = ["timestamp", "urls", "question", "answer", "summary"]
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        df = df.dropna(subset=["timestamp"])
        return df
    except Exception:
        return pd.DataFrame(columns=["timestamp", "urls", "question", "answer", "summary"])


def _extract_topics_from_questions(questions: pd.Series) -> Counter:
    blob = " ".join(questions.dropna().str.lower().tolist())
    counts = Counter()
    for kw in _TOPIC_KEYWORDS:
        n = len(re.findall(r"\b" + re.escape(kw) + r"\b", blob))
        if n:
            counts[kw.title()] = n
    return counts


def _parse_sources(urls_series: pd.Series) -> list[str]:
    """Flatten the comma-separated sources column into individual domain strings."""
    domains = []
    for cell in urls_series.dropna():
        for part in str(cell).split(","):
            part = part.strip()
            if not part:
                continue
            # Strip protocol + www, keep domain only
            part = re.sub(r"^https?://(www\.)?", "", part)
            domain = part.split("/")[0].strip()
            if domain:
                domains.append(domain[:40])
    return domains


def _query_frequency_by_day(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["Date", "Queries"])
    daily = (
        df.set_index("timestamp")
        .resample("D")
        .size()
        .reset_index()
    )
    daily.columns = ["Date", "Queries"]
    return daily


# CHART BUILDERS
def _chart_query_frequency(df: pd.DataFrame):
    daily = _query_frequency_by_day(df)
    if daily.empty or daily["Queries"].sum() == 0:
        return None
    fig = px.area(
        daily, x="Date", y="Queries",
        color_discrete_sequence=["#0d9488" if _is_light() else "#2563eb"],
        labels={"Queries": "Queries", "Date": ""},
    )
    line_c = "#0d9488" if _is_light() else "#2563eb"
    fill_c = "rgba(13,148,136,0.12)" if _is_light() else "rgba(37,99,235,0.15)"
    fig.update_traces(line_width=2, fillcolor=fill_c, line_color=line_c)
    fig.update_layout(**_theme(), height=220, showlegend=False)
    fig.update_xaxes(tickformat="%b %d")
    return fig


def _chart_top_topics(df: pd.DataFrame):
    counts = _extract_topics_from_questions(df["question"])
    if not counts:
        return None
    top = dict(counts.most_common(10))
    topic_df = (
        pd.DataFrame({"Topic": list(top.keys()), "Mentions": list(top.values())})
        .sort_values("Mentions", ascending=True)
    )
    fig = px.bar(
        topic_df, x="Mentions", y="Topic", orientation="h",
        color="Mentions",
        color_continuous_scale=_bar_scale(),
        text="Mentions",
    )
    fig.update_layout(**_theme(), coloraxis_showscale=False, height=max(220, len(top) * 32))
    fig.update_traces(textposition="outside",
                      textfont_color="#0f766e" if _is_light() else "#60a5fa")
    return fig


def _chart_sources_donut(df: pd.DataFrame):
    domains = _parse_sources(df["urls"])
    if not domains:
        return None
    counts = Counter(domains).most_common(8)
    labels = [c[0] for c in counts]
    values = [c[1] for c in counts]
    seg_line = "#faf7f2" if _is_light() else "#0d1420"
    txt_col  = "#44403c"  if _is_light() else "#94a3b8"
    ann_col  = "#0d9488"  if _is_light() else "#60a5fa"
    fig = go.Figure(go.Pie(
        labels=labels,
        values=values,
        hole=0.52,
        marker=dict(colors=_palette(), line=dict(color=seg_line, width=2)),
        textinfo="label+percent",
        textfont=dict(size=11, color=txt_col),
        hovertemplate="%{label}<br>%{value} session(s)<extra></extra>",
    ))
    fig.update_layout(
        **_theme(),
        height=260,
        showlegend=False,
        annotations=[dict(
            text=f"<b>{len(domains)}</b><br><span style='font-size:10px'>uses</span>",
            x=0.5, y=0.5, font_size=16, font_color=ann_col,
            showarrow=False,
        )],
    )
    return fig


def _chart_answer_length_trend(df: pd.DataFrame):
    """Average answer length (words) per day as a proxy for response depth."""
    if df.empty:
        return None
    temp = df.copy()
    temp["words"] = temp["answer"].dropna().apply(lambda x: len(str(x).split()))
    temp = temp.set_index("timestamp").resample("D")["words"].mean().reset_index()
    temp.columns = ["Date", "Avg Words"]
    temp = temp.dropna()
    if len(temp) < 2:
        return None
    depth_c = "#d97706" if _is_light() else "#0ea5e9"
    fig = px.line(
        temp, x="Date", y="Avg Words",
        color_discrete_sequence=[depth_c],
        markers=True,
        labels={"Avg Words": "Avg words / answer", "Date": ""},
    )
    fig.update_traces(line_width=2, marker_size=6)
    fig.update_layout(**_theme(), height=200, showlegend=False)
    fig.update_xaxes(tickformat="%b %d")
    return fig


# KPI CARDS HTML
def _kpi_html(label: str, value: str, sub: str = "", color: str = "#60a5fa") -> str:
    if _is_light():
        card_bg  = "#faf7f2"
        card_br  = "#e0d9ce"
        lbl_col  = "#78716c"
        sub_col  = "#a8a29e"
    else:
        card_bg  = "#0d1a2d"
        card_br  = "#1e3a5f"
        lbl_col  = "#475569"
        sub_col  = "#334155"
    return f"""
<div style="background:{card_bg};border:1px solid {card_br};border-top:2px solid {color};
            border-radius:10px;padding:18px 20px;text-align:center;min-width:0;">
  <div style="font-size:1.65rem;font-weight:700;color:{color};line-height:1.1;">{value}</div>
  <div style="font-size:.7rem;font-weight:600;letter-spacing:.1em;text-transform:uppercase;
              color:{lbl_col};margin-top:5px;">{label}</div>
  {f'<div style="font-size:.72rem;color:{sub_col};margin-top:3px;">{sub}</div>' if sub else ''}
</div>"""


# SECTION TITLE HTML
def _section_title(icon: str, text: str) -> str:
    txt_col   = "#78716c" if _is_light() else "#475569"
    bar_color = "#0d9488" if _is_light() else "#2563eb"
    return f"""
<div style="display:flex;align-items:center;gap:8px;margin:28px 0 10px;
            font-size:.7rem;font-weight:700;letter-spacing:.12em;
            text-transform:uppercase;color:{txt_col};">
  <span style="display:inline-block;width:3px;height:14px;
               background:{bar_color};border-radius:2px;"></span>
  {icon}&nbsp;{text}
</div>"""


# MAIN RENDER
def render_dashboard():
    """
    Renders the full session analytics dashboard.
    Call this from app.py when the Dashboard button is active.
    """
    df = _load_all_history()

    # ── Header ──────────────────────────────────────────────
    if _is_light():
        hdr_bg    = "linear-gradient(135deg,#faf7f2 0%,#f0faf9 55%,#fefce8 100%)"
        hdr_br    = "#99d6cf"
        acc_col   = "#0d9488"
        ttl_col   = "#1c1917"
        sub_col   = "#78716c"
    else:
        hdr_bg    = "linear-gradient(135deg,#0f1f3d 0%,#0d2137 60%,#071525 100%)"
        hdr_br    = "#1e3a5f"
        acc_col   = "#2563eb"
        ttl_col   = "#e2e8f0"
        sub_col   = "#475569"
    st.markdown(f"""
<div style="background:{hdr_bg};border:1px solid {hdr_br};border-radius:12px;
            padding:22px 32px;margin-bottom:24px;
            display:flex;align-items:center;gap:16px;">
  <div style="font-size:2rem;line-height:1;">📊</div>
  <div>
    <div style="font-size:.65rem;font-weight:700;letter-spacing:.14em;text-transform:uppercase;
                color:{acc_col};margin-bottom:4px;">ResearchIQ</div>
    <div style="font-size:1.35rem;font-weight:700;color:{ttl_col};
                font-family:'Merriweather',serif;letter-spacing:-.01em;">
      Session Analytics
    </div>
    <div style="font-size:.82rem;color:{sub_col};margin-top:2px;">
      Query patterns · Topic trends · Source activity
    </div>
  </div>
</div>""", unsafe_allow_html=True)

    # ── Empty state ─────────────────────────────────────────
    if df.empty:
        if _is_light():
            empty_bg = "#f0faf9"; empty_br = "#99d6cf"; empty_tx = "#78716c"
        else:
            empty_bg = "#0a0f1a"; empty_br = "#1e2a3a"; empty_tx = "#334155"
        st.markdown(f"""
<div style="background:{empty_bg};border:1px dashed {empty_br};border-radius:12px;
            padding:60px 20px;text-align:center;color:{empty_tx};font-size:.9rem;margin-top:12px;">
  📭 &nbsp;No session data yet — run some queries and come back here.
</div>""", unsafe_allow_html=True)
        return

    # ── KPI row ─────────────────────────────────────────────
    total_queries  = len(df)
    unique_sources = len(set(_parse_sources(df["urls"])))
    active_days    = df["timestamp"].dt.date.nunique()
    avg_q_per_day  = round(total_queries / max(active_days, 1), 1)

    if _is_light():
        c1, c2, c3, c4 = "#0d9488", "#d97706", "#4f46e5", "#16a34a"
    else:
        c1, c2, c3, c4 = "#2563eb", "#0ea5e9", "#6366f1", "#10b981"
    st.markdown(_section_title("🔢", "Overview"), unsafe_allow_html=True)
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(_kpi_html("Total Queries", str(total_queries),
                               sub="all time", color=c1), unsafe_allow_html=True)
    with k2:
        st.markdown(_kpi_html("Active Days", str(active_days),
                               sub="with queries", color=c2), unsafe_allow_html=True)
    with k3:
        st.markdown(_kpi_html("Avg / Day", str(avg_q_per_day),
                               sub="queries per day", color=c3), unsafe_allow_html=True)
    with k4:
        st.markdown(_kpi_html("Sources Used", str(unique_sources),
                               sub="unique domains", color=c4), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Row 1: Query frequency + Answer depth ────────────────
    st.markdown(_section_title("📈", "Query Frequency Over Time"), unsafe_allow_html=True)
    col_freq, col_depth = st.columns([3, 2])

    with col_freq:
        fig_freq = _chart_query_frequency(df)
        if fig_freq:
            st.plotly_chart(fig_freq, use_container_width=True, key="dash_freq")
        else:
            st.info("Not enough data for a frequency chart yet.")

    with col_depth:
        st.markdown(
            '<div style="font-size:.68rem;font-weight:600;letter-spacing:.09em;'
            'text-transform:uppercase;color:#475569;margin-bottom:6px;">'
            '📝 Avg Answer Depth</div>',
            unsafe_allow_html=True,
        )
        fig_depth = _chart_answer_length_trend(df)
        if fig_depth:
            st.plotly_chart(fig_depth, use_container_width=True, key="dash_depth")
        else:
            st.caption("Need at least 2 days of data.")

    # ── Row 2: Topics + Sources ──────────────────────────────
    st.markdown(_section_title("🏷️", "Top Topics Queried"), unsafe_allow_html=True)
    col_topics, col_sources = st.columns([3, 2])

    with col_topics:
        fig_topics = _chart_top_topics(df)
        if fig_topics:
            st.plotly_chart(fig_topics, use_container_width=True, key="dash_topics")
        else:
            st.info("No recognisable research topics found in query history.")

    with col_sources:
        st.markdown(
            '<div style="font-size:.68rem;font-weight:600;letter-spacing:.09em;'
            'text-transform:uppercase;color:#475569;margin-bottom:6px;">'
            '🌐 Sources Used</div>',
            unsafe_allow_html=True,
        )
        fig_sources = _chart_sources_donut(df)
        if fig_sources:
            st.plotly_chart(fig_sources, use_container_width=True, key="dash_sources")
        else:
            st.info("No source URLs recorded yet.")

    # ── Row 3: Recent queries table ──────────────────────────
    st.markdown(_section_title("🗂️", "Recent Queries"), unsafe_allow_html=True)
    recent = (
        df[["timestamp", "question", "urls"]]
        .sort_values("timestamp", ascending=False)
        .head(15)
        .copy()
    )
    recent["timestamp"] = recent["timestamp"].dt.strftime("%Y-%m-%d %H:%M")
    recent["urls"] = recent["urls"].apply(
        lambda x: ", ".join(
            re.sub(r"^https?://(www\.)?", "", p.strip()).split("/")[0]
            for p in str(x).split(",") if p.strip()
        )[:60] if pd.notna(x) else "—"
    )
    recent.columns = ["Time", "Question", "Sources"]

    st.dataframe(
        recent,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Time":     st.column_config.TextColumn("Time",     width="small"),
            "Question": st.column_config.TextColumn("Question", width="large"),
            "Sources":  st.column_config.TextColumn("Sources",  width="medium"),
        },
    )

    # ── Footer ───────────────────────────────────────────────
    st.markdown(
        f'<div style="text-align:right;font-size:.7rem;color:#1e2a3a;margin-top:18px;">'
        f'Generated {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}'
        f'</div>',
        unsafe_allow_html=True,
    )