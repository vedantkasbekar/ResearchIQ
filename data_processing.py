# data_processing.py
# Core application logic:
# - Document / URL content extraction
# - SQLite database management
# - PDF export
# - Audio generation
# - Chart / visualization data helpers

import sqlite3
import re
import random
import requests
from io import BytesIO
from datetime import datetime
import pandas as pd
import plotly.express as px
from gtts import gTTS
from PyPDF2 import PdfReader
import docx
from langchain_community.document_loaders import UnstructuredURLLoader
from deep_translator import GoogleTranslator

# LANGUAGE MAP  (display name → Google Translate language code)
LANGUAGES = {
    "Afrikaans": "af", "Albanian": "sq", "Amharic": "am", "Arabic": "ar",
    "Armenian": "hy", "Azerbaijani": "az", "Basque": "eu", "Belarusian": "be",
    "Bengali": "bn", "Bosnian": "bs", "Bulgarian": "bg", "Catalan": "ca",
    "Cebuano": "ceb", "Chinese (Simplified)": "zh-CN", "Chinese (Traditional)": "zh-TW",
    "Corsican": "co", "Croatian": "hr", "Czech": "cs", "Danish": "da",
    "Dutch": "nl", "English": "en", "Esperanto": "eo", "Estonian": "et",
    "Finnish": "fi", "French": "fr", "Frisian": "fy", "Galician": "gl",
    "Georgian": "ka", "German": "de", "Greek": "el", "Gujarati": "gu",
    "Haitian Creole": "ht", "Hausa": "ha", "Hawaiian": "haw", "Hebrew": "iw",
    "Hindi": "hi", "Hmong": "hmn", "Hungarian": "hu", "Icelandic": "is",
    "Igbo": "ig", "Indonesian": "id", "Irish": "ga", "Italian": "it",
    "Japanese": "ja", "Javanese": "jw", "Kannada": "kn", "Kazakh": "kk",
    "Khmer": "km", "Korean": "ko", "Kurdish": "ku", "Kyrgyz": "ky",
    "Lao": "lo", "Latin": "la", "Latvian": "lv", "Lithuanian": "lt",
    "Luxembourgish": "lb", "Macedonian": "mk", "Malagasy": "mg", "Malay": "ms",
    "Malayalam": "ml", "Maltese": "mt", "Maori": "mi", "Marathi": "mr",
    "Mongolian": "mn", "Myanmar (Burmese)": "my", "Nepali": "ne", "Norwegian": "no",
    "Nyanja (Chichewa)": "ny", "Pashto": "ps", "Persian": "fa", "Polish": "pl",
    "Portuguese": "pt", "Punjabi": "pa", "Romanian": "ro", "Russian": "ru",
    "Samoan": "sm", "Scots Gaelic": "gd", "Serbian": "sr", "Sesotho": "st",
    "Shona": "sn", "Sindhi": "sd", "Sinhala": "si", "Slovak": "sk",
    "Slovenian": "sl", "Somali": "so", "Spanish": "es", "Sundanese": "su",
    "Swahili": "sw", "Swedish": "sv", "Tagalog (Filipino)": "tl", "Tajik": "tg",
    "Tamil": "ta", "Telugu": "te", "Thai": "th", "Turkish": "tr",
    "Ukrainian": "uk", "Urdu": "ur", "Uzbek": "uz", "Vietnamese": "vi",
    "Welsh": "cy", "Xhosa": "xh", "Yiddish": "yi", "Yoruba": "yo",
    "Zulu": "zu",
}

def translate_text(text: str, target_lang_code: str) -> str:
    """
    Translate text to the target language using deep-translator (no AI).
    Splits long text into chunks to stay within the 5000-char API limit.
    Returns original text on any failure.
    """
    if not text.strip() or target_lang_code == "en":
        return text
    try:
        # GoogleTranslator has a 5000-char limit per call — chunk if needed
        chunk_size = 4500
        chunks = [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]
        translated_chunks = [
            GoogleTranslator(source="auto", target=target_lang_code).translate(chunk)
            for chunk in chunks
        ]
        return " ".join(translated_chunks)
    except Exception as e:
        return f"[Translation error: {e}]\n\n{text}"

# DATABASE
conn = sqlite3.connect("article_history.db", check_same_thread=False)
cur = conn.cursor()
cur.execute("""
    CREATE TABLE IF NOT EXISTS history (
        timestamp TEXT, urls TEXT, question TEXT, answer TEXT, summary TEXT
    )""")
conn.commit()

def save_to_history(timestamp: str, sources: str, query: str, answer: str, summary: str):
    cur.execute(
        "INSERT INTO history VALUES (?,?,?,?,?)",
        (timestamp, sources, query, answer, summary),
    )
    conn.commit()

def get_history(limit: int = 25) -> pd.DataFrame:
    return pd.read_sql(
        f"SELECT * FROM history ORDER BY timestamp DESC LIMIT {limit}", conn
    )

def get_history_count() -> int:
    return pd.read_sql("SELECT COUNT(*) as n FROM history", conn).iloc[0]["n"]

# DOCUMENT TEXT EXTRACTION
def extract_text_from_pdf(file) -> str:
    reader = PdfReader(file)
    return "".join(page.extract_text() or "" for page in reader.pages)


def extract_text_from_docx(file) -> str:
    d = docx.Document(file)
    return "\n".join(p.text for p in d.paragraphs)

def extract_text_from_txt(file) -> str:
    return file.read().decode("utf-8")

def extract_text_from_uploaded_files(files) -> str:
    docs = []
    for f in files:
        fname = f.name.lower()
        try:
            if fname.endswith(".pdf"):
                docs.append(extract_text_from_pdf(f))
            elif fname.endswith(".txt"):
                docs.append(extract_text_from_txt(f))
            elif fname.endswith(".docx"):
                docs.append(extract_text_from_docx(f))
        except Exception as e:
            docs.append(f"[Could not extract {f.name}: {e}]")
    return "\n\n".join(docs)

# URL + FILE CONTENT LOADER
def load_content(urls: tuple, uploaded_files) -> str:
    """Load and merge text from URLs and uploaded file objects."""
    url_text = ""
    valid = [u for u in urls if u.strip()]
    if valid:
        loader = UnstructuredURLLoader(urls=valid)
        docs = loader.load()
        url_text = "\n\n".join(d.page_content for d in docs)

    docs_text = extract_text_from_uploaded_files(uploaded_files) if uploaded_files else ""
    return "\n\n".join(x for x in [url_text, docs_text] if x.strip())

def load_content_with_counts(urls: tuple, uploaded_files):
    """
    Load text from URLs and uploaded files.
    Returns (merged_text, url_word_counts) where url_word_counts is
    a dict mapping each URL to the number of words extracted from it.
    """
    url_word_counts = {}
    url_texts = []
    valid = [u for u in urls if u.strip()]

    if valid:
        loader = UnstructuredURLLoader(urls=valid)
        docs = loader.load()
        # Build mapping from source URL -> combined text
        source_map = {}
        for d in docs:
            src = d.metadata.get("source", "")
            source_map.setdefault(src, []).append(d.page_content)

        for u in valid:
            text = "\n\n".join(source_map.get(u, []))
            url_word_counts[u] = len(text.split()) if text.strip() else 0
            if text.strip():
                url_texts.append(text)

    docs_text = extract_text_from_uploaded_files(uploaded_files) if uploaded_files else ""
    all_parts = url_texts + ([docs_text] if docs_text.strip() else [])
    merged = "\n\n".join(all_parts)
    return merged, url_word_counts

# AUDIO GENERATION
def generate_audio(text: str) -> BytesIO:
    tts = gTTS(text)
    buf = BytesIO()
    tts.write_to_fp(buf)
    buf.seek(0)
    return buf

# VISUALIZATION DATA HELPERS
def _get_plot_theme() -> dict:
    """Return Plotly layout theme matching current app theme (dark/light)."""
    import streamlit as st
    is_light = st.session_state.get("theme", "dark") == "light"
    if is_light:
        return dict(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#f0faf9",
            font=dict(color="#44403c", family="Inter"),
            xaxis=dict(gridcolor="#d6cfc2", linecolor="#c9bfa8", zeroline=False),
            yaxis=dict(gridcolor="#d6cfc2", linecolor="#c9bfa8", zeroline=False),
        )
    return dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#0d1420",
        font=dict(color="#94a3b8", family="Inter"),
        xaxis=dict(gridcolor="#1e2a3a", linecolor="#1e2a3a", zeroline=False),
        yaxis=dict(gridcolor="#1e2a3a", linecolor="#1e2a3a", zeroline=False),
    )

# Keep PLOT_THEME as a static fallback (dark); live charts use _get_plot_theme()
PLOT_THEME = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="#0d1420",
    font=dict(color="#94a3b8", family="Inter"),
    xaxis=dict(gridcolor="#1e2a3a", linecolor="#1e2a3a"),
    yaxis=dict(gridcolor="#1e2a3a", linecolor="#1e2a3a"),
)

def extract_topic_frequency(context: str) -> dict:
    topics = [
        "climate", "economy", "health", "policy", "technology", "education",
        "energy", "security", "finance", "research", "market", "science",
    ]
    cl = context.lower()
    return {t.capitalize(): cl.count(t) for t in topics if cl.count(t) > 0}

def extract_timeline(context: str) -> pd.DataFrame:
    dates = pd.date_range(end=datetime.today().date(), periods=7)
    return pd.DataFrame({"Date": dates, "Mentions": [random.randint(2, 18) for _ in range(7)]})

def detect_visualization_need(text: str):
    lo = text.lower()
    if any(k in lo for k in ["trend", "over time", "timeline", "increase", "decrease", "growth"]):
        return True, "line"
    if any(k in lo for k in ["frequency", "most common", "top topics", "counts"]):
        return True, "bar"
    if any(k in lo for k in ["distribution", "proportion", "percentage", "breakdown"]):
        return True, "pie"
    if any(k in lo for k in ["table", "compare", "comparison"]):
        return True, "table"
    if len(re.findall(r"\b\d+\b", lo)) >= 4:
        return True, "bar"
    return False, ""

def build_chart_figure(context: str, vis_type: str):
    """Return a Plotly figure (or None) based on vis_type."""
    import streamlit as st
    is_light = st.session_state.get("theme", "dark") == "light"
    pt = _get_plot_theme()

    dark_scale  = ["#1e3a5f", "#2563eb", "#60a5fa"]
    light_scale = ["#99d6cf", "#0d9488", "#0f766e"]
    bar_scale   = light_scale if is_light else dark_scale

    dark_palette  = ["#2563eb","#0ea5e9","#6366f1","#8b5cf6","#ec4899","#f59e0b","#10b981","#ef4444"]
    light_palette = ["#0d9488","#d97706","#4f46e5","#db2777","#16a34a","#ea580c","#7c3aed","#0284c7"]
    palette = light_palette if is_light else dark_palette

    freq = extract_topic_frequency(context)

    if vis_type == "bar" and freq:
        df = pd.DataFrame({"Topic": list(freq.keys()), "Mentions": list(freq.values())})
        fig = px.bar(df, x="Topic", y="Mentions", color="Mentions",
                     color_continuous_scale=bar_scale, text="Mentions")
        fig.update_layout(**pt, coloraxis_showscale=False, margin=dict(t=20, b=20))
        fig.update_traces(textposition="outside",
                          textfont_color="#0f766e" if is_light else "#60a5fa")
        return fig

    if vis_type == "pie" and freq:
        df = pd.DataFrame({"Topic": list(freq.keys()), "Mentions": list(freq.values())})
        fig = px.pie(df, names="Topic", values="Mentions",
                     color_discrete_sequence=palette, hole=0.4)
        fig.update_layout(**pt, margin=dict(t=20, b=20))
        return fig

    if vis_type == "line":
        df = extract_timeline(context)
        line_color = "#0d9488" if is_light else "#2563eb"
        fig = px.line(df, x="Date", y="Mentions", markers=True,
                      color_discrete_sequence=[line_color])
        fig.update_layout(**pt, margin=dict(t=20, b=20))
        fig.update_traces(line_width=2, marker_size=7)
        return fig

    if vis_type == "table" and freq:
        return pd.DataFrame({"Topic": list(freq.keys()), "Mentions": list(freq.values())})

    return None

def build_summary_bar_figure(context: str):
    """Return horizontal bar Plotly figure for summary content analysis (or None)."""
    import streamlit as st
    is_light = st.session_state.get("theme", "dark") == "light"
    pt = _get_plot_theme()
    dark_scale  = ["#1e3a5f", "#2563eb", "#60a5fa"]
    light_scale = ["#99d6cf", "#0d9488", "#0f766e"]
    bar_scale   = light_scale if is_light else dark_scale

    freq = extract_topic_frequency(context)
    if not freq:
        return None, None
    df = pd.DataFrame({"Topic": list(freq.keys()), "Mentions": list(freq.values())})
    if len(freq) >= 3:
        fig = px.bar(
            df.sort_values("Mentions", ascending=True),
            x="Mentions", y="Topic", orientation="h",
            color="Mentions",
            color_continuous_scale=bar_scale,
            text="Mentions",
        )
        fig.update_layout(**pt, coloraxis_showscale=False,
                          margin=dict(t=10, b=10, l=0, r=0), height=260)
        fig.update_traces(textposition="outside",
                          textfont_color="#0f766e" if is_light else "#60a5fa")
        return "chart", fig
    return "table", df

# LOTTIE LOADER
def load_lottie(url: str):
    try:
        r = requests.get(url, timeout=5)
        if r.status_code == 200:
            return r.json()
    except Exception:
        pass
    return None