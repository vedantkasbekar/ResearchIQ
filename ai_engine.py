# ai_engine.py
# Gemini AI setup and all AI-powered functions:
# prompt engineering, response generation, summarization.

import google.generativeai as genai

# ── Gemini configuration ──
api_key = open("Gemini_API", "r").read().strip()
genai.configure(api_key=api_key)

gen_config = {
    "temperature": 0.4,
    "top_p": 1,
    "top_k": 32,
    "max_output_tokens": 4096,
}
import json
import re

# PROMPT BUILDER
def create_role_based_prompt(context: str, question: str) -> str:
    system_prompt = (
        "You are a rigorous and highly capable research assistant. "
        "Your responses must be precise, evidence-based, and grounded strictly in the provided context. "
        "Where context is insufficient, state that clearly rather than speculating. "
        "Maintain a formal, academic tone. Structure your answer with clear reasoning."
    )
    related_instructions = (
        "\n\nAfter your answer, append a JSON block with relevant references. "
        "Include any article, paper, website, or resource that is relevant to the question or topic — "
        "this includes news articles, blog posts, Wikipedia pages, research papers, official docs, or any "
        "publicly accessible URL that a reader would find useful. "
        "If the user explicitly asks for references, articles, or links, you MUST include them. "
        "The only hard rule: do NOT fabricate URLs. Only include URLs you are confident actually exist. "
        "When in doubt about an exact URL, use the homepage or search URL of the source "
        "(e.g. https://en.wikipedia.org/wiki/Topic, https://www.nature.com, https://arxiv.org). "
        "Aim for 2–5 references whenever the topic has any publicly available coverage. "
        "Only output an empty array if the topic is so niche that no relevant public resource exists: "
        "<<<RELATED_ARTICLES\n[]\nRELATED_ARTICLES>>>\n\n"
        "Format exactly like this — no extra text between the delimiters:\n\n"
        "<<<RELATED_ARTICLES\n"
        "[\n"
        '  {"title": "Full article title", "url": "https://...", "reason": "One sentence why this is relevant"},\n'
        '  ...\n'
        "]\n"
        "RELATED_ARTICLES>>>"
    )
    return (
        f"SYSTEM:\n{system_prompt}\n\n"
        f"USER:\nContext:\n{context.strip()}\n\nQuestion:\n{question.strip()}\n\n"
        f"ASSISTANT:\nAnswer:{related_instructions}"
    )


# RESPONSE GENERATION  — returns (answer_text, related_articles)
def _parse_response(raw: str) -> tuple:
    """
    Split raw Gemini output into (answer_text, related_articles_list).
    related_articles_list is a list of dicts with keys: title, url, reason.
    Returns (raw, []) on any parse failure so the answer is never lost.
    """
    pattern = r"<<<RELATED_ARTICLES\s*(.*?)\s*RELATED_ARTICLES>>>"
    match = re.search(pattern, raw, re.DOTALL)
    if not match:
        return raw.strip(), []

    answer = raw[:match.start()].strip()
    json_str = match.group(1).strip()
    try:
        articles = json.loads(json_str)
        if not isinstance(articles, list):
            articles = []
        # Validate each entry has required keys and non-empty URL
        valid = []
        for a in articles:
            if (
                isinstance(a, dict)
                and a.get("title", "").strip()
                and a.get("url", "").strip().startswith("http")
                and a.get("reason", "").strip()
            ):
                valid.append(a)
        return answer, valid
    except (json.JSONDecodeError, ValueError):
        return answer, []

def generate_ai_response(context: str, question: str) -> tuple:
    """
    Returns (answer: str, related_articles: list[dict]).
    related_articles entries: {"title": str, "url": str, "reason": str}
    """
    prompt = create_role_based_prompt(context, question)
    model = genai.GenerativeModel("models/gemini-2.5-flash", generation_config=gen_config)
    raw = model.generate_content(prompt).text.strip()
    return _parse_response(raw)

# SUMMARIZATION
def summarize_articles(context: str) -> str:
    prompt = (
        "You are a research analyst. Produce a structured, formal summary of the following content. "
        "Use clear bullet points grouped by theme. Be concise but comprehensive.\n\n"
        + context
    )
    model = genai.GenerativeModel("models/gemini-2.5-flash", generation_config=gen_config)
    return model.generate_content(prompt).text.strip()

# CHAT RESPONSE  (conversation-aware) — returns (answer, related_articles)
def generate_chat_response(context: str, question: str, history: str = "") -> tuple:
    """
    Returns (answer: str, related_articles: list[dict]).
    """
    system_prompt = (
        "You are a rigorous and highly capable research assistant engaged in a running conversation. "
        "Your responses must be precise, evidence-based, and grounded strictly in the provided context. "
        "You have access to the conversation history below — use it to give coherent, contextually-aware "
        "follow-up answers. If the user refers to something mentioned earlier in the conversation, "
        "acknowledge and build on it. Where context is insufficient, state that clearly. "
        "Maintain a formal but conversational tone."
    )
    related_instructions = (
        "\n\nAfter your answer, append a JSON block with relevant references. "
        "Include any article, paper, website, or resource that is relevant to the question or topic — "
        "this includes news articles, blog posts, Wikipedia pages, research papers, official docs, or any "
        "publicly accessible URL that a reader would find useful. "
        "If the user explicitly asks for references, articles, or links, you MUST include them. "
        "The only hard rule: do NOT fabricate URLs. Only include URLs you are confident actually exist. "
        "When in doubt about an exact URL, use the homepage or search URL of the source "
        "(e.g. https://en.wikipedia.org/wiki/Topic, https://www.nature.com, https://arxiv.org). "
        "Aim for 2–5 references whenever the topic has any publicly available coverage. "
        "Only output an empty array if the topic is so niche that no relevant public resource exists: "
        "<<<RELATED_ARTICLES\n[]\nRELATED_ARTICLES>>>\n\n"
        "Format exactly like this — no extra text between the delimiters:\n\n"
        "<<<RELATED_ARTICLES\n"
        "[\n"
        '  {"title": "Full article title", "url": "https://...", "reason": "One sentence why this is relevant"},\n'
        '  ...\n'
        "]\n"
        "RELATED_ARTICLES>>>"
    )
    history_block = f"\n\nCONVERSATION HISTORY:\n{history.strip()}" if history.strip() else ""
    prompt = (
        f"SYSTEM:\n{system_prompt}\n\n"
        f"RESEARCH CONTEXT:\n{context.strip()}"
        f"{history_block}\n\n"
        f"USER:\n{question.strip()}\n\n"
        f"ASSISTANT:\nAnswer:{related_instructions}"
    )
    model = genai.GenerativeModel("models/gemini-2.5-flash", generation_config=gen_config)
    raw = model.generate_content(prompt).text.strip()
    return _parse_response(raw)