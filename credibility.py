# credibility.py
# Offline source credibility scorer — no API calls.
# Score breakdown (max 100):
# Domain authority    40 pts  — curated tier list
# Publication recency 30 pts  — freshness of the URL path date
# Bias penalty        30 pts  — known-bias registry deduction
# Returns a CredibilityResult dataclass per URL.

from __future__ import annotations
import re
from dataclasses import dataclass, field
from urllib.parse import urlparse


# DOMAIN AUTHORITY TIERS  (40 pts max)
# Tier scores
_T1, _T2, _T3, _T4, _T5 = 40, 33, 26, 18, 10

_DOMAIN_TIERS: dict[str, int] = {
    # ── Tier 1 — Major academic / scientific / government ──
    "nature.com": _T1, "science.org": _T1, "cell.com": _T1,
    "thelancet.com": _T1, "nejm.org": _T1, "bmj.com": _T1,
    "pubmed.ncbi.nlm.nih.gov": _T1, "ncbi.nlm.nih.gov": _T1,
    "arxiv.org": _T1, "ssrn.com": _T1, "jstor.org": _T1,
    "scholar.google.com": _T1,
    "who.int": _T1, "cdc.gov": _T1, "nih.gov": _T1,
    "fda.gov": _T1, "europa.eu": _T1, "un.org": _T1,
    "worldbank.org": _T1, "imf.org": _T1, "oecd.org": _T1,
    "gov.uk": _T1, "australia.gov.au": _T1, "canada.ca": _T1,
    "usa.gov": _T1,

    # ── Tier 2 — Major broadsheets / wire services ──
    "reuters.com": _T2, "apnews.com": _T2, "bbc.com": _T2,
    "bbc.co.uk": _T2, "theguardian.com": _T2, "nytimes.com": _T2,
    "washingtonpost.com": _T2, "ft.com": _T2, "economist.com": _T2,
    "bloomberg.com": _T2, "wsj.com": _T2, "time.com": _T2,
    "theatlantic.com": _T2, "newyorker.com": _T2,
    "foreignaffairs.com": _T2, "foreignpolicy.com": _T2,
    "pnas.org": _T2, "science.sciencemag.org": _T2,
    "mit.edu": _T2, "stanford.edu": _T2, "harvard.edu": _T2,
    "ox.ac.uk": _T2, "cam.ac.uk": _T2,
    "wikipedia.org": _T2,

    # ── Tier 3 — Reputable trade / specialist press ──
    "techcrunch.com": _T3, "wired.com": _T3, "arstechnica.com": _T3,
    "theverge.com": _T3, "technologyreview.com": _T3,
    "scientificamerican.com": _T3, "newscientist.com": _T3,
    "politico.com": _T3, "axios.com": _T3, "vox.com": _T3,
    "statista.com": _T3, "pewresearch.org": _T3,
    "brookings.edu": _T3, "rand.org": _T3, "cfr.org": _T3,
    "hbr.org": _T3, "mckinsey.com": _T3,
    "forbes.com": _T3, "businessinsider.com": _T3,
    "cnbc.com": _T3, "marketwatch.com": _T3,
    "healthline.com": _T3, "mayoclinic.org": _T3,
    "investopedia.com": _T3,

    # ── Tier 4 — General news / tabloid-adjacent ──
    "cnn.com": _T4, "nbcnews.com": _T4, "abcnews.go.com": _T4,
    "cbsnews.com": _T4, "usatoday.com": _T4,
    "huffpost.com": _T4, "vice.com": _T4,
    "msn.com": _T4, "yahoo.com": _T4,
    "medium.com": _T4, "substack.com": _T4,
    "independent.co.uk": _T4, "telegraph.co.uk": _T4,
    "express.co.uk": _T4, "mirror.co.uk": _T4,
    "nypost.com": _T4, "newsweek.com": _T4,
    "thehill.com": _T4, "realclearpolitics.com": _T4,

    # ── Tier 5 — Low-trust / partisan / entertainment ──
    "breitbart.com": _T5, "infowars.com": _T5,
    "naturalnews.com": _T5, "activistpost.com": _T5,
    "dailywire.com": _T5, "thegatewaypundit.com": _T5,
    "occupydemocrats.com": _T5, "addictinginfo.com": _T5,
    "buzzfeed.com": _T5, "dailymail.co.uk": _T5,
    "thesun.co.uk": _T5,
}

# TLD-level fallback scores when domain isn't in the list
_TLD_DEFAULTS: dict[str, int] = {
    ".gov": 35, ".edu": 33, ".ac.uk": 32, ".ac.": 30,
    ".org": 22, ".com": 18, ".net": 15, ".io": 14,
    ".co": 13, ".info": 10,
}


def _domain_score(domain: str) -> tuple[int, str]:
    """Return (score 0-40, label)."""
    d = domain.lower().lstrip("www.")
    if d in _DOMAIN_TIERS:
        score = _DOMAIN_TIERS[d]
        if score >= _T1:
            label = "Authoritative"
        elif score >= _T2:
            label = "High authority"
        elif score >= _T3:
            label = "Reputable"
        elif score >= _T4:
            label = "Mixed authority"
        else:
            label = "Low authority"
        return score, label

    # Sub-domain / path match (e.g. pubmed.ncbi.nlm.nih.gov)
    for known, score in _DOMAIN_TIERS.items():
        if d.endswith("." + known) or d == known:
            return score, "Reputable (sub-domain)"

    # TLD fallback
    for tld, score in _TLD_DEFAULTS.items():
        if tld in d:
            if score >= 30:
                label = "Government / academic"
            elif score >= 22:
                label = "Organisation"
            else:
                label = "General web"
            return score, label

    return 12, "Unknown domain"


# PUBLICATION DATE / RECENCY  (30 pts max)
_DATE_PATTERNS = [
    r"/(\d{4})/(\d{1,2})/(\d{1,2})/",   # /2024/03/15/
    r"/(\d{4})/(\d{1,2})/",              # /2024/03/
    r"[?&]date=(\d{4})-(\d{1,2})-(\d{1,2})",
    r"[?&]d=(\d{8})",                    # ?d=20240315
    r"-(\d{4})-(\d{1,2})-(\d{1,2})[/-]",
    r"(\d{4})(\d{2})(\d{2})",            # 20240315 in path
]

import datetime as _dt


def _recency_score(url: str) -> tuple[int, str]:
    """Return (score 0-30, label) based on year found in URL path."""
    for pat in _DATE_PATTERNS:
        m = re.search(pat, url)
        if m:
            try:
                year = int(m.group(1))
                if not (1990 <= year <= _dt.date.today().year):
                    continue
                age = _dt.date.today().year - year
                if age == 0:
                    return 30, "Published this year"
                elif age == 1:
                    return 26, "Published last year"
                elif age <= 3:
                    return 20, f"Published ~{age} years ago"
                elif age <= 6:
                    return 13, f"Published ~{age} years ago"
                elif age <= 10:
                    return 7, f"Published ~{age} years ago"
                else:
                    return 3, f"Published {age}+ years ago"
            except (ValueError, IndexError):
                continue

    # No date in URL — neutral / unknown
    return 18, "Date unknown"


# KNOWN BIAS REGISTRY  (30 pts max, deduct for bias)
# Values are deductions from 30 (so 0 = no penalty = full 30 pts)
_BIAS_DEDUCTIONS: dict[str, tuple[int, str]] = {
    # Neutral / factual — no deduction
    "reuters.com":          (0,  "Neutral / factual"),
    "apnews.com":           (0,  "Neutral / factual"),
    "bbc.com":              (2,  "Centre / light left"),
    "bbc.co.uk":            (2,  "Centre / light left"),
    "wikipedia.org":        (3,  "Centre (community-edited)"),
    "pnas.org":             (0,  "Peer-reviewed, non-partisan"),
    "nature.com":           (0,  "Peer-reviewed, non-partisan"),
    "science.org":          (0,  "Peer-reviewed, non-partisan"),
    "arxiv.org":            (0,  "Pre-print, non-partisan"),
    "who.int":              (2,  "Intergovernmental body"),
    "cdc.gov":              (0,  "US Federal health agency"),
    "nih.gov":              (0,  "US Federal research agency"),

    # Centre-left
    "nytimes.com":          (6,  "Centre-left"),
    "theguardian.com":      (7,  "Left-leaning"),
    "washingtonpost.com":   (6,  "Centre-left"),
    "huffpost.com":         (10, "Left"),
    "vox.com":              (8,  "Left-leaning"),
    "theatlantic.com":      (6,  "Centre-left"),
    "msnbc.com":            (11, "Left"),
    "cnn.com":              (8,  "Centre-left"),
    "occupydemocrats.com":  (18, "Hard left / partisan"),
    "addictinginfo.com":    (18, "Hard left / partisan"),

    # Centre-right
    "wsj.com":              (6,  "Centre-right (news) / Right (opinion)"),
    "economist.com":        (4,  "Centre / classical liberal"),
    "ft.com":               (4,  "Centre / pro-market"),
    "forbes.com":           (5,  "Centre-right / pro-business"),
    "telegraph.co.uk":      (7,  "Right-leaning"),
    "nypost.com":           (9,  "Right-leaning"),
    "foxnews.com":          (12, "Right"),
    "dailywire.com":        (13, "Right"),
    "thehill.com":          (5,  "Centre"),
    "realclearpolitics.com":(6,  "Centre-right aggregator"),

    # High bias / unreliable
    "breitbart.com":        (22, "Far-right / partisan"),
    "infowars.com":         (28, "Conspiracy / far-right"),
    "naturalnews.com":      (26, "Pseudoscience / far-right"),
    "thegatewaypundit.com": (22, "Far-right / low factual"),
    "activistpost.com":     (20, "Conspiratorial"),
    "dailymail.co.uk":      (12, "Right-leaning / tabloid"),
    "thesun.co.uk":         (14, "Right / tabloid"),
    "mirror.co.uk":         (11, "Left / tabloid"),
    "express.co.uk":        (12, "Right / tabloid"),
}


def _bias_score(domain: str) -> tuple[int, str]:
    """Return (score 0-30, label). 30 = no known bias."""
    d = domain.lower().lstrip("www.")
    if d in _BIAS_DEDUCTIONS:
        deduct, label = _BIAS_DEDUCTIONS[d]
        return max(0, 30 - deduct), label
    for known, (deduct, label) in _BIAS_DEDUCTIONS.items():
        if d.endswith("." + known):
            return max(0, 30 - deduct), label
    # Unknown domain — mild uncertainty
    return 22, "Bias unknown"


# RESULT DATACLASS
@dataclass
class CredibilityResult:
    url: str
    domain: str
    total: int                   # 0-100
    authority_score: int         # 0-40
    authority_label: str
    recency_score: int           # 0-30
    recency_label: str
    bias_score: int              # 0-30
    bias_label: str
    grade: str = field(init=False)
    color: str = field(init=False)

    def __post_init__(self):
        if self.total >= 80:
            self.grade = "A"
            self.color = "#22c55e"   # green
        elif self.total >= 65:
            self.grade = "B"
            self.color = "#84cc16"   # lime
        elif self.total >= 50:
            self.grade = "C"
            self.color = "#f59e0b"   # amber
        elif self.total >= 35:
            self.grade = "D"
            self.color = "#f97316"   # orange
        else:
            self.grade = "F"
            self.color = "#ef4444"   # red


# PUBLIC API
def score_url(url: str) -> CredibilityResult:
    """Score a single URL. Never raises — returns a low-trust result on bad input."""
    url = url.strip()
    try:
        parsed = urlparse(url if url.startswith("http") else "https://" + url)
        domain = parsed.netloc or parsed.path.split("/")[0]
        domain = domain.lstrip("www.")
    except Exception:
        domain = url[:40]

    auth, auth_lbl  = _domain_score(domain)
    rec,  rec_lbl   = _recency_score(url)
    bias, bias_lbl  = _bias_score(domain)
    total = auth + rec + bias

    return CredibilityResult(
        url=url, domain=domain,
        total=total,
        authority_score=auth, authority_label=auth_lbl,
        recency_score=rec,   recency_label=rec_lbl,
        bias_score=bias,     bias_label=bias_lbl,
    )


def score_urls(urls: list[str]) -> list[CredibilityResult]:
    """Score a list of URLs, skipping blanks."""
    return [score_url(u) for u in urls if u.strip()]


def average_score(results: list[CredibilityResult]) -> int | None:
    """Return integer average score, or None if list is empty."""
    if not results:
        return None
    return round(sum(r.total for r in results) / len(results))