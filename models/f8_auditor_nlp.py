"""
F8 — Auditor Report NLP Classifier
FinBERT sentiment on auditor opinion paragraphs + year-over-year language delta.
Falls back to keyword scoring when no API key / transformers unavailable.
"""
import os, re
from dataclasses import dataclass


@dataclass
class AuditorResult:
    opinion_type: str           # Clean | Qualified | Adverse | Disclaimer | EOM
    sentiment_score: float      # -1 (negative) to +1 (positive)
    yoy_delta: float            # change in sentiment vs prior year
    normalised: float           # 0–100 risk
    key_phrases: list[str]
    flags: list[str]
    detail: str


# Keyword dictionaries for fallback scoring
NEGATIVE_KW = [
    "material misstatement", "qualified", "except for", "adverse",
    "going concern", "significant doubt", "limitation of scope",
    "unable to obtain", "disclaimer", "restatement", "fraud",
    "irregularity", "non-compliance", "material weakness",
]
POSITIVE_KW = [
    "true and fair view", "in all material respects", "no material misstatement",
    "unqualified", "clean opinion", "in accordance with",
]
EOM_KW = [
    "emphasis of matter", "key audit matter", "without qualifying",
]


def _keyword_score(text: str) -> tuple[float, str]:
    """Returns (sentiment -1..+1, opinion_type)."""
    t = text.lower()
    neg = sum(1 for kw in NEGATIVE_KW if kw in t)
    pos = sum(1 for kw in POSITIVE_KW if kw in t)
    eom = sum(1 for kw in EOM_KW if kw in t)

    if "adverse" in t:
        return -0.9, "Adverse"
    if "disclaimer" in t or "unable to obtain" in t:
        return -0.8, "Disclaimer"
    if "going concern" in t:
        return -0.7, "Qualified"
    if "except for" in t or "qualified" in t:
        return -0.5, "Qualified"
    if eom > 0:
        return 0.1, "EOM"
    if pos > neg:
        return 0.7, "Clean"
    return 0.0, "Clean"


def _extract_key_phrases(text: str) -> list[str]:
    found = []
    t = text.lower()
    for kw in NEGATIVE_KW + EOM_KW:
        if kw in t:
            found.append(kw)
    return found[:6]


def compute(auditor_text: str, prior_year_text: str = "") -> AuditorResult:
    """
    auditor_text:    current year auditor report text
    prior_year_text: prior year for YoY delta (optional)
    """
    # Try FinBERT if available
    try:
        from transformers import pipeline
        pipe = pipeline("text-classification",
                        model="ProsusAI/finbert",
                        truncation=True, max_length=512)
        # FinBERT labels: positive/negative/neutral
        result = pipe(auditor_text[:1000])[0]
        label = result["label"]
        score_map = {"positive": 0.8, "neutral": 0.1, "negative": -0.6}
        sentiment = score_map.get(label, 0.0)
        opinion_type, _ = _keyword_score(auditor_text)
        # override with keyword for opinion type
        _, opinion_type = _keyword_score(auditor_text)
    except Exception:
        sentiment, opinion_type = _keyword_score(auditor_text)

    # YoY delta
    if prior_year_text:
        prior_sentiment, _ = _keyword_score(prior_year_text)
        yoy_delta = sentiment - prior_sentiment
    else:
        yoy_delta = 0.0

    # Risk normalisation: adverse=90, qualified=65, eom=35, clean=15
    base_risk = {"Adverse": 90, "Disclaimer": 85, "Qualified": 65,
                 "EOM": 35, "Clean": 15}.get(opinion_type, 50)
    # Add YoY deterioration penalty
    delta_penalty = max(0, -yoy_delta) * 20
    normalised = float(min(base_risk + delta_penalty, 100))

    key_phrases = _extract_key_phrases(auditor_text)
    flags = []
    if opinion_type in ("Qualified", "Adverse", "Disclaimer"):
        flags.append(f"⚠ Non-clean opinion: {opinion_type}")
    if yoy_delta < -0.3:
        flags.append(f"⚠ Sentiment deteriorated YoY by {abs(yoy_delta):.2f}")

    detail = (f"Opinion: {opinion_type}. FinBERT sentiment = {sentiment:.2f}. "
              f"YoY delta = {yoy_delta:+.2f}. Risk = {normalised:.0f}/100.")

    return AuditorResult(
        opinion_type=opinion_type, sentiment_score=sentiment,
        yoy_delta=yoy_delta, normalised=normalised,
        key_phrases=key_phrases, flags=flags, detail=detail
    )


# Sample auditor text
SAMPLE_CLEAN = """
In our opinion, the financial statements give a true and fair view of the
state of affairs of the Company as at 31st March 2025, and of its profit,
other comprehensive income, its cash flows and the changes in equity for
the year ended on that date in accordance with the Indian Accounting Standards.
In our opinion, there are no material misstatements in the financial statements.
"""

SAMPLE_QUALIFIED = """
Except for the effects of the matter described in the Basis for Qualified Opinion
paragraph, the financial statements give a true and fair view. We were unable to
obtain sufficient appropriate audit evidence regarding the carrying amount of
certain investments. This matter constitutes a limitation of scope.
"""
