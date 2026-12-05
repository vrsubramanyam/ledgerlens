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
    key_phrases: list
    flags: list
    detail: str


# Keyword dictionaries for fallback scoring
NEGATIVE_KW = [
    "material misstatement", "except for", "adverse",
    "going concern", "significant doubt", "limitation of scope",
    "unable to obtain", "disclaimer", "restatement", "fraud",
    "irregularity", "non-compliance", "material weakness",
]
POSITIVE_KW = [
    "true and fair view", "in all material respects", "no material misstatement",
    "unqualified opinion", "clean opinion", "in accordance with",
]
EOM_KW = [
    "emphasis of matter", "key audit matter", "without qualifying",
]
# Note: "qualified" alone is NOT in NEGATIVE_KW to avoid matching "unqualified"
QUALIFIED_PHRASES = [
    "except for", "basis for qualified opinion", "qualified opinion",
    "we were unable", "limitation of scope",
]


def _keyword_score(text: str) -> tuple:
    """Returns (sentiment -1..+1, opinion_type).
    Priority: unqualified/clean phrases WIN over negative keywords like 'fraud'.
    A clean auditor opinion that mentions 'fraud' (as in 'no fraud concerns') must
    score Clean, not Qualified.
    """
    t = text.lower()
    eom = sum(1 for kw in EOM_KW if kw in t)

    # ── STEP 1: Check for explicit clean/unqualified signals FIRST ────────────
    # These override everything — if the auditor says "unqualified", it's clean.
    if "unqualified opinion" in t or "unqualified audit opinion" in t:
        return 0.7, "Clean"
    if "true and fair view" in t and "no material misstatement" in t:
        return 0.7, "Clean"
    if "clean opinion" in t:
        return 0.7, "Clean"

    # ── STEP 2: Adverse / Disclaimer (most severe) ────────────────────────────
    if "adverse opinion" in t:
        return -0.9, "Adverse"
    if "disclaimer of opinion" in t or "unable to obtain" in t:
        return -0.8, "Disclaimer"

    # ── STEP 3: Qualified signals ─────────────────────────────────────────────
    if "going concern" in t:
        return -0.7, "Qualified"
    if any(ph in t for ph in QUALIFIED_PHRASES):
        return -0.5, "Qualified"

    # ── STEP 4: Emphasis of matter (minor flag, still essentially clean) ──────
    if eom > 0:
        return 0.1, "EOM"

    # ── STEP 5: Remaining keyword balance ────────────────────────────────────
    neg = sum(1 for kw in NEGATIVE_KW if kw in t)
    pos = sum(1 for kw in POSITIVE_KW if kw in t)
    if "unqualified" in t or pos > neg:
        return 0.7, "Clean"
    if neg > 0:
        return -0.3, "Qualified"
    return 0.1, "Clean"


def _extract_key_phrases(text: str) -> list:
    found = []
    t = text.lower()
    for kw in NEGATIVE_KW + EOM_KW:
        if kw in t:
            found.append(kw)
    return found[:6]


def compute(auditor_text: str, prior_year_text: str = "", _log=None) -> AuditorResult:
    """
    auditor_text:    current year auditor report text
    prior_year_text: prior year for YoY delta (optional)
    """
    _PLACEHOLDER_PHRASES = (
        "not available", "qualitative analysis not available", "NOT_LISTED",
        "i do not have access", "do not have access to the specific",
        "as of my last update, i do not", "typically, the auditor's opinion would",
        "would likely", "would be stated as", "i don't have access",
        "as of the latest available information",
        "as of my last update",
        "based on available information",
        "there were no significant red flags or issues highlighted by the auditors specific",
        "QUALITATIVE_UNKNOWN",
    )
    _is_placeholder = (not auditor_text or not auditor_text.strip() or
                       any(ph.lower() in auditor_text.lower() for ph in _PLACEHOLDER_PHRASES))
    if _is_placeholder:
        # No real auditor text — return neutral score (unknown ≠ clean)
        return AuditorResult(
            opinion_type="Unknown", sentiment_score=0.0, yoy_delta=0.0,
            normalised=50.0, key_phrases=[], flags=["⚠ No auditor text available"],
            detail="No auditor text provided — defaulting to neutral score (50)."
        )

    # Try FinBERT if available
    try:
        from transformers import pipeline
        pipe = pipeline("text-classification",
                        model="ProsusAI/finbert",
                        truncation=True, max_length=512)
        result = pipe(auditor_text[:1000])[0]
        label = result["label"]
        score_map = {"positive": 0.8, "neutral": 0.1, "negative": -0.6}
        sentiment = score_map.get(label, 0.0)
        kw_sentiment, opinion_type = _keyword_score(auditor_text)
        if _log: _log(f"  [F8 INTERNAL] FinBERT label={label} → sentiment={sentiment:.2f}  keyword opinion_type={opinion_type} kw_sentiment={kw_sentiment:.2f}")
    except Exception as finbert_err:
        sentiment, opinion_type = _keyword_score(auditor_text)
        if _log: _log(f"  [F8 INTERNAL] FinBERT unavailable ({finbert_err.__class__.__name__}), using keyword scoring: sentiment={sentiment:.2f} opinion_type={opinion_type}")

    # YoY delta
    if prior_year_text:
        prior_sentiment, _ = _keyword_score(prior_year_text)
        yoy_delta = sentiment - prior_sentiment
    else:
        yoy_delta = 0.0

    # Risk normalisation: adverse=90, qualified=65, eom=45, clean=15
    base_risk = {"Adverse": 90, "Disclaimer": 85, "Qualified": 65,
                 "EOM": 45, "Clean": 15, "Unknown": 50}.get(opinion_type, 50)
    # Add YoY deterioration penalty
    delta_penalty = max(0, -yoy_delta) * 20
    normalised = float(min(base_risk + delta_penalty, 100))
    if _log: _log(f"  [F8 INTERNAL] opinion_type={opinion_type} sentiment={sentiment:.2f} base_risk={base_risk} delta_penalty={delta_penalty:.2f} normalised={normalised:.1f}")
    # Also log full text for diagnosis (truncated to 300 chars)
    if _log: _log(f"  [F8 INTERNAL] full text (300 chars): {repr(auditor_text[:300])}")
    # DEBUG stderr — remove before production
    import sys
    print(f"[F8 INTERNAL] opinion_type={opinion_type} sentiment={sentiment:.2f} base_risk={base_risk} delta_penalty={delta_penalty:.2f} normalised={normalised}", file=sys.stderr)

    key_phrases = _extract_key_phrases(auditor_text)
    flags = []
    if opinion_type in ("Qualified", "Adverse", "Disclaimer"):
        flags.append(f"⚠ Non-clean opinion: {opinion_type}")
    if yoy_delta < -0.3:
        flags.append(f"⚠ Sentiment deteriorated YoY by {abs(yoy_delta):.2f}")

    detail = (f"Opinion: {opinion_type}. Sentiment = {sentiment:.2f}. "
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
We issue an unqualified opinion on these financial statements.
"""

SAMPLE_QUALIFIED = """
Except for the effects of the matter described in the Basis for Qualified Opinion
paragraph, the financial statements give a true and fair view. We were unable to
obtain sufficient appropriate audit evidence regarding the carrying amount of
certain investments. This matter constitutes a limitation of scope.
"""
