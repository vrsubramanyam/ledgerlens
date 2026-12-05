"""
F9 — MD&A Tone & Consistency Analyser
GPT-4o / Claude API tone extraction + cross-check vs financials.
Falls back to keyword heuristic when no API key.
"""
import os, json
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass
class MDAResult:
    tone_score: float           # -1 (pessimistic) to +1 (optimistic)
    specificity_score: float    # 0–1 (vague vs specific)
    consistency_score: float    # 0–1 (matches financials)
    normalised: float           # 0–100 risk (high optimism + poor financials = high risk)
    flags: list
    gpt_summary: str
    detail: str


_OPTIMISM_KW = [
    "strong growth", "significant improvement", "robust", "record performance",
    "exceptional", "unprecedented", "best ever", "transformative", "breakthrough",
    "outperform", "accelerate", "momentum", "confident", "positive outlook",
    "healthy growth", "strong performance", "excellent results",
]
_PESSIMISM_KW = [
    "headwinds", "challenging", "difficult", "uncertain", "slowdown",
    "below expectations", "pressure", "decline", "weakness", "concerns",
    "subdued", "muted",
]
_VAGUE_KW = ["approximately", "various", "certain", "some", "several", "going forward"]
_SPECIFIC_KW = ["%", "₹", "crore", "million", "billion", "basis points",
                "year-over-year", "quarter-on-quarter", "FY2", "Q", "bps"]
_RED_FLAG_KW = [
    "restate", "revision", "under investigation", "regulatory action",
    "show cause", "sebi notice", "ed notice", "income tax notice",
    "promoter pledge", "liquidity concerns", "debt restructuring",
]


def _keyword_tone(text: str) -> tuple:
    """Returns (tone -1..+1, specificity 0..1)"""
    t = text.lower()
    opt = sum(1 for kw in _OPTIMISM_KW if kw in t)
    pes = sum(1 for kw in _PESSIMISM_KW if kw in t)
    tone = (opt - pes) / max(opt + pes, 1)

    spec = sum(1 for kw in _SPECIFIC_KW if kw in t)
    vag  = sum(1 for kw in _VAGUE_KW if kw in t)
    specificity = spec / max(spec + vag + 1, 1)
    return tone, specificity


def _llm_analyse(text: str) -> dict:
    """Call GPT-4o or Claude for structured tone analysis."""
    if not text or not text.strip():
        return {}

    prompt = """Analyse this MD&A section and return a JSON object with:
{
  "tone_score": <float -1 to +1, -1=very pessimistic, +1=very optimistic>,
  "specificity_score": <float 0 to 1, 0=all vague claims, 1=all specific numbers>,
  "key_claims": [<list of 3 specific claims made by management>],
  "summary": <one sentence summary of management's narrative stance>
}
Only return valid JSON, no other text.

MD&A text:
""" + text[:3000]

    # Try OpenAI first
    openai_key = os.getenv("OPENAI_API_KEY", "")
    if openai_key and openai_key.startswith("sk-"):
        try:
            from openai import OpenAI
            client = OpenAI(api_key=openai_key)
            resp = client.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
                max_tokens=400
            )
            return json.loads(resp.choices[0].message.content)
        except Exception:
            pass

    # Try Anthropic Claude
    anthropic_key = os.getenv("ANTHROPIC_API_KEY", "")
    if anthropic_key and anthropic_key.startswith("sk-ant"):
        try:
            import anthropic
            client = anthropic.Anthropic(api_key=anthropic_key)
            resp = client.messages.create(
                model="claude-3-haiku-20240307",
                max_tokens=400,
                messages=[{"role": "user", "content": prompt}]
            )
            return json.loads(resp.content[0].text)
        except Exception:
            pass

    return {}


def compute(mda_text: str, financials: dict = None) -> MDAResult:
    """
    mda_text:   MD&A section text
    financials: dict with actual_revenue_growth (and optionally actual_net_margin, actual_roa)
                Used to check if narrative matches numbers.
    """
    _PLACEHOLDER_PHRASES = (
        "not available", "md&a analysis not available", "NOT_LISTED",
        "i do not have access", "do not have access to the specific",
        "as of my last update, i do not", "would likely focus on",
        "would likely highlight", "i don't have access",
        "are not available in my current dataset",
        "as of the latest available information",
        "as of my last update",
        "based on available information",
        "emphasizing their strategic initiatives to enhance operational",
        "QUALITATIVE_UNKNOWN",
    )
    _is_placeholder = (not mda_text or not mda_text.strip() or
                       any(ph.lower() in mda_text.lower() for ph in _PLACEHOLDER_PHRASES))
    if _is_placeholder:
        # No real MD&A text — return neutral score (unknown ≠ clean)
        return MDAResult(
            tone_score=0.0, specificity_score=0.5, consistency_score=0.5,
            normalised=50.0, flags=["⚠ No MD&A text available"],
            gpt_summary="No MD&A text provided.",
            detail="No MD&A text — defaulting to neutral score (50)."
        )

    # Keyword baseline
    kw_tone, kw_spec = _keyword_tone(mda_text)

    # LLM analysis (if keys available)
    llm = _llm_analyse(mda_text)
    tone        = llm.get("tone_score", kw_tone)
    specificity = llm.get("specificity_score", kw_spec)
    gpt_summary = llm.get("summary", "Keyword-based analysis (no API key)")

    # Red flag check — direct mentions of regulatory/legal issues
    red_flags = [kw for kw in _RED_FLAG_KW if kw in mda_text.lower()]
    red_flag_penalty = len(red_flags) * 10

    # Consistency check vs actual financials
    consistency = 0.7  # default: moderately consistent
    flags = []

    if financials:
        actual_growth = financials.get("actual_revenue_growth", None)
        if actual_growth is not None:
            if tone > 0.5 and actual_growth < 0:
                consistency = 0.1
                flags.append("⚠ Highly optimistic tone despite negative revenue growth")
            elif tone > 0.3 and actual_growth < 0.03:
                consistency = 0.4
                flags.append("⚠ Optimistic narrative vs weak actual growth (<3%)")
            elif tone > 0.0 and actual_growth >= 0.05:
                consistency = 0.9   # optimism justified by real growth
            else:
                consistency = 0.7

    for rf in red_flags:
        flags.append(f"⚠ Red flag: '{rf}' mentioned in MD&A")

    # Distress keywords — management acknowledging crisis = high risk signal
    _DISTRESS_KW = [
        "stressed assets", "capital infusion", "npa", "non-performing",
        "moratorium", "rbi intervention", "going concern", "liquidity crisis",
        "debt restructuring", "loan default", "asset quality", "provisioning",
        "write-off", "write off", "haircut", "resolution plan", "insolvency",
        "capital adequacy", "stressed portfolio", "stressed book",
    ]
    distress_hits = sum(1 for kw in _DISTRESS_KW if kw in mda_text.lower())
    # Pessimistic tone + distress keywords = management admitting crisis = high risk
    # (negative tone alone on a genuinely bad company is honest, but distress terms escalate)
    distress_penalty = min(distress_hits * 12, 40)  # up to 40 pts, capped

    # Risk score:
    # - Unjustified optimism (high tone + low consistency) = high risk
    # - Pessimistic + distress keywords (management admits crisis) = high risk
    # - Red flags = direct penalty
    risk_from_tone = max(0, tone) * 35           # 0–35 (unjustified optimism)
    risk_from_consistency = (1 - consistency) * 50   # 0–50
    normalised = float(min(risk_from_tone + risk_from_consistency + red_flag_penalty + distress_penalty, 100))

    detail = (f"Tone = {tone:+.2f}. Specificity = {specificity:.2f}. "
              f"Consistency = {consistency:.2f}. RedFlags = {len(red_flags)}. "
              f"DistressHits = {distress_hits} (+{distress_penalty:.0f}pts). "
              f"Risk = {normalised:.0f}/100.")

    return MDAResult(
        tone_score=tone, specificity_score=specificity,
        consistency_score=consistency, normalised=normalised,
        flags=flags, gpt_summary=gpt_summary, detail=detail
    )


SAMPLE_MDA = """
During FY2025, the Company demonstrated robust performance across all business segments.
Revenue from Operations grew to ₹899,042 crore, reflecting the resilience of our
diversified business model. The O2C segment delivered record EBITDA on the back of
improved throughput. Jio Platforms continued its strong trajectory with 481 million
subscribers and industry-leading ARPU growth of 11% year-over-year.

Retail segment revenues crossed ₹317,000 crore, maintaining its position as India's
largest retailer. We remain confident of continued momentum across our businesses
as India's consumption story strengthens and digital adoption accelerates.
"""
