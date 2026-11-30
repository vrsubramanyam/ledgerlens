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
    flags: list[str]
    gpt_summary: str
    detail: str


_OPTIMISM_KW = [
    "strong growth", "significant improvement", "robust", "record performance",
    "exceptional", "unprecedented", "best ever", "transformative", "breakthrough",
    "outperform", "accelerate", "momentum", "confident", "positive outlook",
]
_PESSIMISM_KW = [
    "headwinds", "challenging", "difficult", "uncertain", "slowdown",
    "below expectations", "pressure", "decline", "weakness",
]
_VAGUE_KW = ["approximately", "various", "certain", "some", "several", "going forward"]
_SPECIFIC_KW = ["%", "₹", "crore", "million", "basis points", "year-over-year",
                "quarter-on-quarter", "FY2", "Q", "bps"]


def _keyword_tone(text: str) -> tuple[float, float]:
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
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
                max_tokens=400
            )
            return json.loads(resp.choices[0].message.content)
        except Exception as e:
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
        except Exception as e:
            pass

    return {}   # will fall back to keyword


def compute(mda_text: str, financials: dict = None) -> MDAResult:
    """
    mda_text:   MD&A section text
    financials: dict with actual_revenue_growth, actual_net_margin, actual_roa
                Used to check if narrative matches numbers.
    """
    # Keyword baseline
    kw_tone, kw_spec = _keyword_tone(mda_text)

    # LLM analysis (if keys available)
    llm = _llm_analyse(mda_text)
    tone        = llm.get("tone_score", kw_tone)
    specificity = llm.get("specificity_score", kw_spec)
    gpt_summary = llm.get("summary", "Keyword-based analysis (no API key)")

    # Consistency check vs actual financials
    consistency = 1.0
    flags = []
    if financials:
        actual_growth = financials.get("actual_revenue_growth", 0)
        # If management is very optimistic (>0.5) but revenue actually shrank
        if tone > 0.5 and actual_growth < 0:
            consistency = 0.2
            flags.append("⚠ Highly optimistic tone despite negative revenue growth")
        elif tone > 0.3 and actual_growth < 0.03:
            consistency = 0.5
            flags.append("⚠ Optimistic narrative vs weak actual growth")
        else:
            consistency = 0.8

    # Risk score: high optimism + low consistency = high risk
    # Zero risk: pessimistic + consistent. Max risk: very optimistic + inconsistent.
    risk_from_tone = max(0, tone) * 40          # 0–40
    risk_from_consistency = (1 - consistency) * 60  # 0–60
    normalised = float(min(risk_from_tone + risk_from_consistency, 100))

    detail = (f"Tone = {tone:+.2f}. Specificity = {specificity:.2f}. "
              f"Consistency = {consistency:.2f}. Risk = {normalised:.0f}/100.")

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
