"""
FRS Engine — Aggregates F4–F9 into Fraud Risk Score (0–100).
Weights reflect feature reliability; can be tuned per sector.

Score calibration rationale:
  Models are designed so that a "clean" company scores ~45–55 (industry average).
  Real fraud signals push individual scores toward 65–80+.
  Bands are set accordingly — not centred on 50.
"""
from dataclasses import dataclass

# Feature weights (must sum to 1.0)
DEFAULT_WEIGHTS = {
    "F4": 0.25,   # Beneish M-Score (quantitative, high reliability)
    "F5": 0.20,   # Temporal Anomaly (pattern-based)
    "F6": 0.15,   # Peer Benchmarking (comparative)
    "F7": 0.15,   # Network Graph (structural)
    "F8": 0.15,   # Auditor NLP (qualitative signal)
    "F9": 0.10,   # MD&A Tone (weakest standalone, strong corroborator)
}

# Recalibrated bands:
# A "clean" company with average model scores (~50) → Low/Medium boundary at 58
# This prevents well-run companies from landing in High due to model baseline noise.
# Genuine fraud indicators push scores to 65–80+, correctly landing in High/Critical.
BANDS = [
    (0,  45,  "Low",      "🟢", "#2ECC71",
     "No significant fraud indicators detected."),
    (45, 58,  "Medium",   "🟡", "#F39C12",
     "Some anomalies detected. Enhanced monitoring recommended."),
    (58, 72,  "High",     "🟠", "#E67E22",
     "Multiple fraud indicators present. Detailed investigation advised."),
    (72, 101, "Critical", "🔴", "#E74C3C",
     "Strong fraud signals. Escalate to forensic audit immediately."),
]


@dataclass
class FRSOutput:
    frs: float
    band: str
    band_emoji: str
    band_color: str
    band_description: str
    feature_scores: dict        # {F4: normalised, ...}
    weighted_contributions: dict
    summary: str


def compute(scores: dict, weights: dict = None) -> FRSOutput:
    """
    scores: {F4: normalised_0_100, F5: ..., F6: ..., F7: ..., F8: ..., F9: ...}
    weights: optional override
    """
    w = weights or DEFAULT_WEIGHTS
    frs = sum(scores.get(f, 50) * w.get(f, 0) for f in w)
    frs = float(min(max(frs, 0), 100))

    band_name, band_emoji, band_color, band_desc = "Unknown", "⚪", "#95A5A6", ""
    for lo, hi, name, emoji, color, desc in BANDS:
        if lo <= frs < hi:
            band_name, band_emoji, band_color, band_desc = name, emoji, color, desc
            break

    weighted_contributions = {
        f: round(scores.get(f, 50) * w.get(f, 0), 2) for f in w
    }

    top_driver = max(scores, key=lambda k: scores.get(k, 0))
    summary = (f"Fraud Risk Score: {frs:.1f}/100 — {band_name}. "
               f"Primary driver: Feature {top_driver} ({scores.get(top_driver, 0):.1f}/100). "
               f"{band_desc}")

    return FRSOutput(
        frs=frs, band=band_name, band_emoji=band_emoji,
        band_color=band_color, band_description=band_desc,
        feature_scores=scores,
        weighted_contributions=weighted_contributions,
        summary=summary
    )
