"""
FRS Engine — Aggregates F4–F9 into Fraud Risk Score (0–100).
Weights reflect feature reliability; can be tuned per sector.

Score calibration rationale:
  Models are designed so that a "clean" company scores ~45–55 (industry average).
  Real fraud signals push individual scores toward 65–80+.
  Bands are set accordingly — not centred on 50.
"""
from dataclasses import dataclass, field
from typing import Optional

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
class EscalationConfig:
    """
    Rule engine config for FRS band escalation.
    All rules are evaluated independently — any can trigger escalation.

    Rule A — Lower boundary override:
        If frs >= rule_a_boundary, treat as High Risk (overrides Medium band only).
        Set rule_a_enabled=False to disable.

    Rule B — Multi-high sub-score escalation:
        If frs >= rule_b_frs_min AND the number of sub-scores >= rule_b_high_threshold
        is >= rule_b_count, escalate to High Risk.
        Set rule_b_enabled=False to disable.

    Rule C — Auditor signal escalation:
        If F8 (Auditor NLP) >= rule_c_f8_threshold AND frs >= rule_c_frs_min,
        escalate to High Risk. Rationale: a qualified/adverse auditor opinion is
        a strong standalone fraud/crisis signal regardless of other sub-scores.
        Set rule_c_enabled=False to disable.
    """
    # Rule A
    rule_a_enabled: bool = False
    rule_a_boundary: float = 55.0       # FRS >= this → escalate Medium → High

    # Rule B
    rule_b_enabled: bool = True
    rule_b_frs_min: float = 50.0        # minimum FRS to consider escalation
    rule_b_count: int = 2               # number of sub-scores that must be High
    rule_b_high_threshold: float = 65.0 # sub-score value considered "High Risk"

    # Rule C
    rule_c_enabled: bool = True
    rule_c_f8_threshold: float = 65.0   # F8 (Auditor NLP) >= this → potential escalation
    rule_c_frs_min: float = 50.0        # minimum FRS to also require (avoids false positives)


# Default escalation config (used when none passed to compute())
DEFAULT_ESCALATION = EscalationConfig()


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
    escalated: bool = False     # True if band was escalated by a rule
    escalation_reason: str = "" # which rule triggered, for transparency


def _get_band(name: str):
    """Return (emoji, color, desc) for a named band."""
    for lo, hi, n, emoji, color, desc in BANDS:
        if n == name:
            return emoji, color, desc
    return "⚪", "#95A5A6", ""


def compute(
    scores: dict,
    weights: dict = None,
    escalation: Optional[EscalationConfig] = None,
) -> FRSOutput:
    """
    scores:     {F4: normalised_0_100, F5: ..., F6: ..., F7: ..., F8: ..., F9: ...}
    weights:    optional weight override
    escalation: optional EscalationConfig override (uses DEFAULT_ESCALATION if None)
    """
    w  = weights    or DEFAULT_WEIGHTS
    ec = escalation or DEFAULT_ESCALATION

    frs = sum(scores.get(f, 50) * w.get(f, 0) for f in w)
    frs = float(min(max(frs, 0), 100))

    # Base band from BANDS thresholds
    band_name, band_emoji, band_color, band_desc = "Unknown", "⚪", "#95A5A6", ""
    for lo, hi, name, emoji, color, desc in BANDS:
        if lo <= frs < hi:
            band_name, band_emoji, band_color, band_desc = name, emoji, color, desc
            break

    # ── Escalation Rule Engine ────────────────────────────────────────────────
    escalated = False
    escalation_reason = ""

    if band_name in ("Low", "Medium"):

        # Rule A: lower boundary override
        if ec.rule_a_enabled and frs >= ec.rule_a_boundary:
            escalated = True
            escalation_reason = (
                f"Rule A: FRS {frs:.1f} >= boundary {ec.rule_a_boundary}"
            )

        # Rule B: multi-high sub-score escalation
        if not escalated and ec.rule_b_enabled and frs >= ec.rule_b_frs_min:
            high_count = sum(1 for v in scores.values() if v >= ec.rule_b_high_threshold)
            if high_count >= ec.rule_b_count:
                escalated = True
                escalation_reason = (
                    f"Rule B: {high_count} sub-scores >= {ec.rule_b_high_threshold:.0f} "
                    f"with FRS {frs:.1f} >= {ec.rule_b_frs_min:.0f}"
                )

        # Rule C: auditor signal escalation
        # A qualified/adverse auditor opinion (F8 >= 65) + overall FRS >= 50 → High Risk
        if not escalated and ec.rule_c_enabled and frs >= ec.rule_c_frs_min:
            f8_score = scores.get("F8", 0)
            if f8_score >= ec.rule_c_f8_threshold:
                escalated = True
                escalation_reason = (
                    f"Rule C: Auditor NLP (F8={f8_score:.0f}) >= {ec.rule_c_f8_threshold:.0f} "
                    f"with FRS {frs:.1f} >= {ec.rule_c_frs_min:.0f} — qualified/adverse auditor opinion"
                )

        if escalated:
            band_emoji, band_color, band_desc = _get_band("High")
            band_name = "High"

    # ── Weighted contributions ────────────────────────────────────────────────
    weighted_contributions = {
        f: round(scores.get(f, 50) * w.get(f, 0), 2) for f in w
    }

    # ── Rich summary ─────────────────────────────────────────────────────────
    _FEAT_LABELS = {
        "F4": "Beneish M-Score",
        "F5": "Temporal Anomaly",
        "F6": "Peer Benchmarking",
        "F7": "Related-Party Network",
        "F8": "Auditor NLP",
        "F9": "MD&A Tone",
    }
    _BAND_RISK = {
        "Low":      (0,  45),
        "Medium":   (45, 65),
        "High":     (65, 101),
        "Critical": (65, 101),
    }

    sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    top_driver    = sorted_scores[0][0]
    top_val       = sorted_scores[0][1]

    high_feats    = [(f, v) for f, v in sorted_scores if v >= 65]
    medium_feats  = [(f, v) for f, v in sorted_scores if 45 <= v < 65]
    low_feats     = [(f, v) for f, v in sorted_scores if v < 45]

    def _feat_str(items):
        return ", ".join(f"{_FEAT_LABELS.get(f, f)} ({v:.0f})" for f, v in items)

    # Paragraph 1 — headline
    escalation_note = f" [Escalated: {escalation_reason}]" if escalated else ""
    p1 = (
        f"Fraud Risk Score: {frs:.1f}/100 — {band_name} Risk.{escalation_note} "
        f"{band_desc}"
    )

    # Paragraph 2 — driver analysis
    p2_parts = []
    if high_feats:
        p2_parts.append(
            f"High-risk signals detected in: {_feat_str(high_feats)}. "
            f"These features individually indicate elevated manipulation probability."
        )
    if medium_feats:
        p2_parts.append(
            f"Moderate anomalies in: {_feat_str(medium_feats)}. "
            f"These warrant closer review but are not conclusive standalone."
        )
    if low_feats:
        p2_parts.append(
            f"Low-risk or clean signals in: {_feat_str(low_feats)}."
        )
    p2 = " ".join(p2_parts)

    # Paragraph 3 — primary driver spotlight
    p3 = (
        f"Primary driver: {_FEAT_LABELS.get(top_driver, top_driver)} "
        f"({top_driver}) scored {top_val:.1f}/100, contributing "
        f"{w.get(top_driver, 0)*100:.0f}% weight to the final score."
    )

    # Paragraph 4 — recommendation
    if band_name in ("Critical",):
        rec = (
            "Immediate escalation to forensic audit is strongly recommended. "
            "Do not rely solely on this model output — engage a qualified forensic accountant."
        )
    elif band_name == "High":
        rec = (
            "A detailed investigation is advised. Cross-verify flagged features with "
            "primary financial statements, auditor reports, and related-party disclosures "
            "before drawing conclusions."
        )
    elif band_name == "Medium":
        rec = (
            "Enhanced monitoring is recommended. Track year-over-year trends in flagged "
            "features and consider a targeted review of related-party transactions and "
            "revenue recognition policies."
        )
    else:
        rec = (
            "No significant fraud indicators detected at this time. Continue standard "
            "periodic monitoring. Note that model outputs are probabilistic and should "
            "be supplemented with qualitative judgment."
        )

    summary = f"{p1}\n\n{p2}\n\n{p3}\n\n{rec}"

    return FRSOutput(
        frs=frs, band=band_name, band_emoji=band_emoji,
        band_color=band_color, band_description=band_desc,
        feature_scores=scores,
        weighted_contributions=weighted_contributions,
        summary=summary,
        escalated=escalated,
        escalation_reason=escalation_reason,
    )


# Alias for backward compatibility
compute_frs = compute
