"""
ExplainerAgent — generates SHAP-style feature importance and GPT-4o narrative explanation.
"""
import os
from typing import Callable, Optional


FEATURE_WEIGHTS = {
    "F4": 0.30,  # Beneish M-Score
    "F5": 0.20,  # Temporal Anomaly
    "F6": 0.15,  # Peer Benchmarking
    "F7": 0.10,  # Network Graph
    "F8": 0.15,  # Auditor NLP
    "F9": 0.10,  # MD&A Tone
}

FEATURE_NAMES = {
    "F4": "Beneish M-Score",
    "F5": "Temporal Anomaly Detection",
    "F6": "Peer Benchmarking",
    "F7": "Related-Party Network Graph",
    "F8": "Auditor Opinion NLP",
    "F9": "MD&A Tone Analysis",
}


def compute_shap_values(feature_scores: dict) -> dict:
    """
    Compute SHAP-style contribution of each feature to the final FRS score.
    Returns dict: {feature_id: contribution_value}
    """
    shap = {}
    total_weighted = sum(
        feature_scores.get(fid, 50) * w
        for fid, w in FEATURE_WEIGHTS.items()
    )
    for fid, weight in FEATURE_WEIGHTS.items():
        score = feature_scores.get(fid, 50)
        # Contribution = weighted score relative to neutral (50)
        contribution = (score - 50) * weight
        shap[fid] = round(contribution, 2)
    return shap


def generate_narrative(
    company: str,
    year: int,
    frs_score: float,
    band: str,
    feature_scores: dict,
    shap_values: dict,
    status_callback: Optional[Callable] = None,
) -> str:
    """
    Generate a natural language explanation of the fraud risk assessment.
    Uses GPT-4o if available, otherwise uses template-based narrative.
    """
    def log(msg):
        if status_callback:
            status_callback(msg)

    # Sort features by absolute SHAP contribution
    sorted_features = sorted(shap_values.items(), key=lambda x: abs(x[1]), reverse=True)
    top_drivers = [(fid, shap_values[fid], feature_scores.get(fid, 50))
                   for fid, _ in sorted_features[:3]]

    openai_key = os.getenv("OPENAI_API_KEY")

    if openai_key:
        log("🧠 ExplainerAgent: generating GPT-4o narrative...")
        try:
            from openai import OpenAI
            client = OpenAI(api_key=openai_key)

            features_text = "\n".join([
                f"- {FEATURE_NAMES[fid]}: score {feature_scores.get(fid, 50):.1f}/100 "
                f"(contribution: {shap_values.get(fid, 0):+.2f})"
                for fid in FEATURE_NAMES
            ])

            prompt = f"""You are a financial fraud analyst AI. Write a concise 3-paragraph explanation
of the fraud risk assessment for {company} FY{year}.

Fraud Risk Score: {frs_score:.1f}/100 — {band}

Feature Scores (0=Low Risk, 100=High Risk):
{features_text}

Top risk drivers: {', '.join([FEATURE_NAMES[fid] for fid, _, _ in top_drivers])}

Write:
1. Overall risk assessment (1-2 sentences)
2. Key risk drivers and what they indicate (2-3 sentences)
3. Recommended actions (1-2 sentences)

Be specific, professional, and actionable. Avoid generic statements."""

            response = client.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=400,
            )
            narrative = response.choices[0].message.content
            log("✅ ExplainerAgent: narrative generated")
            return narrative
        except Exception as e:
            log(f"⚠️ GPT-4o narrative failed: {str(e)[:60]}. Using template.")

    # Template-based fallback
    log("🧠 ExplainerAgent: generating template narrative...")
    risk_level = "elevated" if frs_score > 50 else "moderate" if frs_score > 25 else "low"
    top_fid, top_contrib, top_score = top_drivers[0] if top_drivers else ("F4", 0, 50)

    narrative = (
        f"{company} FY{year} has been assessed with a Fraud Risk Score of {frs_score:.1f}/100, "
        f"indicating a {band.lower()} risk level. "
        f"The overall risk profile is {risk_level} based on analysis across 6 AI models.\n\n"
        f"The primary risk driver is {FEATURE_NAMES[top_fid]} (score: {top_score:.1f}/100), "
        f"which contributes most significantly to the overall assessment. "
        f"{'Anomalies detected in financial ratios suggest possible earnings manipulation.' if top_score > 60 else 'Financial ratios appear within acceptable ranges.'} "
        f"{'Peer comparison reveals deviation from industry norms.' if feature_scores.get('F6', 50) > 60 else ''}\n\n"
        f"{'Enhanced monitoring and detailed audit review are recommended.' if frs_score > 50 else 'Continue standard monitoring with periodic reviews.'} "
        f"{'Consider engaging forensic accountants for deeper investigation.' if frs_score > 75 else ''}"
    )
    log("✅ ExplainerAgent: template narrative generated")
    return narrative.strip()


def run_explainer(
    company: str,
    year: int,
    frs_score: float,
    band: str,
    feature_scores: dict,
    status_callback: Optional[Callable] = None,
) -> dict:
    """Main ExplainerAgent entry point."""
    shap_values = compute_shap_values(feature_scores)
    narrative = generate_narrative(
        company, year, frs_score, band,
        feature_scores, shap_values, status_callback
    )
    return {
        "shap_values": shap_values,
        "narrative": narrative,
        "top_driver": max(shap_values, key=lambda k: abs(shap_values[k])),
        "feature_names": FEATURE_NAMES,
    }
