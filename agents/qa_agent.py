"""
ExecutiveQAAgent — Claude Sonnet powered Q&A over the analysis result.
Analyst can ask natural language questions about the fraud risk assessment.
"""
import os
from typing import Optional


SYSTEM_PROMPT = """You are LedgerLens AI — a senior financial fraud analyst assistant specializing
in Indian listed companies. You have deep expertise in:
- Beneish M-Score and earnings manipulation detection
- Anomaly detection in financial time series
- Peer benchmarking and industry norms for Indian companies
- Related-party transaction analysis
- Auditor opinion language and red flags
- MD&A tone and sentiment analysis
- SEBI regulations and Companies Act 2013

You have just completed a fraud risk analysis. Answer the analyst's questions clearly,
specifically, and professionally. Reference the actual scores and data provided.
Always cite which model (F4-F9) is relevant to the question.
If asked for recommendations, be specific and actionable.
Keep responses concise — 3-5 sentences unless detail is requested."""


def build_context(data: dict) -> str:
    """Build analysis context string to pass to Claude."""
    frs = data.get("frs")
    company = data.get("company", "Unknown")
    year = data.get("year", 2024)
    explanation = data.get("explanation", {})

    if not frs:
        return f"Analysis for {company} FY{year} — no scoring data available."

    feature_scores = frs.feature_scores if hasattr(frs, "feature_scores") else {}
    feature_names = {
        "F4": "Beneish M-Score (earnings manipulation)",
        "F5": "Temporal Anomaly Detection (time-series)",
        "F6": "Peer Benchmarking (industry comparison)",
        "F7": "Related-Party Network Graph",
        "F8": "Auditor Opinion NLP",
        "F9": "MD&A Tone Analysis",
    }

    scores_text = "\n".join([
        f"  - {feature_names.get(fid, fid)}: {score:.1f}/100"
        for fid, score in feature_scores.items()
    ])

    shap_text = ""
    if explanation and explanation.get("shap_values"):
        shap = explanation["shap_values"]
        shap_text = "\nSHAP Contributions (impact on FRS score):\n" + "\n".join([
            f"  - {feature_names.get(fid, fid)}: {val:+.2f}"
            for fid, val in sorted(shap.items(), key=lambda x: abs(x[1]), reverse=True)
        ])

    narrative_text = ""
    if explanation and explanation.get("narrative"):
        narrative_text = f"\nAI Narrative Summary:\n{explanation['narrative']}"

    context = f"""
ANALYSIS CONTEXT:
Company: {company}
Financial Year: FY{year}
Overall Fraud Risk Score (FRS): {frs.frs:.1f}/100
Risk Band: {frs.band}
Data Source: {data.get('data_source', 'Manual Input')}

Feature Scores (0=Low Risk, 100=High Risk):
{scores_text}
{shap_text}
{narrative_text}

Scoring methodology: Weighted ensemble of 6 AI models.
Weights: F4=30%, F5=20%, F6=15%, F7=10%, F8=15%, F9=10%
"""
    return context.strip()


def ask_claude(
    question: str,
    context: str,
    chat_history: list,
    status_callback=None,
) -> str:
    """
    Send question to Claude Sonnet with full analysis context.
    Returns Claude's response as a string.
    """
    anthropic_key = os.getenv("ANTHROPIC_API_KEY")
    openai_key = os.getenv("OPENAI_API_KEY")

    # Try Anthropic Claude first
    if anthropic_key:
        try:
            import anthropic
            client = anthropic.Anthropic(api_key=anthropic_key)

            messages = []
            # Add chat history
            for turn in chat_history[-6:]:  # last 6 turns for context
                messages.append({"role": turn["role"], "content": turn["content"]})
            # Add current question
            messages.append({"role": "user", "content": question})

            response = client.messages.create(
                model="claude-sonnet-4-5",
                max_tokens=1024,
                system=SYSTEM_PROMPT + "\n\n" + context,
                messages=messages,
            )
            return response.content[0].text

        except Exception as e:
            if status_callback:
                status_callback(f"Claude error: {e} — trying GPT-4o fallback")

    # Fallback to OpenAI GPT-4o
    if openai_key:
        try:
            from openai import OpenAI
            client = OpenAI(api_key=openai_key)

            messages = [
                {"role": "system", "content": SYSTEM_PROMPT + "\n\n" + context}
            ]
            for turn in chat_history[-6:]:
                messages.append({"role": turn["role"], "content": turn["content"]})
            messages.append({"role": "user", "content": question})

            response = client.chat.completions.create(
                model="gpt-4o",
                messages=messages,
                temperature=0.3,
                max_tokens=1024,
            )
            return response.choices[0].message.content

        except Exception as e:
            return f"Error: {str(e)}"

    return ("No AI API key configured. Please add ANTHROPIC_API_KEY or OPENAI_API_KEY "
            "in your environment settings.")
