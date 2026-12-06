"""
LedgerLens LangGraph Pipeline — orchestrates all 5 agents.
State flows: Extract → Score → Explain → Review → Report
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from typing import TypedDict, Optional, Callable, Any, TYPE_CHECKING
from dataclasses import dataclass, field

LANGGRAPH_AVAILABLE = False  # Using sequential pipeline (avoids version conflicts)


# ── Pipeline State ────────────────────────────────────────────────────────────

@dataclass
class PipelineState:
    # Input
    company: str = ""
    year: int = 2024
    # Agent outputs
    financials: Optional[dict] = None
    data_source: str = ""
    extraction_error: Optional[str] = None
    feature_results: dict = field(default_factory=dict)
    frs_result: Any = None
    explanation: Optional[dict] = None
    gates: list = field(default_factory=list)
    gate_approvals: dict = field(default_factory=dict)
    report_ready: bool = False
    # Progress tracking
    current_step: str = "idle"
    steps_completed: list = field(default_factory=list)
    errors: list = field(default_factory=list)


# ── Pipeline Runner ───────────────────────────────────────────────────────────

def run_pipeline(
    company: str,
    year: int,
    status_callback: Optional[Callable] = None,
    gate_callback: Optional[Callable] = None,
    data_source: str = "Auto",
    ticker_override: str = "",
    escalation_config=None,   # models.frs_engine.EscalationConfig or None
) -> PipelineState:
    """
    Run the full LedgerLens agent pipeline.

    Args:
        company: Company name or NSE/BSE symbol
        year: Financial year (e.g. 2024)
        status_callback: fn(message: str) — called for progress updates
        gate_callback: fn(gate: dict) -> bool — called for HITL gates, return True to approve
        data_source: one of Auto / yFinance / NSE Direct / BSE Direct / SEBI / GPT-4o only

    Returns:
        PipelineState with all results populated
    """
    state = PipelineState(company=company, year=year)

    def log(msg):
        if status_callback:
            status_callback(msg)
        state.steps_completed.append(msg)

    # ── Step 1: DataExtractorAgent ─────────────────────────────────────────────
    state.current_step = "extraction"
    log(f"🤖 **DataExtractorAgent** — searching for {company} FY{year} filings...")
    try:
        from agents.data_extractor import run_data_extractor
        extraction = run_data_extractor(company, year, status_callback=log,
                                        data_source=data_source,
                                        ticker_override=ticker_override)
        if extraction.get("error") or not extraction.get("financials"):
            state.extraction_error = extraction.get("error", "No data found")
            log(f"❌ Extraction failed: {state.extraction_error}")
            return state
        state.financials = extraction["financials"]
        state.data_source = extraction.get("source", "unknown")
        log(f"✅ **DataExtractorAgent** complete — source: {state.data_source}")
    except Exception as e:
        state.extraction_error = str(e)
        state.errors.append(f"DataExtractor: {e}")
        log(f"❌ DataExtractorAgent error: {e}")
        return state

    # ── HITL Gate 1: Data Review ───────────────────────────────────────────────
    from agents.review_gate import get_active_gates, GATES
    g1 = {"gate_num": 1, "id": "G1", "name": GATES[1]["name"],
          "description": GATES[1]["description"], "financials": state.financials}
    state.gates.append(g1)
    if gate_callback:
        approved = gate_callback(g1)
        state.gate_approvals["G1"] = approved
        if not approved:
            log("⛔ Gate G1 rejected — pipeline stopped by analyst.")
            return state
    else:
        state.gate_approvals["G1"] = True
        log("✅ Gate G1 auto-approved")

    # ── Step 2: FraudScorerAgent ───────────────────────────────────────────────
    state.current_step = "scoring"
    log("🤖 **FraudScorerAgent** — running F4-F9 models in parallel...")
    try:
        from agents.fraud_scorer import run_fraud_scorer
        state.feature_results = run_fraud_scorer(state.financials, status_callback=log)

        # Compute FRS
        # Try multiple function name patterns
        from models import frs_engine as _frs_mod
        _compute = (
            getattr(_frs_mod, "compute_frs", None) or
            getattr(_frs_mod, "compute", None) or
            getattr(_frs_mod, "score", None) or
            getattr(_frs_mod, "run", None)
        )
        if _compute is None:
            raise ImportError(f"No compute function found in frs_engine. Available: {[x for x in dir(_frs_mod) if not x.startswith('_')]}")
        # frs_engine.compute expects {fid: score_float} dict
        score_dict = {}
        for fid, res in state.feature_results.items():
            if hasattr(res, "score"):
                score_dict[fid] = float(res.score)
            elif isinstance(res, (int, float)):
                score_dict[fid] = float(res)
            else:
                score_dict[fid] = 50.0
        state.frs_result = _compute(score_dict, escalation=escalation_config)
        log(f"✅ **FraudScorerAgent** complete — FRS: {state.frs_result.frs:.1f} ({state.frs_result.band})")
    except Exception as e:
        state.errors.append(f"FraudScorer: {e}")
        log(f"❌ FraudScorerAgent error: {e}")
        return state

    # ── HITL Gates 2-4 (conditional) ──────────────────────────────────────────
    feature_scores = state.frs_result.feature_scores if state.frs_result else {}
    frs_score = state.frs_result.frs if state.frs_result else 0
    # If Rule C/B escalated the band to High/Critical, treat FRS as 66 for gate checks
    # so G4 fires even when the raw numeric FRS is below 65 (e.g. Yes Bank FRS=50.9 → High via Rule C)
    _escalated_band = state.frs_result.band if state.frs_result else "Low"
    _gate_frs = 66.0 if _escalated_band in ("High", "Critical") else frs_score

    for gate_num in [2, 3, 4]:
        gate_def = GATES[gate_num]
        if gate_def["triggered_when"](_gate_frs, feature_scores):
            gate = {
                "gate_num": gate_num,
                "id": gate_def["id"],
                "name": gate_def["name"],
                "description": gate_def["description"],
            }
            state.gates.append(gate)
            if gate_callback:
                approved = gate_callback(gate)
                state.gate_approvals[gate["id"]] = approved
                if not approved:
                    log(f"⛔ Gate {gate['id']} rejected — pipeline stopped.")
                    return state
            else:
                state.gate_approvals[gate["id"]] = True
                log(f"✅ Gate {gate['id']} auto-approved")

    # ── Step 3: ExplainerAgent ─────────────────────────────────────────────────
    state.current_step = "explaining"
    log("🤖 **ExplainerAgent** — computing SHAP values and generating narrative...")
    try:
        from agents.explainer import run_explainer
        state.explanation = run_explainer(
            company=company,
            year=year,
            frs_score=frs_score,
            band=state.frs_result.band,
            feature_scores=feature_scores,
            status_callback=log,
        )
        log("✅ **ExplainerAgent** complete")
    except Exception as e:
        state.errors.append(f"Explainer: {e}")
        log(f"⚠️ ExplainerAgent error (non-fatal): {e}")

    # ── HITL Gate 5: Final Approval ────────────────────────────────────────────
    g5 = {"gate_num": 5, "id": "G5", "name": GATES[5]["name"],
          "description": GATES[5]["description"]}
    state.gates.append(g5)
    if gate_callback:
        approved = gate_callback(g5)
        state.gate_approvals["G5"] = approved
        if not approved:
            log("⛔ Gate G5 rejected — report not generated.")
            return state
    else:
        state.gate_approvals["G5"] = True
        log("✅ Gate G5 auto-approved")

    # ── Step 4: ReportAgent ────────────────────────────────────────────────────
    state.current_step = "reporting"
    log("🤖 **ReportAgent** — assembling final report...")
    state.report_ready = True
    state.current_step = "complete"
    log(f"✅ **Pipeline complete** — {company} FY{year} analysis ready")

    return state
