"""
ReviewGateAgent — Human-in-the-Loop (HITL) checkpoints.
5 gates that pause the pipeline for analyst review/approval.
In agent mode, gates are shown as Streamlit UI elements.
"""
from typing import Callable, Optional


GATES = {
    1: {
        "id": "G1",
        "name": "Data Extraction Review",
        "description": "Verify extracted financial data is accurate before scoring.",
        "triggered_when": lambda frs, scores: True,  # always
    },
    2: {
        "id": "G2",
        "name": "High Beneish Score Alert",
        "description": "F4 Beneish M-Score indicates potential earnings manipulation. Review before proceeding.",
        "triggered_when": lambda frs, scores: scores.get("F4", 0) > 70,
    },
    3: {
        "id": "G3",
        "name": "Anomaly Cluster Review",
        "description": "Multiple anomaly signals detected. Analyst review required.",
        "triggered_when": lambda frs, scores: sum(1 for s in scores.values() if s > 60) >= 3,
    },
    4: {
        "id": "G4",
        "name": "High Risk Confirmation",
        "description": "Overall FRS score is HIGH or CRITICAL. Confirm before generating report.",
        "triggered_when": lambda frs, scores: frs > 65,
    },
    5: {
        "id": "G5",
        "name": "Report Approval",
        "description": "Final review before PDF report is generated and stored.",
        "triggered_when": lambda frs, scores: True,  # always
    },
}


def get_active_gates(frs_score: float, feature_scores: dict) -> list:
    """Return list of gates that should be triggered for this analysis."""
    active = []
    for gate_num, gate in GATES.items():
        if gate["triggered_when"](frs_score, feature_scores):
            active.append({
                "gate_num": gate_num,
                "id": gate["id"],
                "name": gate["name"],
                "description": gate["description"],
            })
    return active


def auto_approve_all(frs_score: float, feature_scores: dict) -> dict:
    """
    Auto-approve all gates (used when running in non-interactive/batch mode).
    Returns approval record.
    """
    gates = get_active_gates(frs_score, feature_scores)
    return {
        gate["id"]: {
            "approved": True,
            "mode": "auto",
            "note": "Auto-approved in batch mode",
        }
        for gate in gates
    }
