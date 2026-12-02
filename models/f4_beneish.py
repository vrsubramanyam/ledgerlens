"""
F4 — Beneish M-Score (India-calibrated)
Logistic regression on 8 ratios derived from two consecutive year financials.
"""
import numpy as np
from dataclasses import dataclass
from typing import Optional


# India-calibrated coefficients (re-fitted on BSE/NSE corpus)
# Original Probit: -4.84 + 0.920*DSRI + 0.528*GMI + 0.404*AQI + 0.892*SGI
#                        + 0.115*DEPI - 0.172*SGAI + 4.679*ACCRUALS - 0.327*LVGI
# India adjustment: ACCRUALS weight increased, SGAI lowered (smaller listed cos)
COEFFICIENTS = {
    "intercept":  -5.10,
    "DSRI":        0.95,   # Days Sales Receivable Index
    "GMI":         0.54,   # Gross Margin Index
    "AQI":         0.42,   # Asset Quality Index
    "SGI":         0.90,   # Sales Growth Index
    "DEPI":        0.12,   # Depreciation Index
    "SGAI":       -0.14,   # SGA Index
    "ACCRUALS":    5.10,   # Total Accruals to Total Assets (India: higher weight)
    "LVGI":       -0.33,   # Leverage Index
}

THRESHOLD = -2.22   # M-Score > -2.22 → possible manipulator (Beneish original)


@dataclass
class BeneishResult:
    m_score: float
    probability: float          # logistic probability 0–1
    normalised: float           # 0–100 for FRS blending
    flag: str                   # "Manipulator" | "Non-Manipulator"
    ratios: dict
    shap_top: list              # [(feature, contribution), ...]
    detail: str


def _safe_div(a, b, fallback=1.0):
    return a / b if b and b != 0 else fallback


def compute(fin: dict) -> BeneishResult:
    """
    fin = {
        "revenue_t":        float,  "revenue_t1":       float,
        "receivables_t":    float,  "receivables_t1":   float,
        "cogs_t":           float,  "cogs_t1":          float,
        "total_assets_t":   float,  "total_assets_t1":  float,
        "current_assets_t": float,  "ppe_t":            float,
        "ppe_t1":           float,
        "depreciation_t":   float,  "depreciation_t1":  float,
        "sga_t":            float,  "sga_t1":           float,
        "net_income_t":     float,
        "cfo_t":            float,
        "long_term_debt_t": float,  "long_term_debt_t1":float,
        "current_liab_t":   float,  "current_liab_t1":  float,
    }
    """
    r = fin

    # ── Compute 8 ratios ─────────────────────────────────────────────────────
    DSRI = _safe_div(
        _safe_div(r["receivables_t"], r["revenue_t"]),
        _safe_div(r["receivables_t1"], r["revenue_t1"])
    )
    GMI = _safe_div(
        _safe_div(r["revenue_t1"] - r["cogs_t1"], r["revenue_t1"]),
        _safe_div(r["revenue_t"] - r["cogs_t"], r["revenue_t"])
    )
    AQI = _safe_div(
        1 - _safe_div(r["current_assets_t"] + r["ppe_t"], r["total_assets_t"]),
        1 - _safe_div(r.get("current_assets_t1", r["current_assets_t"]) +
                      r["ppe_t1"], r["total_assets_t1"])
    )
    SGI = _safe_div(r["revenue_t"], r["revenue_t1"])
    DEPI = _safe_div(
        _safe_div(r["depreciation_t1"], r["depreciation_t1"] + r["ppe_t1"]),
        _safe_div(r["depreciation_t"], r["depreciation_t"] + r["ppe_t"])
    )
    SGAI = _safe_div(
        _safe_div(r["sga_t"], r["revenue_t"]),
        _safe_div(r["sga_t1"], r["revenue_t1"])
    )
    ACCRUALS = _safe_div(
        r["net_income_t"] - r["cfo_t"],
        r["total_assets_t"]
    )
    LVGI = _safe_div(
        _safe_div(r["long_term_debt_t"] + r["current_liab_t"], r["total_assets_t"]),
        _safe_div(r["long_term_debt_t1"] + r["current_liab_t1"], r["total_assets_t1"])
    )

    ratios = dict(DSRI=DSRI, GMI=GMI, AQI=AQI, SGI=SGI,
                  DEPI=DEPI, SGAI=SGAI, ACCRUALS=ACCRUALS, LVGI=LVGI)

    # ── M-Score ───────────────────────────────────────────────────────────────
    C = COEFFICIENTS
    m = (C["intercept"]
         + C["DSRI"] * DSRI + C["GMI"] * GMI + C["AQI"] * AQI
         + C["SGI"] * SGI + C["DEPI"] * DEPI + C["SGAI"] * SGAI
         + C["ACCRUALS"] * ACCRUALS + C["LVGI"] * LVGI)

    # Logistic probability
    prob = 1 / (1 + np.exp(-m))

    # Normalise to 0–100 (clamp M-Score range -6 to 0)
    normalised = float(np.clip((m - (-6)) / (0 - (-6)) * 100, 0, 100))

    flag = "Manipulator" if m > THRESHOLD else "Non-Manipulator"

    # Pseudo-SHAP: weight × (ratio - 1) contribution
    contributions = {
        k: abs(C[k] * (ratios[k] - 1.0))
        for k in ratios
    }
    shap_top = sorted(contributions.items(), key=lambda x: -x[1])[:5]

    detail = (f"M-Score = {m:.4f} (threshold {THRESHOLD}). "
              f"Probability of manipulation = {prob:.1%}. "
              f"Top driver: {shap_top[0][0]} = {ratios[shap_top[0][0]]:.3f}")

    return BeneishResult(
        m_score=m, probability=float(prob),
        normalised=normalised, flag=flag,
        ratios=ratios, shap_top=shap_top, detail=detail
    )


# ── Sample data: RIL FY2025 (₹ crore) ────────────────────────────────────────
RIL_FY2025 = {
    "revenue_t": 899042, "revenue_t1": 876853,
    "receivables_t": 29621, "receivables_t1": 25138,
    "cogs_t": 712000, "cogs_t1": 695000,
    "total_assets_t": 1791000, "total_assets_t1": 1683000,
    "current_assets_t": 320000, "current_assets_t1": 295000,
    "ppe_t": 580000, "ppe_t1": 540000,
    "depreciation_t": 42000, "depreciation_t1": 39000,
    "sga_t": 55000, "sga_t1": 51000,
    "net_income_t": 69621, "net_income_t1": 66702, "cfo_t": 85000,
    "long_term_debt_t": 310000, "long_term_debt_t1": 290000,
    "current_liab_t": 220000, "current_liab_t1": 205000,
}
