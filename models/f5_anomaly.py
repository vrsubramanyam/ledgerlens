"""
F5 — Temporal Anomaly Detection
Isolation Forest on multi-year financial ratios.
(LSTM variant requires 5+ years of data; falls back to IForest when data is short.)
"""
import numpy as np
from dataclasses import dataclass
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


@dataclass
class AnomalyResult:
    anomaly_score: float        # raw IF score (negative = more anomalous)
    normalised: float           # 0–100
    is_anomaly: bool
    anomalous_ratios: list      # [(ratio_name, z_score), ...]
    detail: str


RATIO_COLS = [
    "revenue_growth", "gross_margin", "net_margin",
    "roa", "roe", "debt_to_equity",
    "current_ratio", "receivables_turnover",
]


def _build_ratios(fin_series: list[dict]) -> np.ndarray:
    """fin_series: list of annual dicts, oldest first."""
    rows = []
    for f in fin_series:
        rev   = f.get("revenue", 1)
        rev_p = f.get("revenue_prev", rev)
        rows.append([
            (rev - rev_p) / max(rev_p, 1),
            (rev - f.get("cogs", 0)) / max(rev, 1),
            f.get("net_income", 0) / max(rev, 1),
            f.get("net_income", 0) / max(f.get("total_assets", 1), 1),
            f.get("net_income", 0) / max(f.get("equity", 1), 1),
            f.get("total_debt", 0) / max(f.get("equity", 1), 1),
            f.get("current_assets", 1) / max(f.get("current_liab", 1), 1),
            rev / max(f.get("receivables", 1), 1),
        ])
    return np.array(rows, dtype=float)


def compute(fin_series: list[dict]) -> AnomalyResult:
    """
    fin_series: list of dicts, one per year (3–10 years), oldest first.
    Latest year is fin_series[-1].
    """
    if len(fin_series) < 3:
        return AnomalyResult(0.0, 50.0, False, [],
                             "Insufficient historical data (need ≥ 3 years).")

    X = _build_ratios(fin_series)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    clf = IsolationForest(n_estimators=100, contamination=0.1, random_state=42)
    clf.fit(X_scaled)

    scores = clf.score_samples(X_scaled)   # negative; more negative = anomaly
    latest_score = float(scores[-1])

    # Normalise: score range roughly -0.7 to 0 → 0–100 risk
    normalised = float(np.clip((-latest_score / 0.7) * 100, 0, 100))
    is_anomaly = clf.predict(X_scaled[-1:][0:1])[0] == -1

    # Identify which ratios are most anomalous in the latest year
    z_latest = X_scaled[-1]
    anomalous = sorted(
        zip(RATIO_COLS, z_latest.tolist()),
        key=lambda x: -abs(x[1])
    )[:4]

    detail = (f"Isolation Forest anomaly score = {latest_score:.4f}. "
              f"{'⚠ Anomalous' if is_anomaly else '✓ Normal'} pattern detected. "
              f"Most deviant ratio: {anomalous[0][0]} (z={anomalous[0][1]:.2f})")

    return AnomalyResult(
        anomaly_score=latest_score,
        normalised=normalised,
        is_anomaly=is_anomaly,
        anomalous_ratios=anomalous,
        detail=detail
    )


# Sample multi-year data: RIL FY2021–FY2025 (₹ crore, simplified)
RIL_SERIES = [
    {"revenue": 539238, "revenue_prev": 622809, "cogs": 435000, "net_income": 53739,
     "total_assets": 1341000, "equity": 580000, "total_debt": 331000,
     "current_assets": 280000, "current_liab": 190000, "receivables": 22000},
    {"revenue": 721634, "revenue_prev": 539238, "cogs": 582000, "net_income": 60705,
     "total_assets": 1495000, "equity": 620000, "total_debt": 310000,
     "current_assets": 295000, "current_liab": 200000, "receivables": 24000},
    {"revenue": 876853, "revenue_prev": 721634, "cogs": 695000, "net_income": 66702,
     "total_assets": 1683000, "equity": 680000, "total_debt": 290000,
     "current_assets": 310000, "current_liab": 205000, "receivables": 25138},
    {"revenue": 899042, "revenue_prev": 876853, "cogs": 712000, "net_income": 69621,
     "total_assets": 1791000, "equity": 730000, "total_debt": 310000,
     "current_assets": 320000, "current_liab": 220000, "receivables": 29621},
]
