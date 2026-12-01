"""
FraudScorerAgent — runs F4-F9 models in parallel using ThreadPoolExecutor.

Model signatures:
  F4: compute(fin: dict)                         → financials dict
  F5: compute(series: list|dict)                 → time-series of financial metrics
  F6: compute(company_ratios: dict, peers: list) → ratios + peer list
  F7: compute(transactions: list, revenue: float)→ related-party transactions + revenue
  F8: compute(text: str)                         → auditor report text
  F9: compute(mda_text: str, fin_ctx: dict)      → MD&A text + financial context dict
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, Optional


def _extract_score(result) -> float:
    """Extract numeric score from any model result shape."""
    if result is None:
        return 50.0
    if isinstance(result, (int, float)):
        return float(result)
    # Try common attribute names
    for attr in ["normalised", "score", "risk_score", "value", "result"]:
        if hasattr(result, attr):
            v = getattr(result, attr)
            if isinstance(v, (int, float)):
                return float(v)
    if isinstance(result, dict):
        for key in ["normalised", "score", "risk_score", "value"]:
            if key in result:
                return float(result[key])
    return 50.0


def _build_time_series(fin: dict) -> list:
    """
    Convert 3-year financials dict into the time-series format F5 expects.
    Returns a list of annual dicts ordered oldest→newest: [t-2, t-1, t]
    """
    def yr(suffix):
        return {
            "revenue":       fin.get(f"revenue_{suffix}", 0),
            "total_assets":  fin.get(f"total_assets_{suffix}", 0),
            "net_income":    fin.get(f"net_income_{suffix}", 0),
            "receivables":   fin.get(f"receivables_{suffix}", 0),
            "cfo":           fin.get(f"cfo_{suffix}", 0),
            "cogs":          fin.get(f"cogs_{suffix}", 0),
            "current_assets":fin.get(f"current_assets_{suffix}", 0),
            "ppe":           fin.get(f"ppe_{suffix}", 0),
            "depreciation":  fin.get(f"depreciation_{suffix}", 0),
            "long_term_debt":fin.get(f"long_term_debt_{suffix}", 0),
            "current_liab":  fin.get(f"current_liab_{suffix}", 0),
            "sga":           fin.get(f"sga_{suffix}", 0),
        }
    return [yr("t2"), yr("t1"), yr("t")]


def _build_ratios(fin: dict) -> dict:
    """Compute financial ratios from raw financials for F6 peer comparison."""
    rev   = max(fin.get("revenue_t", 1), 1)
    cogs  = fin.get("cogs_t", 0)
    ni    = fin.get("net_income_t", 0)
    ta    = max(fin.get("total_assets_t", 1), 1)
    rev1  = max(fin.get("revenue_t1", 1), 1)
    rec   = fin.get("receivables_t", 0)
    ltd   = fin.get("long_term_debt_t", 0)
    ca    = fin.get("current_assets_t", 0)
    cl    = fin.get("current_liab_t", 1)
    return {
        "gross_margin":     (rev - cogs) / rev,
        "net_margin":       ni / rev,
        "roa":              ni / ta,
        "debt_to_equity":   ltd / max(ta - ltd, 1),
        "current_ratio":    ca / max(cl, 1),
        "revenue_growth":   (rev - rev1) / rev1,
        "receivables_days": rec / max(rev / 365, 1),
        "asset_turnover":   rev / ta,
    }


def _default_peers() -> list:
    """Return a minimal default peer set so F6 can always run."""
    return [
        {"gross_margin": 0.30, "net_margin": 0.12, "roa": 0.08,
         "debt_to_equity": 0.40, "current_ratio": 1.5,
         "revenue_growth": 0.10, "receivables_days": 55, "asset_turnover": 0.9},
        {"gross_margin": 0.28, "net_margin": 0.10, "roa": 0.07,
         "debt_to_equity": 0.50, "current_ratio": 1.3,
         "revenue_growth": 0.08, "receivables_days": 60, "asset_turnover": 0.85},
        {"gross_margin": 0.32, "net_margin": 0.14, "roa": 0.09,
         "debt_to_equity": 0.35, "current_ratio": 1.7,
         "revenue_growth": 0.12, "receivables_days": 50, "asset_turnover": 0.95},
    ]


def run_fraud_scorer(financials: dict, status_callback: Optional[Callable] = None) -> dict:
    """
    Run all F4-F9 models in parallel.
    financials: the raw financials dict from DataExtractorAgent.
    Returns dict keyed F4..F9, each value has .score (float) and .normalised attributes.
    """
    def log(msg):
        if status_callback:
            status_callback(msg)

    log("📊 FraudScorerAgent: launching F4-F9 models in parallel...")

    class WrappedResult:
        """Wraps any model result so the pipeline can uniformly access .score/.normalised."""
        def __init__(self, raw):
            self._raw = raw
            self.score      = _extract_score(raw)
            self.normalised = self.score        # alias used by frs_engine
            self.feature_scores = getattr(raw, "feature_scores", {})
            self.detail     = getattr(raw, "detail", str(raw) if not hasattr(raw, "__dict__") else "")
            self.flags      = getattr(raw, "flags", [])

        def __getattr__(self, name):
            return getattr(self._raw, name)

    # Pre-compute derived inputs once (shared across threads)
    time_series  = _build_time_series(financials)
    ratios       = _build_ratios(financials)
    revenue      = financials.get("revenue_t", 1.0)

    def run_f4():
        from models.f4_beneish import compute
        return "F4", WrappedResult(compute(financials))

    def run_f5():
        from models.f5_anomaly import compute
        # F5 expects a time-series list (oldest → newest) or a dict with series key
        try:
            return "F5", WrappedResult(compute(time_series))
        except TypeError:
            # Some versions accept a dict with a "series" key
            return "F5", WrappedResult(compute({"series": time_series}))

    def run_f6():
        from models.f6_peer import compute
        # Try loading project peer set; fall back to built-in defaults
        try:
            from models.f6_peer import SAMPLE_PEERS as peers
        except ImportError:
            peers = _default_peers()
        return "F6", WrappedResult(compute(ratios, peers))

    def run_f7():
        from models.f7_network import compute
        # F7 expects (transactions: list, revenue: float)
        transactions = financials.get("transactions", [])
        return "F7", WrappedResult(compute(transactions, revenue))

    def run_f8():
        from models.f8_auditor_nlp import compute
        # F8 expects a plain string — use auditor_text if present, else empty string
        text = financials.get("auditor_text", "")
        if not isinstance(text, str):
            text = ""
        return "F8", WrappedResult(compute(text))

    def run_f9():
        from models.f9_mda_tone import compute
        # F9 expects (mda_text: str, fin_ctx: dict)
        mda_text = financials.get("mda_text", "")
        if not isinstance(mda_text, str):
            mda_text = ""
        fin_ctx = {
            "actual_revenue_growth": (revenue - financials.get("revenue_t1", revenue)) / max(financials.get("revenue_t1", revenue), 1),
        }
        return "F9", WrappedResult(compute(mda_text, fin_ctx))

    tasks = [run_f4, run_f5, run_f6, run_f7, run_f8, run_f9]
    results = {}

    with ThreadPoolExecutor(max_workers=6) as executor:
        futures = {executor.submit(fn): fn.__name__ for fn in tasks}
        for future in as_completed(futures):
            fname = futures[future]
            try:
                fid, result = future.result()
                results[fid] = result
                log(f"  ✅ {fid} complete — score: {result.score:.1f}")
            except Exception as e:
                fid = fname.replace("run_", "").upper()   # run_f4 → F4
                log(f"  ⚠️ {fid} failed: {str(e)[:100]}")
                results[fid] = WrappedResult(50.0)

    log(f"📊 FraudScorerAgent: all models complete ({len(results)}/6)")
    return results
