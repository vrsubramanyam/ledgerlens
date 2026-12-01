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
    def yr(suffix, prev_suffix=None):
        d = {
            "revenue":        fin.get(f"revenue_{suffix}", 0),
            "total_assets":   fin.get(f"total_assets_{suffix}", 0),
            "net_income":     fin.get(f"net_income_{suffix}", 0),
            "receivables":    fin.get(f"receivables_{suffix}", 0),
            "cfo":            fin.get(f"cfo_{suffix}", 0),
            "cogs":           fin.get(f"cogs_{suffix}", 0),
            "current_assets": fin.get(f"current_assets_{suffix}", 0),
            "ppe":            fin.get(f"ppe_{suffix}", 0),
            "depreciation":   fin.get(f"depreciation_{suffix}", 0),
            "long_term_debt": fin.get(f"long_term_debt_{suffix}", 0),
            "current_liab":   fin.get(f"current_liab_{suffix}", 0),
            "sga":            fin.get(f"sga_{suffix}", 0),
            # F5 needs equity and total_debt too
            "equity":         max(fin.get(f"total_assets_{suffix}", 0) - fin.get(f"long_term_debt_{suffix}", 0) - fin.get(f"current_liab_{suffix}", 0), 1),
            "total_debt":     fin.get(f"long_term_debt_{suffix}", 0) + fin.get(f"current_liab_{suffix}", 0),
        }
        # revenue_prev: required by F5 for revenue_growth calculation
        if prev_suffix:
            d["revenue_prev"] = fin.get(f"revenue_{prev_suffix}", d["revenue"])
        else:
            d["revenue_prev"] = d["revenue"]  # t2 has no prior — assume flat
        return d
    return [yr("t2", None), yr("t1", "t2"), yr("t", "t1")]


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
    # Thread-safe log: buffer messages from worker threads, flush on main thread
    import threading
    _log_lock = threading.Lock()
    _log_buffer = []

    def log(msg):
        # If called from main thread, emit immediately
        if threading.current_thread() is threading.main_thread():
            if status_callback:
                status_callback(msg)
        else:
            # Worker thread — buffer and flush later
            with _log_lock:
                _log_buffer.append(msg)

    def flush_logs():
        with _log_lock:
            msgs = list(_log_buffer)
            _log_buffer.clear()
        if status_callback:
            for m in msgs:
                status_callback(m)

    log("📊 FraudScorerAgent: launching F4-F9 models in parallel...")

    # ── DEBUG: log key financials and qualitative fields ─────────────────────
    log(f"  [DEBUG] Keys in financials: {sorted(financials.keys())}")
    log(f"  [DEBUG] revenue_t={financials.get('revenue_t')}  net_income_t={financials.get('net_income_t')}  total_assets_t={financials.get('total_assets_t')}")
    log(f"  [DEBUG] auditor_text = {repr(str(financials.get('auditor_text', ''))[:120])}")
    log(f"  [DEBUG] mda_text     = {repr(str(financials.get('mda_text', ''))[:120])}")
    log(f"  [DEBUG] related_party_summary = {repr(str(financials.get('related_party_summary', ''))[:120])}")
    # ── END DEBUG ─────────────────────────────────────────────────────────────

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
        log(f"  [DEBUG F4] receivables_t={financials.get('receivables_t')} cogs_t={financials.get('cogs_t')} ppe_t={financials.get('ppe_t')} cfo_t={financials.get('cfo_t')}")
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
        # F7 scores from:
        #   1. related_party_summary text (NLP — always present from GPT-4o)
        #   2. transactions list (structured — from SEBI/BSE feeds, usually empty)
        rp_text      = financials.get("related_party_summary", "")
        if not isinstance(rp_text, str):
            rp_text = ""
        transactions = financials.get("transactions", [])
        log(f"  [DEBUG F7] rp_text length={len(rp_text)}  preview={repr(rp_text[:150])}")
        log(f"  [DEBUG F7] transactions count={len(transactions)}")
        return "F7", WrappedResult(compute(transactions, revenue,
                                           related_party_text=rp_text, _log=log))

    def run_f8():
        from models.f8_auditor_nlp import compute
        # F8 expects a plain string — use auditor_text if present, else empty string
        text = financials.get("auditor_text", "")
        if not isinstance(text, str):
            text = ""
        log(f"  [DEBUG F8] auditor_text length={len(text)}  preview={repr(text[:150])}")
        return "F8", WrappedResult(compute(text, _log=log))

    def run_f9():
        from models.f9_mda_tone import compute
        # F9 expects (mda_text: str, fin_ctx: dict)
        mda_text = financials.get("mda_text", "")
        if not isinstance(mda_text, str):
            mda_text = ""
        log(f"  [DEBUG F9] mda_text length={len(mda_text)}  preview={repr(mda_text[:150])}")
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
                flush_logs()   # flush any buffered thread logs first
                if status_callback:
                    status_callback(f"  ✅ {fid} complete — score: {result.score:.1f}")
            except Exception as e:
                import traceback
                fid = fname.replace("run_", "").upper()
                tb = traceback.format_exc()
                flush_logs()
                if status_callback:
                    status_callback(f"  ⚠️ {fid} failed: {str(e)[:200]}")
                    status_callback(f"  [DEBUG {fid} TRACEBACK] {tb[-600:]}")
                results[fid] = WrappedResult(50.0)

    flush_logs()  # catch any remaining buffered messages
    if status_callback:
        status_callback(f"📊 FraudScorerAgent: all models complete ({len(results)}/6)")
    return results
