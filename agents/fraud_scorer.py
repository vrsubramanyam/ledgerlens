"""
FraudScorerAgent — runs F4-F9 models in parallel using ThreadPoolExecutor.
Wraps existing model modules and returns consolidated feature scores.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, Optional


def run_fraud_scorer(financials: dict, status_callback: Optional[Callable] = None) -> dict:
    """
    Run all F4-F9 models in parallel.
    Returns dict of feature results keyed by model ID.
    """
    def log(msg):
        if status_callback:
            status_callback(msg)

    log("📊 FraudScorerAgent: launching F4-F9 models in parallel...")

    payload = {"financials": financials}

    def run_f4():
        from models.f4_beneish import run as f4_run
        return "F4", f4_run(payload)

    def run_f5():
        from models.f5_anomaly import run as f5_run
        return "F5", f5_run(payload)

    def run_f6():
        from models.f6_peer import run as f6_run
        return "F6", f6_run(payload)

    def run_f7():
        from models.f7_network import run as f7_run
        return "F7", f7_run(payload)

    def run_f8():
        from models.f8_auditor_nlp import run as f8_run
        return "F8", f8_run(payload)

    def run_f9():
        from models.f9_mda_tone import run as f9_run
        return "F9", f9_run(payload)

    tasks = [run_f4, run_f5, run_f6, run_f7, run_f8, run_f9]
    results = {}

    with ThreadPoolExecutor(max_workers=6) as executor:
        futures = {executor.submit(fn): fn.__name__ for fn in tasks}
        for future in as_completed(futures):
            try:
                fid, result = future.result()
                results[fid] = result
                score = getattr(result, "score", "?")
                log(f"  ✅ {fid} complete — score: {score}")
            except Exception as e:
                fname = futures[future]
                log(f"  ⚠️ {fname} failed: {str(e)[:60]}")

    log(f"📊 FraudScorerAgent: all models complete ({len(results)}/6)")
    return results
