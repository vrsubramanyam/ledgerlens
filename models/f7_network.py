"""
F7 — Related Party Network Graph Analyser
NetworkX + PageRank + cycle detection.

When structured transactions are available: graph-based scoring (PageRank + cycles + RPT %).
When only text summary available: NLP keyword scoring from related_party_summary.
"""
import re
import networkx as nx
import numpy as np
from dataclasses import dataclass, field


@dataclass
class NetworkResult:
    pagerank_score: float       # promoter/key-node PageRank max
    cycle_count: int
    high_value_rpt: float       # related-party transaction value as % of revenue
    normalised: float           # 0–100
    score: float                # alias for normalised (pipeline uses .score)
    flags: list[str]
    top_nodes: list             # [(node, pagerank), ...]
    detail: str


# ── NLP fallback: keyword scoring from related_party_summary text ─────────────

HIGH_RISK_KW = [
    "circular transaction", "round-tripping", "circular transfer",
    "promoter loan", "promoter advance", "inter-company loan",
    "unsecured loan", "unexplained transfer",
    "fictitious transaction", "sham transaction",
    "frequent auditor change", "auditor resigned",
    "pledge", "hypothecation", "encumbrance",
    "shell company", "subsidiary misuse",
]
MEDIUM_RISK_KW = [
    "related party", "related-party", "promoter", "inter-company",
    "intra-group", "group entity", "associate company",
    "substantial transaction", "significant transaction",
    "loan to", "advance to", "transfer to",
    "above market rate", "below market rate",
    "lack of disclosure", "insufficient disclosure",
    "undisclosed", "not disclosed",
    "raise concerns", "raises concerns",
    "material transaction", "abnormal transaction",
]
CLEAN_KW = [
    "no significant", "no material", "no related-party concerns",
    "no concerns identified", "clean",
    "arm's length", "arms length", "adequately disclosed",
    "properly disclosed", "board approved", "audit committee approved",
    "no loans to promoter", "standard commercial terms",
    "transparent disclosure",
]


def _text_score(text: str) -> tuple:
    """NLP score from related_party_summary. Returns (score_0_100, rationale)."""
    if not text or not text.strip():
        return 20.0, "No related-party text — baseline applied"

    t = text.lower()
    clean_hits = sum(1 for kw in CLEAN_KW if kw in t)
    high_hits  = sum(1 for kw in HIGH_RISK_KW if kw in t)

    # Count medium-risk keywords with negation awareness
    med_hits = 0
    for kw in MEDIUM_RISK_KW:
        pos = t.find(kw)
        if pos == -1:
            continue
        prefix = t[max(0, pos - 40):pos]
        if re.search(r'\b(no|not|without|none|never)\b\s*\w*\s*$', prefix):
            continue  # negated — skip
        med_hits += 1

    if clean_hits >= 2 and high_hits == 0 and med_hits == 0:
        return 15.0, f"Clean: {clean_hits} clean signals, no risk keywords"
    if clean_hits >= 1 and high_hits == 0 and med_hits <= 1:
        return 20.0, f"Mostly clean: {clean_hits} clean signal(s)"
    if high_hits >= 2:
        score = min(80 + high_hits * 3, 95)
        return float(score), f"High risk: {high_hits} high-risk keywords"
    if high_hits == 1:
        return float(min(65 + med_hits * 2, 80)), f"Elevated: 1 high-risk keyword + {med_hits} medium"
    if med_hits >= 4:
        return 60.0, f"Moderate-high: {med_hits} medium-risk signals"
    if med_hits >= 2:
        return 50.0, f"Moderate: {med_hits} medium-risk signals"
    if med_hits == 1:
        return 35.0, f"Low-moderate: 1 medium-risk signal"
    return 25.0, "Low: no specific risk keywords found"


# ── Graph-based scoring ───────────────────────────────────────────────────────

def compute(transactions: list, revenue: float,
            related_party_text: str = "", _log=None) -> NetworkResult:
    """
    transactions: list of dicts:
        {from: str, to: str, value: float, type: "loan"|"sale"|"guarantee"|"investment"}
    revenue: total company revenue in Crore INR (for % calculation)
    related_party_text: GPT-4o summary — used as fallback when transactions is empty
    """
    def log(msg):
        if _log: _log(msg)

    G = nx.DiGraph()
    total_rpt_value = 0.0

    for t in transactions:
        G.add_edge(t["from"], t["to"],
                   weight=t.get("value", 0),
                   ttype=t.get("type", "unknown"))
        total_rpt_value += t.get("value", 0)

    if G.number_of_nodes() == 0:
        # No structured transactions — fall back to NLP scoring from summary text
        text_score, rationale = _text_score(related_party_text)
        log(f"  [F7 INTERNAL] No transactions — NLP fallback: score={text_score:.1f} ({rationale})")
        return NetworkResult(
            pagerank_score=0.0, cycle_count=0, high_value_rpt=0.0,
            normalised=text_score, score=text_score,
            flags=[], top_nodes=[],
            detail=f"NLP fallback: {rationale}",
        )

    # PageRank
    pr = nx.pagerank(G, weight="weight")
    max_pr = max(pr.values())
    top_nodes = sorted(pr.items(), key=lambda x: -x[1])[:5]

    # Cycles (circular transactions = red flag)
    # Only count suspicious cycles — exclude benign return flows like dividends/royalties
    # A cycle is suspicious only if it involves loan, guarantee, or advance type edges
    SUSPICIOUS_TYPES = {"loan", "guarantee", "advance", "unsecured_loan"}
    try:
        all_cycles = list(nx.simple_cycles(G))
        cycle_count = 0
        for cycle in all_cycles:
            # Check edges in the cycle for suspicious types
            cycle_edges = [(cycle[i], cycle[(i+1) % len(cycle)]) for i in range(len(cycle))]
            if any(G[u][v].get("ttype", "") in SUSPICIOUS_TYPES for u, v in cycle_edges):
                cycle_count += 1
    except Exception:
        cycle_count = 0

    # RPT concentration
    rpt_pct = total_rpt_value / max(revenue, 1)

    # Risk flags
    flags = []
    if cycle_count > 0:
        flags.append(f"⚠ {cycle_count} circular transaction cycle(s) detected")
    if rpt_pct > 0.10:
        flags.append(f"⚠ RPT value = {rpt_pct:.1%} of revenue (> 10% threshold)")
    if max_pr > 0.5:
        flags.append(f"⚠ High PageRank concentration: {top_nodes[0][0]} = {max_pr:.3f}")

    # Normalise: blend PageRank, cycle count, RPT %
    # PageRank weight reduced — hub centrality is structural in conglomerates, not fraud signal alone
    pr_norm   = min(max_pr / 0.6, 1.0)   # higher denominator = less sensitive to natural hubs
    cyc_norm  = min(cycle_count / 3.0, 1.0)  # suspicious cycles (loan/guarantee only)
    rpt_norm  = min(rpt_pct / 0.20, 1.0)
    normalised = float((0.25 * pr_norm + 0.45 * cyc_norm + 0.30 * rpt_norm) * 100)

    detail = (f"{G.number_of_nodes()} nodes, {G.number_of_edges()} edges. "
              f"PageRank max = {max_pr:.3f}. "
              f"Cycles = {cycle_count}. "
              f"RPT = {rpt_pct:.1%} of revenue.")

    log(f"  [F7 INTERNAL] Graph: {detail}")

    return NetworkResult(
        pagerank_score=max_pr, cycle_count=cycle_count,
        high_value_rpt=rpt_pct, normalised=normalised, score=normalised,
        flags=flags, top_nodes=top_nodes, detail=detail,
    )


# Sample RIL related-party transactions FY2025 (₹ crore, simplified)
RIL_TRANSACTIONS = [
    {"from": "RIL", "to": "Jio Platforms", "value": 12500, "type": "investment"},
    {"from": "RIL", "to": "Reliance Retail", "value": 8200, "type": "loan"},
    {"from": "Jio Platforms", "to": "RIL", "value": 3100, "type": "dividend"},
    {"from": "Reliance Retail", "to": "RIL", "value": 1800, "type": "dividend"},
    {"from": "RIL", "to": "Network18", "value": 950, "type": "guarantee"},
]
