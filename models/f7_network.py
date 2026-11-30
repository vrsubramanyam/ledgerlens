"""
F7 — Related Party Network Graph Analyser
NetworkX + PageRank + cycle detection.
"""
import networkx as nx
import numpy as np
from dataclasses import dataclass, field


@dataclass
class NetworkResult:
    pagerank_score: float       # promoter/key-node PageRank max
    cycle_count: int
    high_value_rpt: float       # related-party transaction value as % of revenue
    normalised: float           # 0–100
    flags: list[str]
    top_nodes: list             # [(node, pagerank), ...]
    detail: str


def compute(transactions: list[dict], revenue: float) -> NetworkResult:
    """
    transactions: list of dicts:
        {from: str, to: str, value: float, type: "loan"|"sale"|"guarantee"|"investment"}
    revenue: total company revenue (for % calculation)
    """
    G = nx.DiGraph()
    total_rpt_value = 0.0

    for t in transactions:
        G.add_edge(t["from"], t["to"],
                   weight=t.get("value", 0),
                   ttype=t.get("type", "unknown"))
        total_rpt_value += t.get("value", 0)

    if G.number_of_nodes() == 0:
        return NetworkResult(0.0, 0, 0.0, 0.0, [], [], "No related-party transactions found.")

    # PageRank
    pr = nx.pagerank(G, weight="weight")
    max_pr = max(pr.values())
    top_nodes = sorted(pr.items(), key=lambda x: -x[1])[:5]

    # Cycles (circular transactions = red flag)
    try:
        cycles = list(nx.simple_cycles(G))
        cycle_count = len(cycles)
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
    if max_pr > 0.3:
        flags.append(f"⚠ High PageRank concentration: {top_nodes[0][0]} = {max_pr:.3f}")

    # Normalise: blend PageRank, cycle count, RPT %
    pr_norm   = min(max_pr / 0.5, 1.0)
    cyc_norm  = min(cycle_count / 5.0, 1.0)
    rpt_norm  = min(rpt_pct / 0.20, 1.0)
    normalised = float((0.4 * pr_norm + 0.3 * cyc_norm + 0.3 * rpt_norm) * 100)

    detail = (f"{G.number_of_nodes()} nodes, {G.number_of_edges()} edges. "
              f"PageRank max = {max_pr:.3f}. "
              f"Cycles = {cycle_count}. "
              f"RPT = {rpt_pct:.1%} of revenue.")

    return NetworkResult(
        pagerank_score=max_pr, cycle_count=cycle_count,
        high_value_rpt=rpt_pct, normalised=normalised,
        flags=flags, top_nodes=top_nodes, detail=detail
    )


# Sample RIL related-party transactions FY2025 (₹ crore, simplified)
RIL_TRANSACTIONS = [
    {"from": "RIL", "to": "Jio Platforms", "value": 12500, "type": "investment"},
    {"from": "RIL", "to": "Reliance Retail", "value": 8200, "type": "loan"},
    {"from": "Jio Platforms", "to": "RIL", "value": 3100, "type": "dividend"},
    {"from": "Reliance Retail", "to": "RIL", "value": 1800, "type": "dividend"},
    {"from": "RIL", "to": "Network18", "value": 950, "type": "guarantee"},
]
