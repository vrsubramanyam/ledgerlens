"""
F6 — Cross-Sectional Peer Benchmarking
K-Means clustering + Z-score outlier detection vs sector peers.
"""
import numpy as np
from dataclasses import dataclass
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


@dataclass
class PeerResult:
    z_scores: dict              # ratio → z-score vs peers
    max_z: float
    outlier_ratios: list        # ratios where |z| > 2
    normalised: float           # 0–100
    cluster_label: int
    cluster_description: str
    detail: str


PEER_RATIOS = ["gross_margin", "net_margin", "roa", "debt_to_equity",
               "current_ratio", "revenue_growth", "receivables_days"]


def compute(company: dict, peers: list[dict]) -> PeerResult:
    """
    company: dict with PEER_RATIOS keys
    peers:   list of similar-sector companies (benchmark universe)
    """
    all_data = peers + [company]
    X = np.array([[d.get(k, 0) for k in PEER_RATIOS] for d in all_data],
                 dtype=float)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Z-scores of company vs peer distribution
    peer_scaled = X_scaled[:-1]
    co_scaled   = X_scaled[-1]

    z_scores = {k: float(co_scaled[i]) for i, k in enumerate(PEER_RATIOS)}

    outlier_ratios = [k for k, z in z_scores.items() if abs(z) > 2.0]
    max_z = max(abs(v) for v in z_scores.values())

    # Normalise risk: max z-score 0–4 → 0–100
    normalised = float(np.clip((max_z / 4.0) * 100, 0, 100))

    # K-Means to identify peer cluster
    n_clusters = min(3, len(peers))
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init="auto")
    kmeans.fit(X_scaled[:-1])
    cluster_label = int(kmeans.predict(X_scaled[-1:])[0])

    descriptions = {0: "High-margin stable", 1: "Growth-oriented", 2: "High-leverage"}
    cluster_description = descriptions.get(cluster_label, f"Cluster {cluster_label}")

    detail = (f"Company z-scores vs {len(peers)} peers. "
              f"Max |z| = {max_z:.2f}. "
              f"Outlier ratios: {', '.join(outlier_ratios) if outlier_ratios else 'None'}. "
              f"Peer cluster: {cluster_description}.")

    return PeerResult(
        z_scores=z_scores, max_z=max_z,
        outlier_ratios=outlier_ratios, normalised=normalised,
        cluster_label=cluster_label,
        cluster_description=cluster_description,
        detail=detail
    )


# Sample peers: large Indian conglomerates / diversified cos FY2025
SAMPLE_PEERS = [
    {"gross_margin": 0.18, "net_margin": 0.08, "roa": 0.05, "debt_to_equity": 0.65,
     "current_ratio": 1.4, "revenue_growth": 0.09, "receivables_days": 28},
    {"gross_margin": 0.22, "net_margin": 0.10, "roa": 0.06, "debt_to_equity": 0.55,
     "current_ratio": 1.6, "revenue_growth": 0.12, "receivables_days": 25},
    {"gross_margin": 0.15, "net_margin": 0.06, "roa": 0.04, "debt_to_equity": 0.80,
     "current_ratio": 1.2, "revenue_growth": 0.07, "receivables_days": 32},
    {"gross_margin": 0.25, "net_margin": 0.12, "roa": 0.07, "debt_to_equity": 0.45,
     "current_ratio": 1.8, "revenue_growth": 0.15, "receivables_days": 22},
    {"gross_margin": 0.19, "net_margin": 0.09, "roa": 0.055, "debt_to_equity": 0.60,
     "current_ratio": 1.5, "revenue_growth": 0.10, "receivables_days": 27},
]

RIL_COMPANY = {
    "gross_margin": 0.208, "net_margin": 0.077, "roa": 0.039,
    "debt_to_equity": 0.425, "current_ratio": 1.45,
    "revenue_growth": 0.025, "receivables_days": 12,
}
