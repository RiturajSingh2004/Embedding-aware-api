"""Cluster items for compaction using agglomerative clustering.

PLAN.md section 8:
- Cluster item embeddings with agglomerative clustering
  (cosine distance threshold 1 - 0.85)
- Singleton clusters of low-importance items merged by time window
  (contiguous 10-turn blocks)
"""

from __future__ import annotations

import numpy as np
from typing import Any

from semstate.types import Item


def cluster_items(
    items: list[Item],
    item_vecs: dict[str, np.ndarray],
    cosine_threshold: float = 0.85,
    time_window: int = 10,
) -> list[list[Item]]:
    """Cluster items by embedding similarity for compaction.

    Args:
        items: List of items to cluster.
        item_vecs: Embeddings keyed by item_id.
        cosine_threshold: Agglomerative clustering threshold (1 - this = distance).
        time_window: Turn window for merging singletons.

    Returns:
        List of item clusters (each cluster is a list of items).
    """
    if not items:
        return []

    if len(items) == 1:
        return [items]

    # Build matrix of items that have embeddings
    items_with_vecs: list[Item] = []
    vecs: list[np.ndarray] = []
    items_without_vecs: list[Item] = []

    for item in items:
        vec = item_vecs.get(item.item_id)
        if vec is not None:
            items_with_vecs.append(item)
            vecs.append(vec)
        else:
            items_without_vecs.append(item)

    if len(items_with_vecs) <= 1:
        # Not enough items with vectors to cluster
        return [items]

    # Agglomerative clustering
    from sklearn.cluster import AgglomerativeClustering

    X = np.array(vecs)
    distance_threshold = 1.0 - cosine_threshold

    clustering = AgglomerativeClustering(
        n_clusters=None,
        distance_threshold=distance_threshold,
        metric="cosine",
        linkage="average",
    )
    labels = clustering.fit_predict(X)

    # Group by cluster label
    clusters: dict[int, list[Item]] = {}
    for label, item in zip(labels, items_with_vecs):
        clusters.setdefault(label, []).append(item)

    # Merge singletons by time window
    singletons: list[Item] = []
    result: list[list[Item]] = []

    for label in sorted(clusters):
        cluster = clusters[label]
        if len(cluster) == 1:
            singletons.append(cluster[0])
        else:
            result.append(cluster)

    # Add items without vectors to singletons
    singletons.extend(items_without_vecs)

    # Merge singletons by contiguous time windows
    if singletons:
        singletons.sort(key=lambda x: x.created_turn)
        current_group: list[Item] = [singletons[0]]
        for s in singletons[1:]:
            if s.created_turn - current_group[0].created_turn <= time_window:
                current_group.append(s)
            else:
                result.append(current_group)
                current_group = [s]
        result.append(current_group)

    return result
