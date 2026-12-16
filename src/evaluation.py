
import numpy as np
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score,
)


def evaluate_clustering(X, labels, sample_size=2000):
    """Evaluate clusters, excluding DBSCAN noise points."""
    labels = np.asarray(labels)

    # Exclude noise observations labeled as -1
    mask = labels != -1
    X_valid = X[mask]
    labels_valid = labels[mask]

    n_clusters = len(np.unique(labels_valid))
    noise_ratio = 1 - np.mean(mask)

    results = {
        "n_clusters": n_clusters,
        "noise_ratio": noise_ratio,
        "silhouette": np.nan,
        "davies_bouldin": np.nan,
        "calinski_harabasz": np.nan,
    }

    # Metrics require at least two valid clusters
    if 2 <= n_clusters < len(labels_valid):
        results["silhouette"] = silhouette_score(
            X_valid,
            labels_valid,
            sample_size=min(sample_size, len(labels_valid)),
            random_state=42,
        )
        results["davies_bouldin"] = davies_bouldin_score(
            X_valid, labels_valid
        )
        results["calinski_harabasz"] = calinski_harabasz_score(
            X_valid, labels_valid
        )

    return results


def compare_clusterings(labels_a, labels_b):
    """Compare two clustering assignments using adjusted Rand index."""
    return adjusted_rand_score(labels_a, labels_b)