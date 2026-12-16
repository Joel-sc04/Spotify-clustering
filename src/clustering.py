
from sklearn.cluster import KMeans, DBSCAN


def apply_kmeans(X, n_clusters=3, random_state=42, n_init=10):
    """Fit K-Means and return cluster labels and model."""
    model = KMeans(
        n_clusters=n_clusters,
        random_state=random_state,
        n_init=n_init,
    )

    labels = model.fit_predict(X)

    return labels, model


def apply_dbscan(X, eps=1.243, min_samples=12):
    """Fit DBSCAN and return cluster labels and model."""
    model = DBSCAN(
        eps=eps,
        min_samples=min_samples,
    )

    labels = model.fit_predict(X)

    return labels, model