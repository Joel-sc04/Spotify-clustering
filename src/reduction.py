
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


def apply_pca(X, n_components=6):
    """Fit PCA and transform the input data."""
    pca = PCA(n_components=n_components)
    X_pca = pca.fit_transform(X)

    return X_pca, pca


def apply_tsne(X, perplexity=30, random_state=42):
    """Project observations into two dimensions for visualization."""
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        learning_rate="auto",
        init="pca",
        random_state=random_state,
    )

    return tsne.fit_transform(X)


def cumulative_explained_variance(pca):
    """Calculate cumulative explained variance."""
    return np.cumsum(pca.explained_variance_ratio_)
