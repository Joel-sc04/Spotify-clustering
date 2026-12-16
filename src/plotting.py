
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def plot_explained_variance(pca):
    """Plot cumulative explained variance from PCA."""
    cumulative_variance = np.cumsum(
        pca.explained_variance_ratio_
    )

    plt.figure(figsize=(8, 5))
    plt.plot(
        range(1, len(cumulative_variance) + 1),
        cumulative_variance,
        marker="o",
    )
    plt.axhline(
        y=0.85,
        color="red",
        linestyle="--",
        label="85% threshold",
    )
    plt.xlabel("Number of principal components")
    plt.ylabel("Cumulative explained variance")
    plt.title("PCA Explained Variance")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_clusters(X_2d, labels, title="Cluster visualization"):
    """Visualize cluster assignments in two dimensions."""
    plt.figure(figsize=(9, 6))

    sns.scatterplot(
        x=X_2d[:, 0],
        y=X_2d[:, 1],
        hue=labels,
        palette="tab10",
        s=15,
        alpha=0.7,
        legend="full",
    )

    plt.title(title)
    plt.xlabel("Dimension 1")
    plt.ylabel("Dimension 2")
    plt.legend(title="Cluster")
    plt.tight_layout()
    plt.show()


def plot_cluster_profiles(df, labels, features):
    """Plot standardized mean feature values by cluster."""
    data = df[features].copy()
    data["cluster"] = labels

    profiles = data.groupby("cluster")[features].mean()

    # Standardize cluster means using the full sample statistics
    means = data[features].mean()
    stds = data[features].std().replace(0, 1)
    profiles_scaled = (profiles - means) / stds

    plt.figure(figsize=(11, 5))
    sns.heatmap(
        profiles_scaled,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
    )

    plt.title("Cluster Profiles")
    plt.xlabel("Audio features")
    plt.ylabel("Cluster")
    plt.tight_layout()
    plt.show()