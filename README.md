# Spotify Audio Features: Dimensionality Reduction & Song Clustering

## Project Overview

This project explores the acoustic characteristics of Spotify tracks using dimensionality reduction and unsupervised machine learning.

The main objectives are to:

- Explore and preprocess Spotify audio features.
- Reduce dimensionality using Principal Component Analysis (PCA).
- Visualize song distributions using t-SNE.
- Identify groups of songs using K-Means and DBSCAN.
- Evaluate clustering quality and interpret the resulting groups.

## Dataset

The project uses the Spotify dataset containing 586,672 tracks.

The main analysis focuses on nine audio features:

- Danceability
- Energy
- Loudness
- Speechiness
- Acousticness
- Instrumentalness
- Liveness
- Valence
- Tempo

Tracks with zero tempo are excluded from the baseline analysis, leaving 586,344 tracks.

Dataset files should be placed in the `data/` directory.

## Methodology

1. **Preprocessing:** Feature selection, filtering and standardization.
2. **PCA:** Dimensionality reduction to six principal components, retaining approximately 89.11% of explained variance.
3. **K-Means:** Clustering using three clusters.
4. **DBSCAN:** Density-based clustering for comparison.
5. **t-SNE:** Two-dimensional visualization of the clustering results.
6. **Evaluation:** Silhouette Score, Davies–Bouldin Index, Calinski–Harabasz Index and Adjusted Rand Index.

## Project Structure

- `data/`: **Which you must create yourself** and include the data from [Kaggle - Spotify data](https://www.kaggle.com/datasets/yamaerenay/spotify-dataset-19212020-600k-tracks).
- `notebooks/`: Exploratory analysis and experiments.
- `src/`: Reusable Python modules.
- `pyproject.toml`: Project configuration and Python dependencies.
- `README.md`: Project documentation.
- `Report.pdf`: The PDF with all the details explained.

## Installation

Create and activate a Python virtual environment (Python 3.10 or higher):

```bash
python3 -m venv .venv   
source .venv/bin/activate    #Just activate the venv in your terminal 
```

Install the required dependencies:

```bash
python -m pip install -e ".[dev]"
```

Open the notebook in VS Code or Jupyter and select the virtual environment as the Python kernel.

## Reproducibility

Random seeds are fixed where applicable to support reproducibility. The main K-Means experiments use `random_state=42`.

Clustering experiments are performed on reproducible subsets of the original dataset to reduce computational cost.

## Main Findings

PCA reduces the original nine audio features to six principal components while retaining approximately 89.11% of the variance.

K-Means with three clusters provides interpretable groups characterized by differences in speechiness, acousticness and energy.

DBSCAN identifies density-based structures but produces less balanced groups under the tested configurations.

## Limitations

Clustering results depend on feature selection, preprocessing, sampling and model parameters. The identified groups represent acoustic similarities and should not be interpreted as verified musical genres.
