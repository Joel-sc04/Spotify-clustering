from sklearn.preprocessing import StandardScaler


AUDIO_FEATURES = [
    "danceability",
    "energy",
    "loudness",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
]


def filter_tracks(df):
    """Exclude tracks with zero tempo for the baseline experiment."""
    return df.loc[df["tempo"] > 0].copy()


def select_audio_features(df):
    """Select the nine audio features used for clustering."""
    return df[AUDIO_FEATURES].copy()


def scale_features(X):
    """Standardize features and return the transformed data and scaler."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, scaler