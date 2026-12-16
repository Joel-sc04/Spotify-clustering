
from pathlib import Path
import pandas as pd


def load_tracks(file_path):
    """Load the Spotify tracks dataset."""
    return pd.read_csv(file_path)


def load_artists(file_path):
    """Load the Spotify artists dataset."""
    return pd.read_csv(file_path)


def audit_tracks(df):
    """Return a summary of dataset quality checks."""
    return {
        "n_tracks": len(df),
        "n_features": df.shape[1],
        "missing_values": df.isna().sum(),
        "duplicated_ids": int(df["id"].duplicated().sum()),
        "zero_tempo": int((df["tempo"] == 0).sum()),
        "zero_time_signature": int(
            (df["time_signature"] == 0).sum()
        ),
    }