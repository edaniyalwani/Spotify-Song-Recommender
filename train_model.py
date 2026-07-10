"""
train_model.py
--------------
Cleans the Spotify genres_v2 dataset and trains a content-based
song recommender.

The original notebook computed distances (euclidean / cosine / correlation)
in a python for-loop against every row in the dataset every time you asked
for a recommendation. That works in a notebook but is far too slow for a
live web app (42k rows x every request). Here we do the same idea properly:

  1. Clean + dedupe the data, merge the two "song title" columns that this
     dataset annoyingly splits across ('song_name' and 'title').
  2. Standardize the audio features (StandardScaler) - same reasoning as
     the notebook: distance metrics need everything on the same scale.
  3. Fit a sklearn NearestNeighbors model (cosine metric, which the
     notebook found gave the most sensible results once features were
     standardized). This is the "trained model" - fitting it once and
     saving it means the web app doesn't need to loop over the whole
     dataset on every request.
  4. Save the model, the scaler, and a clean lookup table of songs to
     /artifacts, so the Streamlit app can just load them.

Run:
    python train_model.py
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
import joblib
import os

DATA_PATH = "genres_v2.csv"
ARTIFACT_DIR = "artifacts"

FEATURE_COLS = [
    "danceability", "energy", "key", "loudness", "mode",
    "speechiness", "acousticness", "instrumentalness",
    "liveness", "valence", "tempo", "duration_ms", "time_signature",
]


def load_and_clean(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)

    # This dataset splits the song title across two columns depending on
    # genre - stitch them back into one clean 'song_title' column.
    df["song_title"] = df["song_name"].fillna(df["title"])
    df = df.dropna(subset=["song_title"])

    # Drop link/metadata columns we don't need for recommendations.
    drop_cols = [c for c in ["Unnamed: 0", "type", "uri", "track_href",
                              "analysis_url", "song_name", "title"] if c in df.columns]
    df = df.drop(columns=drop_cols)

    # Drop exact duplicate songs (same id) and duplicate title+artist-less rows.
    if "id" in df.columns:
        df = df.drop_duplicates(subset=["id"])
    df = df.drop_duplicates(subset=["song_title", "genre"])
    df = df.reset_index(drop=True)
    return df


def train(df: pd.DataFrame):
    X = df[FEATURE_COLS].values
    scaler = StandardScaler().fit(X)
    X_scaled = scaler.transform(X)

    # cosine metric == the "Recommendation System Using Cosine Similarity"
    # section of the original notebook, but fit once instead of looped
    # per-request.
    n_neighbors = min(21, len(df))  # self + up to 20 recommendations
    model = NearestNeighbors(n_neighbors=n_neighbors, metric="cosine")
    model.fit(X_scaled)

    return model, scaler, X_scaled


def main():
    os.makedirs(ARTIFACT_DIR, exist_ok=True)

    print("Loading and cleaning data...")
    df = load_and_clean(DATA_PATH)
    print(f"  -> {len(df)} clean rows, {df['genre'].nunique()} genres")

    print("Training nearest-neighbors recommender...")
    model, scaler, X_scaled = train(df)

    print("Saving artifacts...")
    joblib.dump(model, os.path.join(ARTIFACT_DIR, "nn_model.joblib"))
    joblib.dump(scaler, os.path.join(ARTIFACT_DIR, "scaler.joblib"))

    # Lookup table the app needs: song metadata + the scaled feature vector
    # (saved as separate npy for speed) aligned by row position.
    lookup_cols = ["song_title", "genre", "id"] + FEATURE_COLS
    lookup_cols = [c for c in lookup_cols if c in df.columns]
    df[lookup_cols].to_csv(os.path.join(ARTIFACT_DIR, "songs.csv"), index=False)
    np.save(os.path.join(ARTIFACT_DIR, "X_scaled.npy"), X_scaled)

    print("Done. Artifacts saved to ./artifacts/")
    print("  - nn_model.joblib")
    print("  - scaler.joblib")
    print("  - songs.csv")
    print("  - X_scaled.npy")


if __name__ == "__main__":
    main()
