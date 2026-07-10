"""
Streamlit app for the Spotify content-based song recommender.

Loads the pre-trained NearestNeighbors model + scaler + song table
(produced by train_model.py) and lets the user pick a song and get
similar-sounding recommendations, optionally restricted to the same genre.
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

ARTIFACT_DIR = "artifacts"

FEATURE_COLS = [
    "danceability", "energy", "key", "loudness", "mode",
    "speechiness", "acousticness", "instrumentalness",
    "liveness", "valence", "tempo", "duration_ms", "time_signature",
]

st.set_page_config(page_title="Spotify Song Recommender", page_icon="🎧", layout="centered")


@st.cache_resource
def load_artifacts():
    model = joblib.load(os.path.join(ARTIFACT_DIR, "nn_model.joblib"))
    scaler = joblib.load(os.path.join(ARTIFACT_DIR, "scaler.joblib"))
    songs = pd.read_csv(os.path.join(ARTIFACT_DIR, "songs.csv"))
    X_scaled = np.load(os.path.join(ARTIFACT_DIR, "X_scaled.npy"))
    return model, scaler, songs, X_scaled


def recommend(song_title, n, same_genre_only, model, songs, X_scaled):
    matches = songs.index[songs["song_title"] == song_title].tolist()
    if not matches:
        return None, None
    idx = matches[0]
    query_vec = X_scaled[idx].reshape(1, -1)

    # ask for extra neighbors up front in case we need to filter by genre
    # or skip duplicate titles
    k = min(len(songs), max(n * 5, 50))
    distances, indices = model.kneighbors(query_vec, n_neighbors=k)

    genre = songs.iloc[idx]["genre"]
    results = []
    seen_titles = {song_title}
    for dist, i in zip(distances[0], indices[0]):
        if i == idx:
            continue
        row = songs.iloc[i]
        if same_genre_only and row["genre"] != genre:
            continue
        if row["song_title"] in seen_titles:
            continue
        seen_titles.add(row["song_title"])
        results.append({
            "Song": row["song_title"],
            "Genre": row["genre"],
            "Similarity": round(1 - dist, 3),  # cosine distance -> similarity
        })
        if len(results) >= n:
            break

    return songs.iloc[idx], pd.DataFrame(results)


def main():
    st.title("🎧 Spotify Song Recommender")
    st.write(
        "Pick a song and get recommendations based on audio features "
        "(danceability, energy, tempo, valence, etc.) using a cosine-similarity "
        "nearest-neighbors model."
    )

    model, scaler, songs, X_scaled = load_artifacts()

    all_titles = sorted(songs["song_title"].dropna().unique().tolist())

    col1, col2 = st.columns([3, 1])
    with col1:
        song_title = st.selectbox("Choose a song", options=all_titles, index=None,
                                   placeholder="Start typing a song name...")
    with col2:
        n = st.number_input("How many recommendations?", min_value=1, max_value=20, value=5)

    same_genre_only = st.checkbox("Only recommend songs from the same genre", value=True)

    if song_title:
        query_row, recs = recommend(song_title, n, same_genre_only, model, songs, X_scaled)

        st.subheader(f"Because you liked: {song_title}")
        st.caption(f"Genre: {query_row['genre']}")

        if recs is None or recs.empty:
            st.warning("No recommendations found. Try unchecking 'same genre only'.")
        else:
            st.dataframe(recs, use_container_width=True, hide_index=True)
    else:
        st.info("Select a song above to get started.")


if __name__ == "__main__":
    main()
