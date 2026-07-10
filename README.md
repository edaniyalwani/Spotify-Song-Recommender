# Spotify Song Recommender

A content-based song recommender (cosine-similarity nearest neighbors on
audio features: danceability, energy, tempo, valence, etc.), built from
the EDA notebook, packaged as a Streamlit app.

## Project structure

```
spotify_recommender/
├── app.py                # Streamlit app
├── train_model.py        # Cleans data + trains the model
├── requirements.txt
├── genres_v2.csv         # raw dataset (only needed to retrain)
└── artifacts/            # pre-trained model, already generated for you
    ├── nn_model.joblib
    ├── scaler.joblib
    ├── songs.csv
    └── X_scaled.npy
```

The model is already trained — `artifacts/` is ready to go. You only need
`train_model.py` again if you want to retrain on new/different data.

## 1. Run it locally first

```bash
cd spotify_recommender
pip install -r requirements.txt
streamlit run app.py
```

It should open at `http://localhost:8501`.

## 2. Put it on GitHub

Streamlit Community Cloud deploys directly from a GitHub repo.

```bash
cd spotify_recommender
git init
git add app.py train_model.py requirements.txt artifacts README.md
# genres_v2.csv is optional to commit — it's only needed for retraining,
# not for running the app (the artifacts/ folder already has what it needs)
git commit -m "Spotify song recommender"
```

Then create a new repo on GitHub (e.g. `spotify-recommender`) and push:

```bash
git remote add origin https://github.com/<your-username>/spotify-recommender.git
git branch -M main
git push -u origin main
```

If you don't have `git`/GitHub set up yet: create an account at
github.com, create a new repository from the "+" menu in the top right,
then follow the "push an existing repository" instructions it shows you.

## 3. Deploy on Streamlit Community Cloud

1. Go to **share.streamlit.io** and sign in with your GitHub account.
2. Click **"Create app"** → **"Deploy a public app from GitHub"**.
3. Pick your repository, branch (`main`), and set the main file path to
   `app.py`.
4. Click **Deploy**. First build takes a minute or two while it installs
   `requirements.txt`.

Your app will be live at a URL like:
`https://<your-app-name>.streamlit.app`

## Retraining on new data

Replace `genres_v2.csv` with your new dataset (same column names) and run:

```bash
python train_model.py
```

This regenerates everything in `artifacts/`. Commit and push the updated
`artifacts/` folder and Streamlit Cloud will redeploy automatically.

## Notes on the model

The original notebook computed euclidean/cosine/correlation distance
against every song in a python loop, every time you asked for a
recommendation — fine in a notebook, too slow for a live app with 42k
rows. `train_model.py` does the same thing conceptually (standardize
audio features, use cosine distance — the notebook's own conclusion was
that cosine gave the most sensible rankings) but fits a single
`sklearn.neighbors.NearestNeighbors` model once and saves it, so the
Streamlit app just loads it and looks up neighbors instantly.

It also merges the `song_name` / `title` columns, since this dataset
splits song titles across both columns depending on genre, and drops
~24k unusable rows that had no title at all.
