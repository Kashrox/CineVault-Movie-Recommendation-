# CineVault: Movie Recommendation System

CineVault recommends 10 movies for any movie a user picks, with real posters from TMDB, in an interactive Streamlit app. It was built by **Pod Vega** as the 10Alytics Data Science and Machine Learning capstone project.

**Contributors:** Akunna Rosemary Israel, Blessing Taonga Zambezi, Nicholas Ebuehi, Feyisayo Margaret Abe

| Component | Status |
| --- | --- |
| Local Streamlit app | Working |
| TMDB posters (local) | Working |
| Streamlit Community Cloud | Pending |

## Results

We evaluated three models offline on 598 users with a per-user 80:20 split (80,896 training and 19,940 test ratings). A rating of 4 or higher counts as relevant.

| Model | Precision@10 | Recall@10 |
| --- | ---: | ---: |
| Popularity-based (weighted rating) | 10.65% | 8.36% |
| Content-based (genres, CountVectorizer + cosine) | 0.92% | 0.98% |
| **Item-based collaborative filtering** | **13.70%** | **14.52%** |

These scores measure user-level recommendations. The app uses an item-to-item workflow, so they are not a direct measure of the live app's performance.

## Data

[MovieLens ml-latest-small](https://grouplens.org/datasets/movielens/) from GroupLens Research: 100,836 ratings of 9,742 movies by 610 users, across 19 genres. `links.csv` provides TMDB IDs for poster retrieval (9,734 movies have one).

## Project structure

```
project root/
├── app/
│   └── app.py                       # Streamlit application
├── src/
│   └── recommender.py               # recommendation logic
├── model/
│   ├── collaborative_model.joblib   # collaborative filtering artefacts
│   ├── popularity_model.csv         # popularity recommendation results
│   └── movies.csv                   # movie metadata used by the app
├── data/processed/
│   ├── movie_ratings.csv
│   └── movies_with_tmdb.csv
├── .streamlit/
│   └── secrets.toml                 # local only, never committed
└── requirements.txt
```

## Run locally (Windows)

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

Create `.streamlit/secrets.toml` in the project root:

```toml
TMDB_API_TOKEN = "<your TMDB API Read Access Token>"
```

Use the **API Read Access Token** (Bearer authentication), not the v3 API key; the v3 key returns HTTP 401. Then start the app:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app\app.py
```

Open http://localhost:8501 and search for *The Matrix*.

## Deploy to Streamlit Community Cloud

1. Make sure `.gitignore` excludes `.streamlit/secrets.toml` and other private files.
2. Push the project to GitHub.
3. In Streamlit Community Cloud, connect the repository and select `app/app.py` as the entry point.
4. Add `TMDB_API_TOKEN` in the app's secrets settings.
5. Deploy, then test search, recommendations and posters with *The Matrix*.

## Limitations

- Genre-only content-based filtering performs poorly offline.
- ml-latest-small is small compared with a commercial platform, and user activity is uneven.
- Future work: hybrid models, richer metadata, better handling of new users and movies, broader evaluation.

## References

- Harper, F. M. & Konstan, J. A. (2015). The MovieLens Datasets: History and Context. *ACM Transactions on Interactive Intelligent Systems*, 5(4). https://doi.org/10.1145/2827872
- [TMDB API](https://developer.themoviedb.org/docs) · [pandas](https://pandas.pydata.org/docs/) · [scikit-learn](https://scikit-learn.org/stable/) · [Streamlit](https://docs.streamlit.io/)

This product uses the TMDB API but is not endorsed or certified by TMDB.
