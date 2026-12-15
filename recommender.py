from pathlib import Path
import re
import joblib
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "model"


# ==========================================
# 2. LOAD SAVED COLLABORATIVE MODEL
# ==========================================

collaborative_model = joblib.load(
    MODEL_DIR / "collaborative_model.joblib"
)

movie_user_sparse = collaborative_model["movie_user_sparse"]
movie_ids = collaborative_model["movie_ids"]
movie_id_to_index = collaborative_model["movie_id_to_index"]


# ==========================================
# 3. LOAD MOVIE AND POPULARITY DATA
# ==========================================

movies = pd.read_csv(MODEL_DIR / "movies.csv")
popularity = pd.read_csv(MODEL_DIR / "popularity_model.csv")


# ==========================================
# 4. NORMALISE MOVIE TITLES
# ==========================================

def normalise_title(title):
    """Convert MovieLens titles into a consistent format."""

    title = str(title).strip()

    # Remove the release year
    title = re.sub(r"\s*\(\d{4}\)$", "", title)

    # Move articles from the end to the beginning
    match = re.match(
        r"^(.*),\s*(the|a|an)$",
        title,
        flags=re.IGNORECASE
    )

    if match:
        title = f"{match.group(2)} {match.group(1)}"

    return title.lower().strip()

# ==========================================
# 5. FIND A MOVIE
# ==========================================

def find_movie(movie_title):
    """
    Find a movie using exact, normalised or partial title matching.
    """

    query = str(movie_title).strip()

    if not query:
        return None

    # Exact match
    exact_matches = movies[
        movies["title"].str.lower() == query.lower()
    ]

    if not exact_matches.empty:
        return exact_matches.iloc[0]

    # Normalised match
    normalised_query = normalise_title(query)

    normalised_titles = movies["title"].apply(normalise_title)

    matches = movies[
        normalised_titles == normalised_query
    ]

    if not matches.empty:
        return matches.iloc[0]

    # Partial match
    partial_matches = movies[
        movies["title"].str.contains(
            re.escape(query),
            case=False,
            na=False
        )
    ]

    if not partial_matches.empty:
        return partial_matches.iloc[0]

    return None


# ==========================================
# 6. COLLABORATIVE FILTERING RECOMMENDER
# ==========================================

def recommend_similar_movies(movie_title, top_n=10):
    """
    Recommend similar movies using item-based
    collaborative filtering.
    """

    selected_movie = find_movie(movie_title)

    if selected_movie is None:
        return pd.DataFrame()

    selected_id = selected_movie["movieId"]

    if selected_id not in movie_id_to_index:
        return pd.DataFrame()

    selected_index = movie_id_to_index[selected_id]

    # Calculate similarity against all movies
    similarities = cosine_similarity(
        movie_user_sparse[selected_index],
        movie_user_sparse
    ).flatten()

    # Exclude the selected movie
    similarities[selected_index] = -1

    # Get the highest similarity scores
    top_indices = similarities.argsort()[::-1][:top_n]

    recommendations = pd.DataFrame({
        "movieId": movie_ids[top_indices],
        "similarity_score": similarities[top_indices]
    })

    # Attach movie titles and genres
    recommendations = recommendations.merge(
        movies[["movieId", "title", "genres"]],
        on="movieId",
        how="left"
    )

    return recommendations[
        ["movieId", "title", "genres", "similarity_score"]
    ]


# ==========================================
# 7. POPULARITY-BASED RECOMMENDER
# ===========================
# ==========================================
# 7. POPULARITY-BASED RECOMMENDER
# ==========================================

def recommend_popular_movies(top_n=10):

    recommendations = (
        popularity
        .sort_values("weighted_rating", ascending=False)
        .head(top_n)
        .merge(
            movies[["movieId", "title", "genres"]],
            on="movieId",
            how="left"
        )
    )

    return recommendations


# ==========================================
# 8. MOVIE SEARCH
# ==========================================

def search_movies(search_term):
    search_term = str(search_term).strip()

    if not search_term:
        return movies.head(0)

    normalised_query = normalise_title(search_term)

    normalised_titles = movies["title"].apply(normalise_title)

    return movies[
        normalised_titles.str.contains(
            re.escape(normalised_query),
            case=False,
            na=False
        )
    ].copy()

# ==========================================
# 9. MODEL INFORMATION
# ==========================================

def get_model_info():

    return {
        "total_movies": len(movies),
        "movies_in_collaborative_model": len(movie_ids),
        "total_popularity_records": len(popularity)
    }