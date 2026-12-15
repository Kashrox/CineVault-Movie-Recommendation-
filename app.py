import streamlit as st
import requests
import pandas as pd
import sys
import re
from pathlib import Path


# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


# ==========================================
# 2. IMPORT RECOMMENDATION FUNCTIONS
# ==========================================

from src.recommender import (
    recommend_similar_movies,
    recommend_popular_movies,
    search_movies
)


# ==========================================
# 3. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="CineVault | Movie Recommendations",
    page_icon="🎬",
    layout="wide"
)


# ==========================================
# 4. LOAD POSTER DATA
# ==========================================

@st.cache_data
def load_poster_data():

    poster_file = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "movies_with_tmdb.csv"
    )

    return pd.read_csv(poster_file)


poster_data = load_poster_data()

tmdb_lookup = dict(
    zip(
        poster_data["movieId"].astype(int),
        poster_data["tmdbId"]
    )
)


# ==========================================
# 5. TMDB POSTER RETRIEVAL
# ==========================================

@st.cache_data(ttl=86400)
def get_movie_poster(tmdb_id):

    if pd.isna(tmdb_id):
        return None, "No TMDB ID available"

    token = st.secrets["TMDB_API_TOKEN"]

    url = f"https://api.themoviedb.org/3/movie/{int(tmdb_id)}"

    headers = {
        "Authorization": f"Bearer {token}",
        "accept": "application/json"
    }

    try:

        response = requests.get(
            url,
            headers=headers,
            timeout=15
        )

        if response.status_code != 200:
            return None, f"TMDB HTTP error: {response.status_code}"

        movie_data = response.json()

        poster_path = movie_data.get("poster_path")

        if not poster_path:
            return None, "TMDB has no poster for this movie"

        poster_url = (
            f"https://image.tmdb.org/t/p/w342{poster_path}"
        )

        return poster_url, "Poster retrieved successfully"

    except requests.RequestException as error:

        return None, f"Connection error: {error}"


# ==========================================
# 6. MOVIE TITLE DISPLAY
# ==========================================

def display_title(title):

    title = re.sub(
        r"\s*\(\d{4}\)$",
        "",
        str(title)
    )

    match = re.match(
        r"^(.),\s(the|a|an)$",
        title,
        flags=re.IGNORECASE
    )

    if match:
        title = (
            f"{match.group(2).title()} "
            f"{match.group(1)}"
        )

    return title


# ==========================================
# 7. POSTER DISPLAY FUNCTION
# ==========================================

def display_movie_card(movie, recommendation_type):

    tmdb_id = tmdb_lookup.get(int(movie["movieId"]))

    poster_url, poster_status = get_movie_poster(tmdb_id)

    col1, col2 = st.columns([1, 3])

    with col1:

        if poster_url:

            st.image(
                poster_url,
                width=150
            )

        else:

            st.markdown(
                """
                <div style="
                    height:210px;
                    width:140px;
                    background:#252B42;
                    border-radius:10px;
                    display:flex;
                    align-items:center;
                    justify-content:center;
                    color:#AAB0C5;
                    text-align:center;
                    padding:10px;
                ">
                    Poster unavailable
                </div>
                """,
                unsafe_allow_html=True
            )

    with col2:

        st.markdown(
            f"### {display_title(movie['title'])}"
        )

        st.caption(
            f"Genres: {movie['genres']}"
        )

        if recommendation_type == "collaborative":

            st.write(
                f"Similarity score: "
                f"{movie['similarity_score']:.3f}"
            )

        elif recommendation_type == "popularity":

            st.write(
                f"Weighted rating: "
                f"{movie['weighted_rating']:.2f}"
            )

    st.divider()

    return poster_status


# ==========================================
# 8. CUSTOM DESIGN
# ==========================================

st.markdown(
    """
    <style>

    .stApp {
        background-color: #0B1020;
        color: white;
    }

    h1, h2, h3, p, label {
        color: white !important;
    }

    .hero {
        background: linear-gradient(
            120deg,
            #171F3A,
            #40256B
        );
        padding: 35px;
        border-radius: 18px;
        margin-bottom: 25px;
    }

    .hero h1 {
        font-size: 48px;
        margin-bottom: 5px;
    }

    .hero p {
        color: #D4D8E8 !important;
        font-size: 18px;
    }

    .stButton button {
        background: #8055D9;
        color: white;
        border-radius: 10px;
        border: none;
        width: 100%;
        padding: 10px;
    }

    .stButton button:hover {
        background: #9A75ED;
        color: white;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ==========================================
# 9. HEADER
# ==========================================

st.markdown(
    """
    <div class="hero">
        <h1>CINEVAULT 🎬</h1>
        <p>Stream more. Search less.</p>
        <p>Discover movies based on what you love watching.</p>
    </div>
    """,
    unsafe_allow_html=True
)


# ==========================================
# 10. TMDB CONNECTION TEST
# ==========================================

with st.expander("TMDB poster connection test"):

    matrix_poster, matrix_status = get_movie_poster(603)

    if matrix_poster:

        st.image(matrix_poster, width=180)
        st.success("TMDB connection successful. The Matrix poster was retrieved.")

    else:

        st.error(matrix_status)


# ==========================================
# 11. MOVIE SEARCH
# ==========================================

st.subheader("Discover Your Next Favourite Movie")

search_term = st.text_input(
    "Search for a movie",
    placeholder="Example: The Matrix"
)


if search_term:

    search_results = search_movies(search_term)

    if not search_results.empty:

        movie_options = {}

        for _, row in search_results.iterrows():

            original_title = row["title"]

            year_match = re.search(
                r"\((\d{4})\)$",
                original_title
            )

            if year_match:

                display_name = (
                    f"{display_title(original_title)} "
                    f"({year_match.group(1)})"
                )

            else:

                display_name = display_title(original_title)

            movie_options[display_name] = original_title

        selected_display = st.selectbox(
            "Select a movie",
            list(movie_options.keys())
        )

        selected_movie = movie_options[selected_display]

        if st.button("Find My Recommendations"):

            recommendations = recommend_similar_movies(
                selected_movie,
                top_n=10
            )

            if not recommendations.empty:

                st.success(
                    f"Movies similar to {selected_display}"
                )

                st.subheader("Your Recommended Movies")

                for _, movie in recommendations.iterrows():

                    display_movie_card(
                        movie,
                        "collaborative"
                    )

            else:

                st.warning(
                    "We couldn't find recommendations for this movie."
                )

    else:

        st.info(
            "No matching movies found. Try another title."
        )


# ==========================================
# 12. POPULAR MOVIES
# ==========================================

st.divider()

st.subheader("Popular Movies")

st.write(
    "New to CineVault? Start with movies loved by other viewers."
)

popular_movies = recommend_popular_movies(top_n=10)

for _, movie in popular_movies.iterrows():

    display_movie_card(
        movie,
        "popularity"
    )


# ==========================================
# 13. FOOTER
# ==========================================

st.markdown(
    """
    <div style="
        text-align:center;
        padding:25px;
        color:#AAB0C5;
    ">
        CineVault Movie Recommendation System
        <br>
        Built with Python, Machine Learning and Streamlit.
        <br><br>
        Movie metadata and posters provided by TMDB.
    </div>
    """,
    unsafe_allow_html=True
)