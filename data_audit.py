# ==========================================
# CINEVAULT: DATA AUDITING
# Movie Recommendation System
# ==========================================

import pandas as pd
from pathlib import Path

# 1. Locate project directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# 2. Define dataset paths
MOVIES_PATH = PROJECT_ROOT / "data" / "raw" / "movies.csv"
RATINGS_PATH = PROJECT_ROOT / "data" / "raw" / "ratings.csv"

# 3. Load datasets
movies = pd.read_csv(MOVIES_PATH)
ratings = pd.read_csv(RATINGS_PATH)

print("=" * 50)
print("CINEVAULT DATA AUDIT")
print("=" * 50)

# 4. Dataset dimensions
print("\n1. DATASET DIMENSIONS")
print("Movies:", movies.shape)
print("Ratings:", ratings.shape)

# 5. Dataset information
print("\n2. MOVIES DATA INFORMATION")
movies.info()

print("\n3. RATINGS DATA INFORMATION")
ratings.info()

# 6. Missing values
print("\n4. MISSING VALUES")
print("\nMovies:")
print(movies.isnull().sum())

print("\nRatings:")
print(ratings.isnull().sum())

# 7. Duplicate records
print("\n5. DUPLICATE RECORDS")
print("Movies:", movies.duplicated().sum())
print("Ratings:", ratings.duplicated().sum())

print("\nDuplicate movie IDs:",
      movies["movieId"].duplicated().sum())

print("\nDuplicate user-movie ratings:",
      ratings.duplicated(
          subset=["userId", "movieId"]
      ).sum())

# 8. Unique records
print("\n6. UNIQUE VALUES")
print("Unique movies:", movies["movieId"].nunique())
print("Unique users:", ratings["userId"].nunique())
print("Movies rated:", ratings["movieId"].nunique())

# 9. Extract release year
print("\n7. RELEASE YEAR EXTRACTION")

movies["year"] = movies["title"].str.extract(
    r"\((\d{4})\)\s*$"
)

movies["year"] = pd.to_numeric(
    movies["year"], errors="coerce"
).astype("Int64")

print(movies[["title", "year"]].head(10))
print("Missing release years:", movies["year"].isna().sum())

# 10. Split genres
print("\n8. GENRE EXTRACTION")

movies["genres_list"] = movies["genres"].str.split("|")

print(movies[["title", "genres_list"]].head(10))

# 11. Merge datasets
print("\n9. MERGING DATASETS")

movie_ratings = pd.merge(
    ratings,
    movies,
    on="movieId",
    how="left"
)

print("Merged dataset shape:", movie_ratings.shape)

print("\nMerged dataset preview:")
print(movie_ratings.head())

# 12. Check unmatched movie records
unmatched = movie_ratings["title"].isna().sum()

print("\n10. DATA MATCHING")
print("Unmatched rating records:", unmatched)

print("\n" + "=" * 50)
print("DATA AUDIT COMPLETED")
print("=" * 50)
