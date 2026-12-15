# CineVault-Movie-Recommendation-
CineVault – An interactive movie recommendation system built with Python and machine learning. Implements popularity-based, content-based and item-based collaborative filtering to recommend movies, evaluates model performance using Precision@10 and Recall@10, and integrates TMDB API for movie posters through a Streamlit application.
# 🎬 CineVault – Movie Recommendation System

### Turning Movie Ratings into Smarter Movie Discovery

**10Alytics Data Science & Machine Learning Capstone Project**  
**Team:** Pod Vega  
**Domain:** Media & Entertainment – Streaming Platforms  
**Specialisation:** Machine Learning

---

## 1. Project Overview

CineVault is an interactive movie recommendation system developed to improve movie discovery on a streaming platform with a catalogue of nearly 10,000 titles.

With thousands of movies available, users can find it difficult to decide what to watch. CineVault addresses this challenge by applying machine learning recommendation techniques to identify movies that users may find interesting.

The project explores and evaluates three recommendation approaches:

- Popularity-Based Filtering
- Content-Based Filtering
- Item-Based Collaborative Filtering

The models were developed using the MovieLens ml-latest-small dataset. Their performance was evaluated using Precision@10 and Recall@10.

The project also includes an interactive Streamlit application that allows users to search for a movie, select a title and receive 10 movie recommendations. TMDB API integration provides movie poster images to improve the application's visual experience.

The project demonstrates the practical application of data science, machine learning, model evaluation, Python development, API integration and interactive application deployment.

## 2. Business Problem

Streaming platforms offer extensive movie catalogues, but having more choices does not necessarily make it easier for users to find something to watch.

Users may spend considerable time browsing through titles without finding movies that match their interests.

This creates an opportunity for recommendation systems to improve content discovery.

CineVault aims to address this problem by developing a system that analyses movie characteristics and historical user ratings to identify potentially relevant movies.

### Project objectives

1. Acquire and explore movie and rating datasets.
2. Clean and prepare the data for machine learning.
3. Perform exploratory data analysis to understand rating behaviour.
4. Develop three recommendation algorithms.
5. Evaluate and compare model performance.
6. Save trained recommendation model artefacts.
7. Develop an interactive Streamlit application.
8. Integrate TMDB to retrieve movie posters.
9. Prepare the application for public deployment through Streamlit Community Cloud.

## 3. Dataset Description

The project uses the **MovieLens ml-latest-small dataset**, provided by GroupLens Research.

### Dataset statistics

| Description | Value |
|---|---:|
| Movie records | 9,742 |
| Rating records | 100,836 |
| Unique users | 610 |
| Unique genres | 19 |
| Distinct movies rated | 9,724 |
| Movies with available TMDB IDs | 9,734 |

### Dataset files

**movies.csv**

Contains:
- movieId
- title
- genres

Used to identify movies and extract genre information for content-based recommendations.

**ratings.csv**

Contains:
- userId
- movieId
- rating
- timestamp

Used to understand user preferences and develop collaborative recommendation models.

**links.csv**

Contains:
- movieId
- imdbId
- tmdbId

Used to connect MovieLens movie records with TMDB movie records for poster retrieval.

**tags.csv**

Contains user-generated movie tags. It was available as supplementary metadata but was not required for the three main recommendation models.

### Data sources

- MovieLens: https://grouplens.org/datasets/movielens/
- TMDB API: https://developer.themoviedb.org/

## 4. Data Preparation and Cleaning

Data preparation was an important stage before model development.

The following activities were performed:

- Loaded the original MovieLens CSV files.
- Inspected dataset dimensions and column structures.
- Checked for missing values.
- Checked for duplicate records.
- Examined unique movie and user identifiers.
- Merged movie and rating information.
- Created processed datasets.
- Prepared training and testing datasets for evaluation.

The merged movie and ratings dataset was saved as:

`data/processed/movie_ratings.csv`

### TMDB metadata preparation

The original movie metadata did not contain TMDB poster image paths.

To support poster integration, we downloaded `links.csv` and merged the TMDB identifiers with the movie metadata.

The resulting dataset contained 9,734 movie records with available TMDB IDs and was saved as:

`data/processed/movies_with_tmdb.csv`

Eight movie records did not have a TMDB ID.

## 5. Exploratory Data Analysis (EDA)

Exploratory Data Analysis was conducted to understand rating distributions, user activity, movie popularity and genre characteristics.

### Key findings

| Metric | Result |
|---|---:|
| Average rating | 3.50 |
| Median rating | 3.50 |
| Most frequent rating | 4.0 |
| Ratings of 3 stars or higher | Approximately 80.1% |
| Average ratings per user | 165.3 |
| Median ratings per user | 70.5 |
| Minimum ratings by a user | 20 |
| Maximum ratings by a user | 2,698 |

### Important observations

**Rating distribution**

Most ratings were concentrated around 3–4 stars, indicating generally positive movie ratings within the dataset.

**User activity**

User engagement varied significantly. Some users rated relatively few movies, while others contributed thousands of ratings.

**Long-tail distribution**

Movie popularity was uneven, with some movies receiving substantially more ratings than others.

These observations helped inform the recommendation approaches and highlighted the importance of evaluating models using held-out data.

## 6. Recommendation Algorithms

Three recommendation approaches were developed and evaluated.

### 6.1 Popularity-Based Filtering

Popularity-based filtering recommends movies according to their overall rating performance and popularity.

A weighted rating formula was implemented to balance average movie ratings with the number of ratings received.

The formula:

\[
WR = \frac{v}{v+m}R + \frac{m}{v+m}C
\]

Where:

- WR = Weighted rating
- R = Average rating of the movie
- v = Number of ratings received by the movie
- m = Minimum rating-count threshold
- C = Global average rating

The global average rating was approximately 3.50, and the minimum rating-count threshold was set using the 90th percentile of rating counts, which was 27.

**Purpose:** To establish a popularity-based recommendation baseline and prevent movies with very few ratings from receiving disproportionately high rankings.

Saved model output:

`model/popularity_model.csv`

### 6.2 Content-Based Filtering

Content-based filtering recommends movies based on similarities in their characteristics.

For CineVault, movie genres were used to represent movie attributes.

Implementation steps:

1. Extracted genre information from movie metadata.
2. Converted genres into numerical vectors using CountVectorizer.
3. Applied cosine similarity to calculate similarities between movies.
4. Identified movies with similar genre profiles.

The resulting genre matrix had dimensions:

`9742 × 24`

**Purpose:** To identify movies with similar characteristics without depending on historical user-rating patterns.

### 6.3 Item-Based Collaborative Filtering

Collaborative filtering identifies relationships between movies using historical user-rating patterns.

The implementation involved:

1. Creating a movie-user rating matrix.
2. Calculating item-to-item cosine similarity.
3. Comparing movies based on user-rating behaviour.
4. Retrieving movies with similar rating patterns.

The collaborative matrix had dimensions:

`8974 × 610`

There were 8,974 movie IDs represented in the collaborative model.

**Purpose:** To discover movie relationships based on user preferences rather than relying solely on genre similarity.

Saved model artefact:

`model/collaborative_model.joblib`

## 7. Model Evaluation

The three recommendation approaches were evaluated using a per-user 80:20 train/test split.

### Dataset split

| Dataset | Records |
|---|---:|
| Training ratings | 80,896 |
| Testing ratings | 19,940 |

A movie rating of 4 or higher was considered relevant.

A total of 598 users were evaluated.

### Evaluation metrics

**Precision@10**

Measures the proportion of the 10 recommended movies that were relevant.

**Recall@10**

Measures the proportion of relevant movies that were successfully included among the 10 recommendations.

### Actual evaluation results

| Recommendation Model | Precision@10 | Recall@10 |
|---|---:|---:|
| Popularity-Based | 10.65% | 8.36% |
| Content-Based | 0.92% | 0.98% |
| Collaborative Filtering | 13.70% | 14.52% |

### Interpretation

Collaborative filtering achieved the strongest results, with:

- Precision@10: 13.70%
- Recall@10: 14.52%

Popularity-based filtering provided a useful baseline.

Content-based filtering using genres alone performed weakest in the offline evaluation.

### Model selection

Based on the evaluation results, collaborative filtering demonstrated the strongest performance among the three approaches.

However, the Streamlit application uses an item-to-item recommendation workflow, while the offline evaluation was conducted using user-level recommendations. These are related but not identical evaluation settings.

The reported metrics should therefore be interpreted as offline model evaluation results, not as direct measurements of the live application's performance.

## 8. Streamlit Application Development

A major deliverable was transforming the recommendation models into an interactive application.

CineVault was developed using Streamlit.

### Application features

**Movie search**

Users can search for a movie by entering its title.

**Movie selection**

Users can select the appropriate movie from the matching search results.

**Movie recommendations**

The application generates 10 movie recommendations based on the selected movie.

**Popularity recommendations**

Users can also explore popular movie suggestions.

**Movie posters**

The application retrieves movie poster images through the TMDB API.

**User interface**

Custom CSS was used to create a visually styled CineVault interface.

### Application architecture

The project separates the application interface from the recommendation logic.

- `app/app.py` – Streamlit interface and user interaction.
- `src/recommender.py` – recommendation functions and movie search logic.
- `model/` – saved model artefacts.
- `data/processed/` – processed movie metadata.

This separation makes the application easier to maintain and develop.

## 9. Continuous Testing and Debugging

Testing was carried out throughout application development to verify that the recommendation functions and Streamlit interface worked correctly.

### The Matrix testing example

The Matrix (1999) was used as a practical test movie during development.

Its MovieLens title was stored as:

`Matrix, The (1999)`

Its MovieLens movie ID was:

`2571`

The testing process included the following stages.

**Stage 1: Testing movie search**

We searched for:

`The Matrix`

The search function returned relevant movie matches, including the original Matrix movie and related titles.

**Stage 2: Testing movie identification**

We verified that the correct movie could be identified.

The original title was stored in the dataset as `Matrix, The (1999)`.

We improved the display formatting so that it could be presented as `The Matrix (1999)` in the application.

**Stage 3: Testing recommendations**

We passed the selected movie into the recommendation function.

The function successfully returned 10 recommendations.

Examples from the tested output included:

- Star Wars: Episode V – The Empire Strikes Back
- Fight Club
- Saving Private Ryan
- Star Wars: Episode IV – A New Hope
- The Lord of the Rings: The Return of the King
- The Sixth Sense

**Stage 4: Testing the Streamlit interface**

We tested the movie search and recommendation process through the actual Streamlit application.

This helped confirm that the interface could communicate with the recommendation functions.

**Stage 5: Debugging and corrections**

During development, several issues were identified and resolved:

- Incorrect project root path resolution.
- Incorrect use of Python's `__file__` variable.
- Syntax errors caused by duplicated import statements.
- Missing or incorrect function imports.
- File and model loading path issues.

The correct project root configuration was:

`PROJECT_ROOT = Path(__file__).resolve().parents[1]`

**Stage 6: Local application testing**

The application was launched from the project root using:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app\app.py
```

The application was accessible locally at:

`http://localhost:8501`

The local server was also checked to confirm that it was responding.

This iterative process allowed us to identify errors, correct them and retest the application.

## 10. TMDB API Integration – Movie Poster Retrieval

An important application improvement was integrating TMDB to display movie posters.

### Why TMDB?

MovieLens provides movie identifiers and metadata, but our application needed an external source for movie poster images.

We used the TMDB identifiers from `links.csv` to connect our movie records to TMDB.

### Integration process

1. Obtained the TMDB API Read Access Token.
2. Merged TMDB IDs into the movie metadata.
3. Stored the token in Streamlit secrets.
4. Used Bearer authentication to make API requests.
5. Retrieved movie details and poster paths.
6. Constructed poster image URLs.
7. Displayed the posters in the Streamlit application.

### Authentication issue encountered

Initially, the application displayed a poster-unavailable message.

The TMDB connection returned:

`HTTP 401 – Unauthorized`

This indicated that TMDB was rejecting the authentication credentials.

We investigated the problem and corrected the authentication configuration by using the API Read Access Token rather than the v3 API key.

We also corrected the location of the Streamlit secrets file.

The correct local configuration path is:

`.streamlit/secrets.toml`

The token is stored securely and is not hardcoded into the application.

After correcting the authentication and restarting Streamlit, the TMDB poster integration worked successfully.

**Security note:** The actual API token must never be committed to GitHub or displayed in this README.

## 11. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| pandas | Data manipulation and preparation |
| NumPy | Numerical operations |
| scikit-learn | Machine learning and cosine similarity |
| SciPy | Sparse matrix operations |
| joblib | Saving and loading model artefacts |
| Streamlit | Interactive application |
| Requests | TMDB API requests |
| TMDB API | Movie metadata and poster images |
| GitHub | Version control and project repository |
| Streamlit Community Cloud | Planned public application deployment |

## 12. Project Structure

```text
cinevault-movie-recommendation-system/
│
├── app/
│   └── app.py
│
├── src/
│   └── recommender.py
│
├── data/
│   ├── raw/
│   │   ├── movies.csv
│   │   ├── ratings.csv
│   │   ├── links.csv
│   │   └── tags.csv
│   │
│   └── processed/
│       ├── movie_ratings.csv
│       └── movies_with_tmdb.csv
│
├── model/
│   ├── collaborative_model.joblib
│   ├── popularity_model.csv
│   └── movies.csv
│
├── notebooks/
│   └── CineVault_Movie_Recommendation_System.ipynb
│
├── .streamlit/
│   └── secrets.toml
│
├── .gitignore
├── requirements.txt
└── README.md
```

**Note:** `.streamlit/secrets.toml` is used locally but must be excluded from the public GitHub repository. Streamlit Community Cloud secrets must be configured separately.

## 13. Installation and Setup

### Prerequisites

- Python 3.10 or later.
- Git.
- A GitHub account.
- A TMDB API Read Access Token for poster integration.

### Step 1: Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/cinevault-movie-recommendation-system.git
```

### Step 2: Navigate into the project

```bash
cd cinevault-movie-recommendation-system
```

### Step 3: Create a virtual environment

Windows:

```powershell
python -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 4: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Configure TMDB secrets

Create a `.streamlit` folder in the project root.

Inside it, create `secrets.toml`:

```toml
TMDB_API_TOKEN = "YOUR_TMDB_API_READ_ACCESS_TOKEN"
```

Never upload this file to GitHub.

### Step 6: Run the application

From the project root:

```bash
streamlit run app/app.py
```

The application should open in your browser at:

`http://localhost:8501`

## 14. Streamlit Community Cloud Deployment

The application has been developed and tested locally.

The next deployment milestone is Streamlit Community Cloud.

Planned deployment steps:

1. Finalise the GitHub repository.
2. Verify all required application, model and data files.
3. Ensure `.gitignore` excludes private secrets and unnecessary files.
4. Confirm that `requirements.txt` contains the required dependencies.
5. Connect the GitHub repository to Streamlit Community Cloud.
6. Select `app/app.py` as the application entry point.
7. Add `TMDB_API_TOKEN` in the cloud application's secrets settings.
8. Deploy the application.
9. Test movie search and recommendation functionality online.
10. Confirm that TMDB posters load successfully.

**Deployment status:** Local application and TMDB poster integration are working. Public Streamlit Community Cloud deployment remains pending.

## 15. Limitations

The project has several limitations:

- The MovieLens ml-latest-small dataset is relatively small compared with commercial streaming-platform datasets.
- Genre-only content-based filtering performed weakly in our offline evaluation.
- User activity varies significantly, creating sparsity challenges.
- Some movies have limited rating information.
- The live item-to-item recommendation workflow is not identical to the offline user-level evaluation.
- Public cloud deployment and online testing are not yet complete.

## 16. Future Improvements

Potential areas for further development include:

1. Hybrid recommendation models combining collaborative and content-based filtering.
2. Incorporating richer movie metadata.
3. Improving recommendations for new users and movies.
4. Exploring additional model evaluation approaches.
5. Improving personalisation.
6. Expanding the user interface and movie discovery experience.
7. Completing cloud deployment and online testing.

## 17. Key Project Outcomes

CineVault demonstrates the practical development of a machine learning recommendation system.

The project involved:

- Dataset acquisition and preparation.
- Exploratory data analysis.
- Development of three recommendation approaches.
- Model comparison and evaluation.
- Saving and reusing trained model artefacts.
- Interactive application development.
- API integration.
- Continuous testing and debugging.
- Preparation for cloud deployment.

The offline evaluation identified collaborative filtering as the strongest-performing approach among the three models.

The Streamlit application successfully demonstrates movie search, recommendation generation and movie poster retrieval.

## 18. Contributors

**Pod Vega – 10Alytics**

- Akunna Rosemary Israel
- Blessing Taonga Zambezi
- Nicholas Ebuehi
- Feyisayo Margaret Abe

## 19. References

1. Harper, F. M. & Konstan, J. A. (2015). The MovieLens Datasets: History and Context. *ACM Transactions on Interactive Intelligent Systems*, 5(4).
2. GroupLens Research – MovieLens Dataset: https://grouplens.org/datasets/movielens/
3. TMDB Developer Documentation: https://developer.themoviedb.org/
4. Python Documentation: https://docs.python.org/
5. pandas Documentation: https://pandas.pydata.org/docs/
6. scikit-learn Documentation: https://scikit-learn.org/stable/
7. Streamlit Documentation: https://docs.streamlit.io/

---

## Acknowledgements

We acknowledge 10Alytics for providing the learning environment and practical project experience that supported the development of this capstone.

**CineVault – Turning Movie Ratings into Smarter Movie Discovery.**

*Built by Pod Vega.*
