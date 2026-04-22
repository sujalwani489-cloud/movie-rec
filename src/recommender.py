import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os


class MovieRecommender:
    def __init__(self, movies_path):
        self.movies_path = movies_path
        self.movies = None
        self.genre_matrix = None
        self.indices = None
        self.load_data()
        self.build_model()

    def load_data(self):
        print("Looking for file at:", self.movies_path)

        if not os.path.exists(self.movies_path):
            raise FileNotFoundError(f"File not found: {self.movies_path}")

        self.movies = pd.read_csv(self.movies_path)

        # Keep only needed columns
        self.movies = self.movies[["movieId", "title", "genres"]]

        # Remove missing titles
        self.movies = self.movies.dropna(subset=["title"])

        # Fill missing genres
        self.movies["genres"] = self.movies["genres"].fillna("")

        # Remove duplicate titles
        self.movies = self.movies.drop_duplicates(subset="title").reset_index(drop=True)

    def build_model(self):
        # Convert genres like Action|Comedy into Action Comedy
        self.movies["genres_clean"] = self.movies["genres"].str.replace("|", " ", regex=False)

        # Convert text to numeric vectors
        vectorizer = CountVectorizer(stop_words="english")
        self.genre_matrix = vectorizer.fit_transform(self.movies["genres_clean"])

        # Title to index mapping (case-insensitive)
        self.indices = pd.Series(self.movies.index, index=self.movies["title"].str.lower()).drop_duplicates()

    def recommend(self, movie_title, top_n=5):
        movie_title = movie_title.strip().lower()

        if movie_title not in self.indices:
            return None

        idx = self.indices[movie_title]

        # Compare only one movie against all movies
        movie_vector = self.genre_matrix[idx]
        similarity_scores = cosine_similarity(movie_vector, self.genre_matrix).flatten()

        # Get top similar movie indices
        similar_indices = similarity_scores.argsort()[::-1][1:top_n + 1]

        recommendations = self.movies.iloc[similar_indices][["movieId", "title", "genres"]]
        return recommendations


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    movies_file = os.path.join(base_dir, "data", "movies.csv")

    recommender = MovieRecommender(movies_file)

    print("\nMovie Recommendation System")
    print("-" * 30)

    while True:
        movie_name = input("\nEnter movie name (or type 'exit'): ").strip()

        if movie_name.lower() == "exit":
            print("Goodbye!")
            break

        result = recommender.recommend(movie_name, 5)

        if result is None:
            print("Movie not found. Enter exact title from dataset.")
        else:
            print("\nRecommended Movies:")
            print(result.to_string(index=False))