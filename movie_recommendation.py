import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load movie names
movies = pd.read_csv(
    "dataset/ml-100k/u.item",
    sep="|",
    encoding="latin-1",
    header=None,
    usecols=[0, 1],
    names=["movie_id", "title"]
)

# Load ratings
ratings = pd.read_csv(
    "dataset/ml-100k/u.data",
    sep="\t",
    header=None,
    names=["user_id", "movie_id", "rating", "timestamp"]
)

# Merge datasets
data = pd.merge(ratings, movies, on="movie_id")

# Average rating of each movie
movie_ratings = data.groupby("title")["rating"].mean().sort_values(ascending=False)

print("Top 10 Highest Rated Movies:")
print(movie_ratings.head(10))

# Top 10 most rated movies
popular_movies = data.groupby("title")["rating"].count().sort_values(ascending=False)

print("\nTop 10 Most Rated Movies:")
print(popular_movies.head(10))

# Plot
popular_movies.head(10).plot(kind="bar", figsize=(10,5))
plt.title("Top 10 Most Rated Movies")
plt.xlabel("Movie")
plt.ylabel("Number of Ratings")
plt.tight_layout()
plt.show()

# Movie Recommendation using Collaborative Filtering

movie_matrix = data.pivot_table(index='user_id', columns='title', values='rating')

movie_name = "Star Wars (1977)"

if movie_name in movie_matrix.columns:
    similar_movies = movie_matrix.corrwith(movie_matrix[movie_name])
    corr_df = pd.DataFrame(similar_movies, columns=['Correlation'])
    corr_df.dropna(inplace=True)

    corr_df = corr_df.join(data.groupby('title')['rating'].count())
    corr_df.columns = ['Correlation', 'Number of Ratings']

    recommendations = corr_df[corr_df['Number of Ratings'] > 50] \
        .sort_values('Correlation', ascending=False)

    print("\nTop Recommended Movies:")
    print(recommendations.head(10))