import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load datasets
movies = pd.read_csv("movies.csv")
credits = pd.read_csv("credits.csv")

# Merge datasets
movies = movies.merge(credits, on='title')

# Keep important columns
movies = movies[['movie_id', 'title', 'overview', 'genres']]

# Remove missing data
movies.dropna(inplace=True)

# Convert overview to string
movies['overview'] = movies['overview'].astype(str)

# Create tags
movies['tags'] = movies['overview'] + movies['genres']

# Vectorization
cv = CountVectorizer(max_features=5000, stop_words='english')

vectors = cv.fit_transform(movies['tags']).toarray()

# Similarity matrix
similarity = cosine_similarity(vectors)

# Recommendation function
def recommend(movie):

    movie_index = movies[movies['title'] == movie].index[0]

    distances = similarity[movie_index]

    movies_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )[1:6]

    recommended_movies = []

    for i in movies_list:
        recommended_movies.append(movies.iloc[i[0]].title)

    return recommended_movies

# Streamlit UI
st.title("Movie Recommendation System")

selected_movie = st.selectbox(
    "Choose a movie",
    movies['title'].values
)

if st.button("Recommend"):

    recommendations = recommend(selected_movie)

    st.write("Recommended Movies:")

    for movie in recommendations:
        st.write(movie)