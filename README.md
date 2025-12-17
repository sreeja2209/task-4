# task-4
Hybrid Recommendation System (Streamlit App)  Developed a hybrid movie recommendation system combining collaborative and content-based filtering  Used cosine similarity and TF-IDF for recommendation logic  Built an interactive web app using Streamlit
import pandas as pd
import numpy as np
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer

# ----------------------------
# Dataset
# ----------------------------
data = {
    'User': ['A','A','A','B','B','B','C','C','D'],
    'Movie': ['Inception','Interstellar','Titanic',
              'Inception','Titanic','Avatar',
              'Interstellar','Avatar',
              'Inception'],
    'Rating': [5,4,3,4,5,5,5,4,3],
    'Genre': ['Sci-Fi','Sci-Fi','Romance',
              'Sci-Fi','Romance','Sci-Fi',
              'Sci-Fi','Sci-Fi',
              'Sci-Fi']
}

df = pd.DataFrame(data)

# ----------------------------
# Collaborative Filtering
# ----------------------------
user_movie_matrix = df.pivot_table(
    index='User',
    columns='Movie',
    values='Rating'
).fillna(0)

user_similarity = cosine_similarity(user_movie_matrix)
user_similarity_df = pd.DataFrame(
    user_similarity,
    index=user_movie_matrix.index,
    columns=user_movie_matrix.index
)

def collaborative_recommend(user):
    similar_users = user_similarity_df[user].sort_values(ascending=False)[1:]
    recommendations = set()

    for sim_user in similar_users.index:
        liked = user_movie_matrix.loc[sim_user]
        liked_movies = liked[liked >= 4].index
        for movie in liked_movies:
            if user_movie_matrix.loc[user][movie] == 0:
                recommendations.add(movie)
    return list(recommendations)

# ----------------------------
# Content-Based Filtering
# ----------------------------
movie_genres = df[['Movie','Genre']].drop_duplicates().set_index('Movie')
tfidf = TfidfVectorizer()
tfidf_matrix = tfidf.fit_transform(movie_genres['Genre'])
content_similarity = cosine_similarity(tfidf_matrix)
content_sim_df = pd.DataFrame(
    content_similarity,
    index=movie_genres.index,
    columns=movie_genres.index
)

def content_recommend(movie):
    similar_movies = content_sim_df[movie].sort_values(ascending=False)[1:3]
    return list(similar_movies.index)

# ----------------------------
# Streamlit UI
# ----------------------------
st.title("🎬 Hybrid Movie Recommendation System")

user = st.selectbox("Select User", user_movie_matrix.index)

if st.button("Get Recommendations"):
    collab_recs = collaborative_recommend(user)

    hybrid_recs = set(collab_recs)
    for movie in collab_recs:
        hybrid_recs.update(content_recommend(movie))

    st.subheader("Recommended Movies:")
    if hybrid_recs:
        for m in hybrid_recs:
            st.write("👉", m)
    else:
        st.write("No recommendations available")

