import streamlit as st
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

# PAGE CONFIG

st.set_page_config(page_title="Movie Recommender", layout="centered")
st.title("🎬 User-Based Movie Recommendation System")
st.write("Enter your User ID to get personalized movie recommendations!")


# LOAD DATA

@st.cache_data
def load_data():
    cols = ['userId', 'movieId', 'rating', 'timestamp']
    df = pd.read_csv(
        r"C:\Users\Lenovo\Downloads\ml-100k\ml-100k\u1.base",
        sep='\t',
        names=cols
    )
    df.drop(columns=['timestamp'], inplace=True)
    return df

df = load_data()


# USER-MOVIE MATRIX & SIMILARITY

@st.cache_data
def prepare_similarity(df):
    user_movie_matrix = df.pivot_table(
        index='userId',
        columns='movieId',
        values='rating'
    )
    user_movie_filled = user_movie_matrix.fillna(0)
    user_similarity = cosine_similarity(user_movie_filled)
    user_similarity_df = pd.DataFrame(
        user_similarity,
        index=user_movie_matrix.index,
        columns=user_movie_matrix.index
    )
    return user_movie_matrix, user_similarity_df

user_movie_matrix, user_similarity_df = prepare_similarity(df)


# RECOMMENDATION FUNCTION

def recommend_movies(user_id, top_n=5):
    if user_id not in user_similarity_df.index:
        return []

    # Find top 5 similar users
    similar_users = user_similarity_df[user_id].sort_values(ascending=False)[1:6]

    user_ratings = user_movie_matrix.loc[user_id]
    unrated_movies = user_ratings[user_ratings.isna()].index

    recommendations = {}

    for movie in unrated_movies:
        weighted_sum = 0
        sim_sum = 0
        for sim_user, sim_score in similar_users.items():
            rating = user_movie_matrix.loc[sim_user, movie]
            if not pd.isna(rating):
                weighted_sum += sim_score * rating
                sim_sum += sim_score
        if sim_sum > 0:
            recommendations[movie] = weighted_sum / sim_sum

    # Sort by predicted rating
    return sorted(recommendations.items(), key=lambda x: x[1], reverse=True)[:top_n]


# STREAMLIT USER INPUT

user_id = st.number_input(
    "Enter User ID:", 
    min_value=1, 
    max_value=int(df['userId'].max()), 
    step=1
)

top_n = st.number_input(
    "Number of Recommendations:", 
    min_value=1, 
    max_value=20, 
    step=1
)

if st.button("Get Recommendations"):
    results = recommend_movies(user_id, top_n)
    
    if results:
        st.success("Recommended Movies:")
        for movie_id, score in results:
            st.write(f"Movie ID: {movie_id} | Predicted Rating: {score:.2f}")
    else:
        st.warning("No recommendations available for this user.")





