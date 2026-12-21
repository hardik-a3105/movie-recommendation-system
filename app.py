import streamlit as st
from recommender import df, recommend

st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="🎬"
)

st.title("Movie Recommendation System")

st.write("Select a movie to get similar movie recommendations.")

movie = st.selectbox(
    "Select Movie",
    sorted(df["title"].tolist())
)

if st.button("Recommend"):

    recommendations = recommend(movie)

    st.subheader("Recommended Movies")

    for i, name in enumerate(recommendations, start=1):
        st.write(f"{i}. {name}")