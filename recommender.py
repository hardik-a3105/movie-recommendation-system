import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity

# Task 1: Load Dataset

df = pd.read_csv("tmdb_5000_movies.csv")

print("Dataset Shape:", df.shape)
print("Columns:", df.columns.tolist())
print(df.head())
print(df.isnull().sum())

# Select required columns
df = df[["title", "overview"]].copy()

df = df.dropna(subset=["title"])
df = df.drop_duplicates(subset=["title"])
df = df.reset_index(drop=True)


# Task 2: Text Preprocessing

def clean_text(text):

    text = text.lower()

    words = text.split()

    words = [
        word for word in words
        if word not in ENGLISH_STOP_WORDS
    ]

    return " ".join(words)


df["clean_text"] = (
    df["overview"]
    .fillna("")
    .str.replace(r"[^a-zA-Z0-9\s]", " ", regex=True)
    .apply(clean_text)
)


# Task 3: TF-IDF Vectorization

vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2)
)

tfidf_matrix = vectorizer.fit_transform(df["clean_text"])

print("TF-IDF Matrix Shape:", tfidf_matrix.shape)


# Task 5: Recommendation Function

def recommend(item_name, top_n=5):

    if item_name not in df["title"].values:
        return []

    index = df[df["title"] == item_name].index[0]

    scores = cosine_similarity(
        tfidf_matrix[index], tfidf_matrix
    ).flatten()

    sorted_indices = scores.argsort()[::-1]

    movie_indices = [
        i for i in sorted_indices if i != index
    ][:top_n]

    return df.iloc[movie_indices]["title"].tolist()


if __name__ == "__main__":

    # Task 4: Compute and store full similarity matrix
    similarity_matrix = cosine_similarity(tfidf_matrix)

    print("Similarity Matrix Shape:", similarity_matrix.shape)

    # Task 5: Test with three movies
    print("\nAvatar Recommendations:")
    print(recommend("Avatar"))

    print("\nInception Recommendations:")
    print(recommend("Inception"))

    print("\nThe Dark Knight Recommendations:")
    print(recommend("The Dark Knight"))