import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import OneHotEncoder

# Load dataset
df = pd.read_csv("movies.csv")

print("Movies Dataset:")
print(df)

# Convert genre to numerical using OneHotEncoding
encoder = OneHotEncoder()
genre_matrix = encoder.fit_transform(df[["Genre"]]).toarray()

# Compute similarity
similarity = cosine_similarity(genre_matrix)

# Recommendation function
def recommend(movie_name):
    if movie_name not in df["Title"].values:
        print("Movie not found!")
        return
    
    index = df[df["Title"] == movie_name].index[0]
    scores = list(enumerate(similarity[index]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    print(f"\nRecommendations for {movie_name}:")
    for i in scores[1:4]:
        print(df.iloc[i[0]]["Title"])

# Test
recommend("Inception")
