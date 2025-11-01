"""Movie Recommender Demo (content + collaborative)
Run: python movie_recommender.py
"""
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def create_sample_data():
    movies = pd.DataFrame([
        {"movieId":1,"title":"Toy Story (1995)","genres":"Adventure|Animation|Children|Comedy|Fantasy","description":"Toys come to life."},
        {"movieId":2,"title":"Jumanji (1995)","genres":"Adventure|Children|Fantasy","description":"Magical board game."},
        {"movieId":3,"title":"Grumpier Old Men (1995)","genres":"Comedy|Romance","description":"Neighbors feud."},
        {"movieId":4,"title":"Waiting to Exhale (1995)","genres":"Comedy|Drama|Romance","description":"Friendship of four women."},
        {"movieId":5,"title":"Father of the Bride Part II (1995)","genres":"Comedy","description":"Family comedy sequel."},
        {"movieId":6,"title":"Inception (2010)","genres":"Action|Sci-Fi","description":"Dream heist."},
    ])
    ratings = pd.DataFrame([
        {"userId":1,"movieId":6,"rating":5},
        {"userId":1,"movieId":1,"rating":4},
        {"userId":2,"movieId":1,"rating":5},
        {"userId":2,"movieId":2,"rating":3},
        {"userId":3,"movieId":3,"rating":4},
        {"userId":3,"movieId":5,"rating":3.5},
        {"userId":4,"movieId":6,"rating":4},
        {"userId":4,"movieId":3,"rating":4.5},
        {"userId":5,"movieId":2,"rating":4},
        {"userId":5,"movieId":4,"rating":4.5},
    ])
    return movies, ratings

def content_recommender(movies, title, k=5):
    movies = movies.copy()
    movies['content'] = (movies['description'].fillna('') + ' ' + movies['genres'].fillna('')).str.lower()
    tfidf = TfidfVectorizer(stop_words='english', max_features=1000)
    tfidf_matrix = tfidf.fit_transform(movies['content'])
    idx = movies[movies['title'].str.lower()==title.lower()].index
    if len(idx)==0:
        raise ValueError('Title not found')
    idx = idx[0]
    sims = cosine_similarity(tfidf_matrix[idx:idx+1], tfidf_matrix).flatten()
    top_idx = sims.argsort()[::-1][1:k+1]
    return movies.iloc[top_idx][['movieId','title']].assign(score=sims[top_idx])

def collaborative_recommender(ratings, movies, target_user, top_k_users=2, n_recs=5):
    user_item = ratings.pivot_table(index='userId', columns='movieId', values='rating')
    user_item_filled = user_item.fillna(0)
    user_sim = cosine_similarity(user_item_filled)
    user_sim_df = pd.DataFrame(user_sim, index=user_item.index, columns=user_item.index)
    if target_user not in user_sim_df.index:
        raise ValueError('User not found')
    sims = user_sim_df[target_user].sort_values(ascending=False)
    top_users = sims.drop(target_user).head(top_k_users).index
    target_rated = set(user_item.loc[target_user].dropna().index) if target_user in user_item.index else set()
    candidates = ratings[ratings['userId'].isin(top_users)]
    candidates = candidates[~candidates['movieId'].isin(target_rated)]
    if candidates.empty:
        return pd.DataFrame(columns=['movieId','score'])
    agg = candidates.groupby('movieId')['rating'].mean().sort_values(ascending=False)
    return movies.set_index('movieId').loc[agg.index][['title']].assign(score=agg.values).reset_index().head(n_recs)

def main():
    movies, ratings = create_sample_data()
    print('=== Content-based recommendations for Inception ===')
    print(content_recommender(movies, 'Inception (2010)', k=4))
    print('\n=== Collaborative recommendations for user 1 ===')
    print(collaborative_recommender(ratings, movies, target_user=1, top_k_users=2, n_recs=5))

if __name__ == '__main__':
    main()
