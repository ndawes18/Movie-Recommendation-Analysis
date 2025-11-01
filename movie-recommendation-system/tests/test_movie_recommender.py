import pandas as pd
import pytest
from movie_recommender import create_sample_data, content_recommender, collaborative_recommender

def test_create_sample_data():
    movies, ratings = create_sample_data()
    assert isinstance(movies, pd.DataFrame)
    assert isinstance(ratings, pd.DataFrame)

def test_content_recommender():
    movies, _ = create_sample_data()
    recs = content_recommender(movies, 'Inception (2010)', k=3)
    assert 'movieId' in recs.columns and 'score' in recs.columns

def test_content_bad_title():
    movies, _ = create_sample_data()
    with pytest.raises(ValueError):
        content_recommender(movies, 'No Such Title', k=3)

def test_collaborative_recommender():
    movies, ratings = create_sample_data()
    recs = collaborative_recommender(ratings, movies, target_user=1)
    assert isinstance(recs, pd.DataFrame)
