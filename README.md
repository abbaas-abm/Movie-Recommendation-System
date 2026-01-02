# Movie Recommendation System

## README.md

### Project Overview
This collaborative filtering-based recommendation system uses the Surprise library and SVD algorithm on the MovieLens 100k dataset. It predicts user ratings for unseen movies and suggests top recommendations. This project highlights recommendation systems, matrix factorization, and data handling with Pandas.

### Features
- Loads MovieLens data (ratings and movie titles).
- Trains SVD model and evaluates RMSE.
- Generates personalized recommendations for a user.
- Handles data splitting for training/testing.

### Requirements
- Python 3.6+
- Surprise (install via `pip install scikit-surprise`)
- Pandas (install via `pip install pandas`)

Download MovieLens 100k: Extract `u.data` and `u.item` into the project folder from [grouplens.org/datasets/movielens/100k/](https://grouplens.org/datasets/movielens/100k/).

### Installation
1. Clone the repository:
   ```
   git clone https://github.com/yourusername/movie-recommendation-system.git
   cd movie-recommendation-system
   ```
2. Download and place dataset files.
3. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
   (Create a `requirements.txt` with: `scikit-surprise` and `pandas`.)

### Usage
Run the main script:
```
python main.py
```
- Trains model, prints RMSE, and shows top 5 recommendations for user 196.

Customize user_id in the script for different users.

### How It Works
1. **Data Loading**: Reads ratings and movie titles with Pandas.
2. **Model Training**: Uses Surprise's SVD on 75% train split.
3. **Evaluation**: RMSE on test set.
4. **Recommendations**: Predicts ratings for unseen movies, sorts top 5.

### Example
Snippet for recommendations:

```python
preds = [algo.predict(user_id, item_id) for item_id in unseen_movies['item_id']]
top_preds = sorted(preds, key=lambda x: x.est, reverse=True)[:5]

print('Top 5 recommendations:')
for pred in top_preds:
    title = movies[movies['item_id'] == pred.iid]['title'].values[0]
    print(f'{title} (Predicted rating: {pred.est:.2f})')
```

**Sample Output**:
```
RMSE: 0.94
Top 5 recommendations:
Star Wars (1977) (Predicted rating: 4.58)
Schindler's List (1993) (Predicted rating: 4.47)
Casablanca (1942) (Predicted rating: 4.45)
The Shawshank Redemption (1994) (Predicted rating: 4.45)
Pulp Fiction (1994) (Predicted rating: 4.41)
```

### Performance Notes
- RMSE: ~0.90-0.95 (good for collaborative filtering).
- Training Time: Seconds on small dataset.
- Improvements: Use larger datasets, hybrid methods, or content-based filtering.

### License
MIT License.

---