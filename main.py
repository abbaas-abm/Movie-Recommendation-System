import pandas as pd
from surprise import Dataset, Reader, SVD
from surprise.model_selection import train_test_split
from surprise import accuracy

# Load MovieLens dataset (small version)
# Download 'ml-100k.zip' from grouplens.org and extract u.data and u.item
ratings = pd.read_csv('ml-100k/u.data', sep='\t', names=['user_id', 'item_id', 'rating', 'timestamp'])
movies = pd.read_csv('ml-100k/u.item', sep='|', encoding='latin-1', names=['item_id', 'title'], usecols=[0, 1])

reader = Reader(rating_scale=(1, 5))
data = Dataset.load_from_df(ratings[['user_id', 'item_id', 'rating']], reader)

# Split data
trainset, testset = train_test_split(data, test_size=0.25)

# Train SVD model
algo = SVD()
algo.fit(trainset)

# Test accuracy
predictions = algo.test(testset)
print(f'RMSE: {accuracy.rmse(predictions):.2f}')

# Get recommendations for a user
user_id = 196  # Example user
user_ratings = ratings[ratings['user_id'] == user_id]
unseen_movies = movies[~movies['item_id'].isin(user_ratings['item_id'])]

preds = [algo.predict(user_id, item_id) for item_id in unseen_movies['item_id']]
top_preds = sorted(preds, key=lambda x: x.est, reverse=True)[:5]

print('Top 5 recommendations:')
for pred in top_preds:
    title = movies[movies['item_id'] == pred.iid]['title'].values[0]
    print(f'{title} (Predicted rating: {pred.est:.2f})')