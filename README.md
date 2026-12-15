# Hybrid movie recommender

A recommender-system assignment for COP 6819 (Advanced Internet Systems) at Florida Atlantic University, fall 2024. This was graduate coursework at FAU; I took the course after the MS in Artificial Intelligence, during the PhD in Data Science and Analytics.

## Problem

Recommend movies to a user from the MovieLens `ml-latest-small` data (ratings, movie genres and user tags), and compare several recommendation approaches against a combination of them.

## Method

The notebook builds four scorers and a hybrid:

- **Collaborative filtering:** SVD from `scikit-surprise`, trained on an 80/20 split of ratings scaled to 0–1.
- **Content-based:** TF-IDF over each movie's genres and tags, with cosine similarity between movies.
- **Neural:** a Keras dot-product embedding model (50-dimensional user and movie embeddings, L2 regularisation, dropout).
- **Clustering:** K-means with 5 clusters over each user's mean rating per genre; a user is recommended what their cluster rates highly.
- **Hybrid:** a weighted sum of the scores above.

It then scores ten randomly chosen users, prints each model's top recommendations, and draws comparison plots (rating distribution, per-model top 10, precision and recall at K, cluster heatmap, NDCG/diversity/coverage, and overlap between models).

## Results

The submitted notebook was saved without outputs, so this repository does not report metric values. Two figures from the final run are in `figures/`:

- `user_preferences_by_cluster.png`: mean rating per genre combination for each of the 5 user clusters.
- `hybrid_top10_user_431.png`: the hybrid model's top 10 for one user.

## How to run

```
pip install -r requirements.txt
jupyter notebook notebooks/hybrid_movie_recommender.ipynb
```

Download `ml-latest-small` from GroupLens and point `base_path` in `load_data()` at it. The notebook was written for Colab and mounts Google Drive in its second cell; remove that cell when running locally.

## Provenance and known issues

- The notebook was rebuilt from the PDF export of the notebook that was submitted, because the original `.ipynb` was not available. Code text and indentation were recovered from the PDF and every cell was checked to compile.
- Two lines were damaged in the PDF and repaired: a `compute_ndcg` line that was cut off at the page edge, and one `plt.show()` whose period was lost.
- One cell was added after submission, under the heading "Post-submission fix", just before the final `run_visualizations` call. The submitted notebook called `recall_at_k` without defining it, and passed whole score dictionaries to `precision_at_k` and `evaluate_all`, which expect one user's ranked list. The added cell defines `recall_at_k` (taken from a later revision of the notebook) and makes the three functions average over users. All other cells are as submitted.
- Precision, recall and NDCG count a recommendation as a hit when the user has rated that movie, as the notebook's own evaluation does. They measure agreement with past ratings, not held-out accuracy.
- The added cell was tested on small synthetic data against the submitted evaluation functions.
- The full notebook has not been re-run for this repository.

## Licence

MIT, see `LICENSE`. The MovieLens data is not included and has its own terms.
