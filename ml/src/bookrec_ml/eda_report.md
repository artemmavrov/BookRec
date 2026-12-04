# EDA: goodbooks-10k

## Data
- {n_ratings_raw:,.0f} raw ratings from {n_users:,.0f} users on {n_books:,.0f} books, density {density:.3%}.
- `ratings.book_id` refers to `books.id` (1..10000), not to `books.book_id` (Goodreads id).
- {to_read_rows:,.0f} to-read marks from {to_read_users:,.0f} users, {to_read_users_without_ratings:,.0f} of them have no ratings at all.

## Findings
1. Quality: {duplicate_pairs:,.0f} duplicated (user, book) pairs, {conflicting_pairs:,.0f} of them with different ratings.
2. Ratings are skewed: mean {mean_rating:.2f}, {positive_share:.0%} of ratings are >= {positive_threshold}. A 3 is closer to "meh" than to "liked".
3. Users have a long tail: median {median_ratings_per_user:.0f} ratings per user, {share_users_below_5:.0%} of users have fewer than 5.
4. Books are capped: median {median_ratings_per_book:.0f}, max {max_ratings_per_book:.0f} ratings per book, {share_books_at_cap:.0%} of books are at the cap. Gini of popularity is {gini_sample_popularity:.2f} in the sample vs {gini_global_popularity:.2f} on Goodreads.
5. Users differ in generosity: std of the per-user mean rating is {user_mean_rating_std:.2f}.
6. The sample is representative in ratings: correlation of per-book mean rating with Goodreads average is {sample_global_rating_corr:.2f}.
7. {to_read_rated_overlap:,.0f} to-read marks point to books the user has already rated.

## Decisions for modelling
- Task: top-N recommendation from implicit feedback; the primary metric is NDCG@10.
- Duplicates are merged into one rating, the mean rounded half up.
- A rating >= {positive_threshold} is a positive interaction; only positives are relevant in the test set.
- Users with fewer than {min_user_ratings} ratings stay in train only and are not evaluated; metrics are also reported per user activity bucket.
- In-sample popularity is nearly flat because of the cap, so a popularity baseline is expected to be weak.
- Negative ratings (1-3) are a preprocessing variant: dropped by default, used as interactions in one run.
- To-read shelves are a preprocessing variant with a lower weight; marks on already rated books are dropped to avoid test leakage.
