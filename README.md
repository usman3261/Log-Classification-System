# Log-Classification-System
A full hybrid pipeline that goes from raw logs → structured dataset → embeddings → unsupervised grouping → rule-based weak labels → supervised classifier → final testing.
1. Data Creation & Preprocessing

Generated a synthetic log dataset (logclassification.csv) with realistic columns:
timestamp, source, log_message, target_label.

This gave you a foundation of structured, labeled log data for experimentation.

2. Semantic Representation

Used SentenceTransformer (all-MiniLM-L6-v2) to convert raw log messages into dense vector embeddings.

Captured the meaning of log messages beyond keywords, enabling similarity search and clustering.

3. Unsupervised Exploration

Applied DBSCAN clustering with cosine distance.

Automatically grouped logs into clusters of semantically similar messages.

Sorted clusters by size to identify dominant log types.

Outcome: discovered hidden structures in logs without needing labels.

4. Rule-Based Weak Labeling

Designed regex patterns to catch common structured log events.

Built classify_with_regex() function to assign human-readable categories (e.g., User Action, System Notification).

Added regex_label column to dataset → gave you initial labeled data automatically.

5. Supervised Classifier

Filtered logs with regex labels → created a training set.

Split into train/test sets with train_test_split.

Trained a Logistic Regression classifier on embeddings to predict regex categories.

Evaluated with classification_report → measured precision, recall, F1-score.

Result: a supervised model that can generalize beyond regex rules.

6. Final Testing

Created a test_samples list containing both regex-covered logs and unseen patterns (e.g., Payment declined, Database error).

Ran the trained classifier on these samples to see predicted categories.

Successfully demonstrated the model’s ability to handle new log messages.


# Classification Report

![alt text](image.png)

 ### Model Evaluation
On a custom test set of 11 log samples, the model correctly predicted **9 out of 11** cases (~82% accuracy).  

