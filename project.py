import pandas as pd
import re
from sklearn.cluster import DBSCAN
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
df=pd.read_csv('./logclassification.csv')

model = SentenceTransformer('all-MiniLM-L6-v2')
embeddings = model.encode(
    df['log_message'].tolist(),
    normalize_embeddings=True,
    show_progress_bar=True
)

clustering = DBSCAN(eps=0.2, min_samples=1, metric='cosine').fit_predict(embeddings)
df['cluster'] = clustering

clusters = df.groupby('cluster')['log_message'].apply(list)
sorted_clusters = clusters.sort_values(key=lambda s: s.map(len), ascending=False)

REGEX_PATTERNS = [
    (re.compile(r"User User\d+ logged (in|out)\."), "User Action"),
    (re.compile(r"Backup (started|ended) at .+"), "System Notification"),
    (re.compile(r"Backup completed successfully\."), "System Notification"),
    (re.compile(r"System updated to version .+"), "System Notification"),
    (re.compile(r"File .+ uploaded successfully by user .+"), "System Notification"),
    (re.compile(r"Disk cleanup completed successfully\."), "System Notification"),
    (re.compile(r"System reboot initiated by user .+"), "System Notification"),
    (re.compile(r"Account with ID .+ created by .+"), "User Action"),
]

def classify_with_regex(log_message: str):
    for pattern, label in REGEX_PATTERNS:
        if pattern.search(log_message):
            return label
    return None

df["regex_label"] = df["log_message"].astype(str).apply(classify_with_regex)
matched = df[df["regex_label"].notnull()]

df_labeled = df[df['regex_label'].notnull()]
X = model.encode(df_labeled['log_message'].tolist(), normalize_embeddings=True)
y = df_labeled['regex_label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
clf = LogisticRegression(max_iter=2000).fit(X_train, y_train)
y_pred = clf.predict(X_test)
print(classification_report(y_test, y_pred))


