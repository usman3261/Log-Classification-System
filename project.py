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
    (re.compile(r"Account with ID .+ created by .+"), "User Action"),
    (re.compile(r"Backup (started|ended) at .+"), "System Notification"),
    (re.compile(r"Backup completed successfully\."), "System Notification"),
    (re.compile(r"System updated to version .+"), "System Notification"),
    (re.compile(r"System reboot initiated by user .+"), "System Notification"),
    (re.compile(r"File .+ uploaded successfully by user .+"), "File/Storage Success"),
    (re.compile(r"Disk cleanup completed successfully\."), "File/Storage Success"),
    (re.compile(r"(disk|filesystem) (full|error|io error)", re.IGNORECASE), "File/Storage Error"),
    (re.compile(r"Payment (declined|failed|error)", re.IGNORECASE), "Transaction Error"),
    (re.compile(r"Payment (processed|successful|completed)", re.IGNORECASE), "Transaction Success"),
    (re.compile(r"Order (failed|error)", re.IGNORECASE), "Transaction Error"),
    (re.compile(r"Order (placed|completed) successfully", re.IGNORECASE), "Transaction Success"),
    (re.compile(r"Database connection error", re.IGNORECASE), "Database Error"),
    (re.compile(r"(DB|Database) (locked|timeout|deadlock)", re.IGNORECASE), "Database Error"),
    (re.compile(r"Timeout while calling external API", re.IGNORECASE), "API Error"),
    (re.compile(r"API request rate limit exceeded", re.IGNORECASE), "API Warning"),
    (re.compile(r"(Network|Connection) (error|unreachable|timeout)", re.IGNORECASE), "Network Error"),
    (re.compile(r"Cache miss", re.IGNORECASE), "Cache Info"),
    (re.compile(r"Cache hit", re.IGNORECASE), "Cache Info"),
    (re.compile(r"Unauthorized access attempt", re.IGNORECASE), "Security Alert"),
    (re.compile(r"Login failed", re.IGNORECASE), "Auth Error"),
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
clf = LogisticRegression(max_iter=4000, class_weight="balanced")
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)


def classify_with_bert(log_message, threshold=0.5):
    emb = model.encode([log_message], normalize_embeddings=True)  
    proba = clf.predict_proba(emb)[0] 
    if max(proba) < threshold:
        return "Unclassified"
    return clf.predict(emb)[0]


test_samples = [
    "User User12 logged in.",
    "User User77 logged out.",
    "Backup started at 03:00 UTC",
    "Backup completed successfully.",
    "System updated to version 2.3.1",
    "File report.pdf uploaded successfully by user alice",
    "Disk cleanup completed successfully.",
    "System reboot initiated by user root",
    "Account with ID 9982 created by admin",
    "Payment declined due to invalid card",
    "Database connection error on primary node",

] 

print("Test Samples Predictions with Thresholding:")
for sample in test_samples:
    prediction = classify_with_bert(sample, threshold=0.5)
    print(f"\nLog: {sample} => Predicted Label: {prediction}")


