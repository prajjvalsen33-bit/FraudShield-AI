import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression  
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Dataset ka path
data_path = "ml/data/SMSSpamCollection"

# Dataset load karna
df = pd.read_csv(
    data_path,
    sep="\t",
    header=None,
    names=["label", "message"]
)

# Pehli 10 rows
print("First 10 rows:")
print(df.head(10))

# Dataset ka size
print("\nDataset shape:")
print(df.shape)

# Ham aur spam ki counting
print("\nLabel distribution:")
print(df["label"].value_counts())
# -----------------------------
# DATA QUALITY CHECK
# -----------------------------

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate messages:")
print(df["message"].duplicated().sum())

print("\nUnique labels:")
print(df["label"].unique())

print("\nUnique messages:")
print(df["message"].nunique())
print("\nTotal rows:")
print(len(df))

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate messages:")
print(df["message"].duplicated().sum())
# -----------------------------
# REMOVE DUPLICATE MESSAGES
# -----------------------------

df = df.drop_duplicates(subset=["message"])

print("\nDataset after removing duplicates:")
print(df.shape)

print("\nLabels after removing duplicates:")
print(df["label"].value_counts())

# -----------------------------
# TRAIN / TEST SPLIT
# -----------------------------

X = df["message"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples:")
print(len(X_train))

print("\nTesting samples:")
print(len(X_test))
# -----------------------------
# TF-IDF VECTORIZATION
# -----------------------------

vectorizer = TfidfVectorizer(
    lowercase=True,
    ngram_range=(1, 2),
    min_df=2
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print("\nTF-IDF training shape:")
print(X_train_tfidf.shape)

print("\nTF-IDF testing shape:")
print(X_test_tfidf.shape)
# -----------------------------
# TRAIN MACHINE LEARNING MODEL
# -----------------------------

model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42
)

model.fit(X_train_tfidf, y_train)

print("\nModel training completed successfully!")
# -----------------------------
# MODEL EVALUATION
# -----------------------------

# Testing messages ki predictions
y_pred = model.predict(X_test_tfidf)

# Accuracy calculate karna
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:")
print(f"{accuracy * 100:.2f}%")

# Precision, Recall aur F1-score
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion Matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
# -----------------------------
# SAVE TRAINED MODEL
# -----------------------------

# Create models directory if it doesn't exist
os.makedirs("ml/models", exist_ok=True)

# Save trained ML model
joblib.dump(model, "ml/models/fraud_model.pkl")

# Save TF-IDF vectorizer
joblib.dump(vectorizer, "ml/models/tfidf_vectorizer.pkl")

print("\nModel and vectorizer saved successfully!")