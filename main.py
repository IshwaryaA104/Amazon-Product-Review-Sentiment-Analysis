"""
Amazon Product Review Sentiment Analysis
A beginner-friendly text classification project using TF-IDF and Logistic Regression.
"""

from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
import joblib

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "amazon_reviews_sample.csv"
OUTPUT_DIR = BASE_DIR / "outputs"


def load_and_clean_data(path):
    """Load reviews, clean text, and remove incomplete or invalid rows."""
    data = pd.read_csv(path)
    required = {"review", "sentiment"}
    if not required.issubset(data.columns):
        raise ValueError("Dataset must contain 'review' and 'sentiment' columns.")

    data = data.dropna(subset=["review", "sentiment"]).copy()
    data["review"] = data["review"].astype(str).str.strip()
    data["sentiment"] = data["sentiment"].astype(str).str.strip().str.lower()
    data = data[data["review"] != ""]
    data = data[data["sentiment"].isin(["positive", "negative"])]
    return data


def train_and_evaluate(data):
    """Split data, transform text to TF-IDF features, train and evaluate model."""
    X_train, X_test, y_train, y_test = train_test_split(
        data["review"],
        data["sentiment"],
        test_size=0.20,
        random_state=42,
        stratify=data["sentiment"],
    )

    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        max_features=3000,
    )
    X_train_features = vectorizer.fit_transform(X_train)
    X_test_features = vectorizer.transform(X_test)

    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train_features, y_train)

    predictions = model.predict(X_test_features)
    accuracy = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions, pos_label="positive", zero_division=0)

    print("\n========== MODEL EVALUATION ==========")
    print(f"Training reviews : {len(X_train)}")
    print(f"Testing reviews  : {len(X_test)}")
    print(f"Accuracy         : {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"F1-score         : {f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, predictions, zero_division=0))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions, labels=["negative", "positive"]))
    print("======================================\n")

    OUTPUT_DIR.mkdir(exist_ok=True)
    joblib.dump(model, OUTPUT_DIR / "sentiment_model.joblib")
    joblib.dump(vectorizer, OUTPUT_DIR / "tfidf_vectorizer.joblib")

    return model, vectorizer, accuracy, f1


def predict_new_reviews(model, vectorizer):
    """Predict sentiment for user-entered review text."""
    print("Try the model with your own product review.")
    print("Type 'exit' to finish.\n")
    while True:
        review = input("Enter a product review: ").strip()
        if review.lower() == "exit":
            print("Prediction session ended.")
            break
        if not review:
            print("Please enter a review.")
            continue

        features = vectorizer.transform([review])
        prediction = model.predict(features)[0]
        probability = model.predict_proba(features).max()
        print(f"Predicted sentiment: {prediction.upper()}")
        print(f"Model confidence: {probability:.2%}\n")


def main():
    print("AMAZON PRODUCT REVIEW SENTIMENT ANALYSIS")
    data = load_and_clean_data(DATA_PATH)
    print(f"Valid reviews loaded: {len(data)}")
    print("\nSentiment distribution:")
    print(data["sentiment"].value_counts().to_string())

    model, vectorizer, accuracy, f1 = train_and_evaluate(data)
    print("Model files saved in the outputs folder.")
    predict_new_reviews(model, vectorizer)


if __name__ == "__main__":
    main()
