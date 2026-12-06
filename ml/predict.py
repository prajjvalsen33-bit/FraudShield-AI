import os
import joblib

# Get the project root directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Model file paths
MODEL_PATH = os.path.join(BASE_DIR, "ml", "models", "fraud_model.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "ml", "models", "tfidf_vectorizer.pkl")

# Load trained model and vectorizer
model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)


def predict_message(message):

    if not message or not message.strip():
        return {
            "prediction": "Invalid",
            "risk_level": "Unknown",
            "risk_score": 0,
            "message": "Please enter a message."
        }

    # Convert message into TF-IDF features
    message_tfidf = vectorizer.transform([message])

    # Predict message category
    prediction = model.predict(message_tfidf)[0]

    # Calculate spam probability
    probabilities = model.predict_proba(message_tfidf)[0]
    spam_index = list(model.classes_).index("spam")
    spam_probability = probabilities[spam_index]

    risk_score = round(float(spam_probability) * 100)

    # Determine risk level
    if risk_score >= 80:
        risk_level = "High"
    elif risk_score >= 50:
        risk_level = "Medium"
    else:
        risk_level = "Low"

    return {
        "prediction": prediction,
        "risk_level": risk_level,
        "risk_score": risk_score
    }