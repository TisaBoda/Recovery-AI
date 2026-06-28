"""
serve.py — Flask API serving all trained ML models
Endpoints:
  POST /predict/disease     — symptom text → top 3 diseases + treatments
  POST /predict/redflag     — symptom text → severity + flagged
  POST /predict/sentiment   — chat message → sentiment + distress score
  POST /predict/readmission — patient stats → readmission risk %
  GET  /health              — health check
"""

import os
import re
import pickle
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)
CORS(app)

MODELS_PATH = os.path.join(os.path.dirname(__file__), "models")

# ─────────────────────────────────────────
# Load all models at startup
# ─────────────────────────────────────────
def load(name):
    with open(os.path.join(MODELS_PATH, name), "rb") as f:
        return pickle.load(f)

print("Loading models...")
disease_matrix  = load("disease_matrix.pkl")
tfidf           = load("tfidf_vectorizer.pkl")
red_flag_model  = load("red_flag_model.pkl")
sent_clf        = load("sentiment_classifier.pkl")
sent_tfidf      = load("sentiment_tfidf.pkl")
sent_le         = load("sentiment_le.pkl")
risk_clf        = load("readmission_risk_model.pkl")
disease_lookup  = load("disease_lookup.pkl")
print("[OK] All models loaded")

# ─────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s,]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def detect_severity(symptom_text):
    text = symptom_text.lower()
    for kw in red_flag_model["red_flag_keywords"]:
        if kw in text:
            return "severe", True
    for kw in red_flag_model["moderate_keywords"]:
        if kw in text:
            return "moderate", False
    return "mild", False

# ─────────────────────────────────────────
# Routes
# ─────────────────────────────────────────

@app.route("/health")
def health():
    return jsonify({"status": "ok", "models": "loaded"})


@app.route("/predict/disease", methods=["POST"])
def predict_disease():
    """
    Input:  { "symptoms": "chest pain, fever, cough" }
    Output: { "predictions": [ { "disease", "confidence", "treatments", "contagious", "chronic" } ] }
    """
    data = request.get_json()
    symptoms = data.get("symptoms", "").strip()
    if not symptoms:
        return jsonify({"error": "symptoms required"}), 400

    cleaned = clean_text(symptoms)
    vec = tfidf.transform([cleaned])

    # Cosine similarity against all disease symptom vectors
    sims = cosine_similarity(vec, disease_matrix["tfidf_matrix"])[0]
    top_indices = np.argsort(sims)[::-1][:3]

    predictions = []
    for idx in top_indices:
        disease_name = disease_matrix["disease_names"][idx]
        confidence = round(float(sims[idx]) * 100, 1)
        info = disease_lookup.get(disease_name.lower(), {})
        predictions.append({
            "disease": disease_name,
            "confidence": confidence,
            "treatments": info.get("treatments", "Consult your doctor."),
            "contagious": info.get("contagious", False),
            "chronic": info.get("chronic", False),
        })

    return jsonify({"predictions": predictions, "input_symptoms": symptoms})


@app.route("/predict/redflag", methods=["POST"])
def predict_redflag():
    """
    Input:  { "symptoms": "I have chest pain and difficulty breathing" }
    Output: { "severity": "severe", "flagged": true, "matched_keywords": [...] }
    """
    data = request.get_json()
    symptoms = data.get("symptoms", "").strip()
    if not symptoms:
        return jsonify({"error": "symptoms required"}), 400

    text = symptoms.lower()
    severity, flagged = detect_severity(text)

    matched = [kw for kw in red_flag_model["red_flag_keywords"] if kw in text]

    return jsonify({
        "severity": severity,
        "flagged": flagged,
        "matched_keywords": matched,
        "input": symptoms,
    })


@app.route("/predict/sentiment", methods=["POST"])
def predict_sentiment():
    """
    Input:  { "message": "I feel terrible and very anxious" }
    Output: { "sentiment": "negative", "distress": true, "confidence": 87.3 }
    """
    data = request.get_json()
    message = data.get("message", "").strip()
    if not message:
        return jsonify({"error": "message required"}), 400

    vec = sent_tfidf.transform([message.lower()])
    proba = sent_clf.predict_proba(vec)[0]
    pred_idx = np.argmax(proba)
    sentiment = sent_le.inverse_transform([pred_idx])[0]
    confidence = round(float(proba[pred_idx]) * 100, 1)
    distress = sentiment == "negative" and confidence > 60

    return jsonify({
        "sentiment": sentiment,
        "distress": distress,
        "confidence": confidence,
        "message": message,
    })


@app.route("/predict/readmission", methods=["POST"])
def predict_readmission():
    """
    Input: {
      "num_severe_symptoms": 2,
      "num_moderate_symptoms": 3,
      "days_since_discharge": 5,
      "num_symptom_logs": 4,
      "has_chronic_condition": 1,
      "missed_medications": 1
    }
    Output: { "risk": "high", "risk_percent": 78, "recommendation": "..." }
    """
    data = request.get_json()
    try:
        features = np.array([[
            int(data.get("num_severe_symptoms", 0)),
            int(data.get("num_moderate_symptoms", 0)),
            int(data.get("days_since_discharge", 7)),
            int(data.get("num_symptom_logs", 1)),
            int(data.get("has_chronic_condition", 0)),
            int(data.get("missed_medications", 0)),
        ]])
    except (ValueError, TypeError):
        return jsonify({"error": "Invalid input values"}), 400

    proba = risk_clf.predict_proba(features)[0]
    risk_percent = round(float(proba[1]) * 100, 1)

    if risk_percent >= 70:
        risk_level = "high"
        recommendation = "Immediate follow-up required. Contact your healthcare provider today."
    elif risk_percent >= 40:
        risk_level = "medium"
        recommendation = "Monitor closely. Schedule a follow-up within 48 hours."
    else:
        risk_level = "low"
        recommendation = "Recovery is on track. Continue following your discharge plan."

    return jsonify({
        "risk": risk_level,
        "risk_percent": risk_percent,
        "recommendation": recommendation,
    })


if __name__ == "__main__":
    app.run(port=5000, debug=False)
