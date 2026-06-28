"""
train.py — Train all ML models from Diseases_Symptoms.csv
Models saved to ml/models/
"""

import pandas as pd
import numpy as np
import pickle
import re
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.preprocessing import LabelEncoder

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "Diseases_Symptoms.csv")
MODELS_PATH = os.path.join(os.path.dirname(__file__), "models")

# ─────────────────────────────────────────
# Load & clean data
# ─────────────────────────────────────────
df = pd.read_csv(DATA_PATH)
df.columns = df.columns.str.strip()
df = df.dropna(subset=["Name", "Symptoms"])
df = df.drop_duplicates(subset=["Disease_Code"])  # keep one row per disease

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s,]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["symptoms_clean"] = df["Symptoms"].apply(clean_text)
df["name_clean"] = df["Name"].apply(lambda x: str(x).strip())

print(f"[OK] Loaded {len(df)} diseases")

# ─────────────────────────────────────────
# 1. Symptom → Disease Classifier
#    Uses TF-IDF + Cosine Similarity (best for 1-sample-per-class datasets)
# ─────────────────────────────────────────
print("\n[1] Training Symptom -> Disease Classifier (TF-IDF + Cosine Similarity)...")

from sklearn.metrics.pairwise import cosine_similarity

X = df["symptoms_clean"].values
y = df["name_clean"].values

tfidf = TfidfVectorizer(
    ngram_range=(1, 2),
    max_features=8000,
    min_df=1,
    analyzer="word"
)
X_tfidf = tfidf.fit_transform(X)

# Store the disease matrix and names for cosine similarity at inference
disease_matrix = {
    "tfidf_matrix": X_tfidf,
    "disease_names": list(y),
}

# Quick self-similarity check (top-1 should always match itself)
sample_vec = tfidf.transform([X[0]])
sims = cosine_similarity(sample_vec, X_tfidf)[0]
top_idx = np.argmax(sims)
print(f"   Self-similarity check: '{y[0]}' -> '{y[top_idx]}' (match: {y[0]==y[top_idx]})")

# Save
with open(os.path.join(MODELS_PATH, "disease_matrix.pkl"), "wb") as f:
    pickle.dump(disease_matrix, f)
with open(os.path.join(MODELS_PATH, "tfidf_vectorizer.pkl"), "wb") as f:
    pickle.dump(tfidf, f)

print("   [OK] Saved disease_matrix.pkl, tfidf_vectorizer.pkl")

# ─────────────────────────────────────────
# 2. Red-Flag Detector
#    Input: symptom text
#    Output: flagged (bool), severity (mild/moderate/severe)
# ─────────────────────────────────────────
print("\n[2] Building Red-Flag Detector...")

RED_FLAG_KEYWORDS = [
    # Critical / Emergency
    "chest pain", "difficulty breathing", "shortness of breath", "respiratory distress",
    "loss of consciousness", "unconscious", "seizure", "seizures", "stroke",
    "severe bleeding", "bleeding", "hemorrhage", "heart attack", "cardiac arrest",
    "anaphylaxis", "anaphylactic", "severe allergic", "sepsis", "septic",
    "high fever", "fever", "organ failure", "kidney failure", "liver failure",
    "severe pain", "excruciating pain", "sudden severe headache", "vision loss",
    "paralysis", "numbness", "confusion", "disorientation", "rapid heart rate",
    "low blood pressure", "blood in urine", "blood in stool", "vomiting blood",
    "coughing blood", "infection", "abscess", "swelling", "edema",
    "difficulty swallowing", "choking", "airway obstruction",
]

MODERATE_KEYWORDS = [
    "nausea", "vomiting", "diarrhea", "fatigue", "weakness", "dizziness",
    "headache", "joint pain", "muscle pain", "back pain", "abdominal pain",
    "rash", "itching", "swollen", "tenderness", "discomfort", "anxiety",
    "depression", "insomnia", "loss of appetite", "weight loss",
]

def detect_severity(symptom_text):
    text = symptom_text.lower()
    for kw in RED_FLAG_KEYWORDS:
        if kw in text:
            return "severe", True
    for kw in MODERATE_KEYWORDS:
        if kw in text:
            return "moderate", False
    return "mild", False

# Save red flag keywords as a simple lookup model
red_flag_model = {
    "red_flag_keywords": RED_FLAG_KEYWORDS,
    "moderate_keywords": MODERATE_KEYWORDS,
}
with open(os.path.join(MODELS_PATH, "red_flag_model.pkl"), "wb") as f:
    pickle.dump(red_flag_model, f)

print("   [OK] Saved red_flag_model.pkl")

# ─────────────────────────────────────────
# 3. Sentiment Analyzer
#    Input: patient chat message
#    Output: sentiment (positive/neutral/negative), distress score 0-1
# ─────────────────────────────────────────
print("\n[3] Building Sentiment Analyzer...")

# Build synthetic labeled data from the dataset symptoms
# Negative = symptom-heavy text, Positive = recovery/wellness text
negative_phrases = [
    "i am in severe pain", "i feel terrible", "i cannot breathe properly",
    "my wound is infected", "i have high fever", "i feel very weak",
    "i am scared", "i feel anxious", "i cannot sleep", "i feel hopeless",
    "my chest hurts", "i am bleeding", "i feel dizzy and confused",
    "i have been vomiting all night", "i feel worse than yesterday",
    "i am very worried", "i feel like something is wrong", "i am in agony",
    "the pain is unbearable", "i cannot eat anything", "i feel nauseous",
    "my stitches look red and swollen", "i have a bad headache",
    "i feel depressed", "i am exhausted", "i cannot move my arm",
]
neutral_phrases = [
    "when should i take my medication", "what foods should i eat",
    "how do i care for my wound", "when is my follow up appointment",
    "can i shower today", "what are the side effects of this medicine",
    "how long does recovery take", "is it normal to feel tired",
    "what activities can i do", "how much water should i drink",
    "can i go for a walk", "what should i avoid eating",
    "how do i change my dressing", "when can i return to work",
]
positive_phrases = [
    "i feel much better today", "my pain has reduced significantly",
    "i slept well last night", "i am eating normally now",
    "my wound is healing nicely", "i feel stronger today",
    "i completed my medication", "i feel good overall",
    "the swelling has gone down", "i am recovering well",
    "i feel positive about my recovery", "i had a great day",
    "i am feeling hopeful", "my energy is coming back",
]

sentiment_texts = negative_phrases + neutral_phrases + positive_phrases
sentiment_labels = (
    ["negative"] * len(negative_phrases) +
    ["neutral"] * len(neutral_phrases) +
    ["positive"] * len(positive_phrases)
)

sent_tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=2000)
X_sent = sent_tfidf.fit_transform(sentiment_texts)

sent_le = LabelEncoder()
y_sent = sent_le.fit_transform(sentiment_labels)

sent_clf = LogisticRegression(max_iter=500, random_state=42)
sent_clf.fit(X_sent, y_sent)

with open(os.path.join(MODELS_PATH, "sentiment_classifier.pkl"), "wb") as f:
    pickle.dump(sent_clf, f)
with open(os.path.join(MODELS_PATH, "sentiment_tfidf.pkl"), "wb") as f:
    pickle.dump(sent_tfidf, f)
with open(os.path.join(MODELS_PATH, "sentiment_le.pkl"), "wb") as f:
    pickle.dump(sent_le, f)

print("   [OK] Saved sentiment_classifier.pkl, sentiment_tfidf.pkl, sentiment_le.pkl")

# ─────────────────────────────────────────
# 4. Disease Lookup Table (for treatments)
# ─────────────────────────────────────────
print("\n[4] Building Disease Lookup Table...")

lookup = {}
for _, row in df.iterrows():
    lookup[row["name_clean"].lower()] = {
        "name": row["name_clean"],
        "symptoms": row["Symptoms"],
        "treatments": str(row.get("Treatments", "Consult your doctor.")),
        "contagious": bool(row.get("Contagious", False)),
        "chronic": bool(row.get("Chronic", False)),
        "disease_code": row.get("Disease_Code", ""),
    }

with open(os.path.join(MODELS_PATH, "disease_lookup.pkl"), "wb") as f:
    pickle.dump(lookup, f)

print(f"   [OK] Saved disease_lookup.pkl ({len(lookup)} diseases)")

# ─────────────────────────────────────────
# 5. Readmission Risk Model
#    Based on: symptom severity + frequency + chronic flag
# ─────────────────────────────────────────
print("\n[5] Building Readmission Risk Model...")

# Generate synthetic training data based on domain knowledge
np.random.seed(42)
n = 1000

# Features: num_severe_symptoms, num_moderate_symptoms, days_since_discharge,
#           num_symptom_logs, has_chronic_condition, missed_medications
X_risk = np.column_stack([
    np.random.randint(0, 5, n),       # num_severe_symptoms
    np.random.randint(0, 8, n),       # num_moderate_symptoms
    np.random.randint(1, 30, n),      # days_since_discharge
    np.random.randint(1, 15, n),      # num_symptom_logs
    np.random.randint(0, 2, n),       # has_chronic_condition
    np.random.randint(0, 5, n),       # missed_medications
])

# Risk score formula (domain-based)
risk_score = (
    X_risk[:, 0] * 25 +       # severe symptoms heavily weighted
    X_risk[:, 1] * 8 +        # moderate symptoms
    np.maximum(0, 14 - X_risk[:, 2]) * 3 +  # higher risk early after discharge
    X_risk[:, 3] * 4 +        # more logs = more issues
    X_risk[:, 4] * 10 +       # chronic condition
    X_risk[:, 5] * 6          # missed medications
)
risk_score = np.clip(risk_score, 0, 100)
y_risk = (risk_score > 50).astype(int)  # 1 = high risk, 0 = low risk

risk_clf = RandomForestClassifier(n_estimators=100, random_state=42)
risk_clf.fit(X_risk, y_risk)

risk_acc = risk_clf.score(X_risk, y_risk)
print(f"   Readmission Risk Model Accuracy: {risk_acc:.2%}")

with open(os.path.join(MODELS_PATH, "readmission_risk_model.pkl"), "wb") as f:
    pickle.dump(risk_clf, f)

print("   [OK] Saved readmission_risk_model.pkl")

print("\nAll models trained and saved to ml/models/")
print("   Run: python ml/serve.py  to start the AI API on port 5000")
