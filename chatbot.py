import re
import random
import json
import os
from typing import List, Tuple
from datetime import datetime

import nltk
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# ML model stuff
from joblib import load
import numpy as np

# NLTK downloads note (run once if needed)
# nltk.download('punkt')
# nltk.download('wordnet')
# nltk.download('omw-1.4')

lemmatizer = WordNetLemmatizer()

INTENTS_FILE = 'intents.json'
MODEL_FILE = 'model.joblib'
VEC_FILE = 'vectorizer.joblib'

# Load intents (for responses and fallback)
def load_intents(path=INTENTS_FILE):
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    intents = {it['tag']: it for it in data.get('intents', [])}
    return intents

INTENTS = load_intents()

# Try to load model + vectorizer (if available)
MODEL = None
VECT = None
if os.path.exists(MODEL_FILE) and os.path.exists(VEC_FILE):
    try:
        MODEL = load(MODEL_FILE)
        VECT = load(VEC_FILE)
        print("Loaded ML model and vectorizer.")
    except Exception as e:
        print("Failed to load model:", e)
        MODEL = None
        VECT = None
else:
    print("No trained model found — using rule-based fallback.")

def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def tokenize_and_lemmatize(text: str) -> List[str]:
    tokens = word_tokenize(text)
    lemmas = [lemmatizer.lemmatize(t) for t in tokens]
    return lemmas

def rule_based_intent(text: str, intents=INTENTS) -> Tuple[str, float]:
    cleaned = clean_text(text)
    words = tokenize_and_lemmatize(cleaned)
    best_intent = 'default'
    best_score = 0.0
    for tag, it in intents.items():
        for patt in it.get('patterns', []):
            patt_clean = clean_text(patt)
            patt_words = tokenize_and_lemmatize(patt_clean)
            if not patt_words: continue
            matches = sum(1 for w in patt_words if w in words)
            score = matches / len(patt_words)
            if score > best_score:
                best_score = score
                best_intent = tag
    return best_intent, best_score

def ml_intent(text: str):
    if MODEL is None or VECT is None:
        return None, 0.0
    cleaned = clean_text(text)
    X = VECT.transform([cleaned])
    probs = MODEL.predict_proba(X)[0]
    idx = np.argmax(probs)
    tag = MODEL.classes_[idx]
    score = float(probs[idx])
    return tag, score

def get_response(text: str, confidence_threshold=0.6) -> dict:
    """
    Returns dict: {'intent': tag, 'score': float, 'reply': str}
    Tries ML first (if available), else rule-based. Falls back to default.
    """
    # check ML
    tag_ml, score_ml = ml_intent(text)
    # check rule-based
    tag_rb, score_rb = rule_based_intent(text)

    # choose
    chosen_tag = 'default'
    chosen_score = 0.0
    method = 'rule'

    if tag_ml and score_ml >= confidence_threshold:
        chosen_tag = tag_ml
        chosen_score = score_ml
        method = 'ml'
    else:
        # if rule-based matched decent score (>0), pick it
        if score_rb > 0.0:
            chosen_tag = tag_rb
            chosen_score = score_rb
            method = 'rule'
        elif tag_ml:
            # use ml anyway (even if low confidence)
            chosen_tag = tag_ml
            chosen_score = score_ml
            method = 'ml'

    # form response
    intent_obj = INTENTS.get(chosen_tag, INTENTS.get('default'))
    responses = intent_obj.get('responses', INTENTS['default']['responses'])
    reply = random.choice(responses) if responses else INTENTS['default']['responses'][0]

    # post-process placeholders
    if "__TIME__" in reply:
        reply = reply.replace("__TIME__", datetime.now().strftime("%I:%M %p on %d %b %Y"))

    return {"intent": chosen_tag, "score": round(float(chosen_score), 3), "reply": reply, "method": method}
# -------------------------------
# ✅ ADD THIS AT THE BOTTOM
# -------------------------------

import os
from joblib import load

MODEL = None
VECT = None
MODEL_FILE = 'model.joblib'
VEC_FILE = 'vectorizer.joblib'

def load_model_if_exists():
    """Loads model + vectorizer from disk and returns True/False."""
    global MODEL, VECT

    if os.path.exists(MODEL_FILE) and os.path.exists(VEC_FILE):
        try:
            MODEL = load(MODEL_FILE)
            VECT = load(VEC_FILE)
            print("\n✅ Loaded ML model and vectorizer.\n")
            return True
        except Exception as e:
            print("\n❌ Could not load model:", e)
            MODEL = None
            VECT = None
            return False
    else:
        print("\n⚠️ No model found, please click Retrain.\n")
        return False

# load immediately when chatbot.py imports
load_model_if_exists()
