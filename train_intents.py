import json
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from joblib import dump
from sklearn.pipeline import make_pipeline
import nltk
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Ensure NLTK resources are available
# Run once if not downloaded:
# import nltk; nltk.download('punkt'); nltk.download('wordnet'); nltk.download('omw-1.4')

LEM = WordNetLemmatizer()

def preprocess_text(s):
    # basic cleaning + tokenization + lemmatization -> join back for sklearn
    s = s.lower()
    tokens = word_tokenize(s)
    lem = [LEM.lemmatize(t) for t in tokens if t.isalnum()]
    return " ".join(lem)

def load_intents(path='intents.json'):
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    texts = []
    labels = []
    for it in data.get('intents', []):
        tag = it['tag']
        for patt in it.get('patterns', []):
            texts.append(preprocess_text(patt))
            labels.append(tag)
    return texts, labels

def train_and_save(model_path='model.joblib', vec_path='vectorizer.joblib'):
    texts, labels = load_intents()
    if not texts:
        print("No training data found in intents.json")
        return
    # Use TF-IDF vectorizer + Logistic Regression
    vectorizer = TfidfVectorizer(ngram_range=(1,2))
    clf = LogisticRegression(max_iter=200)
    X = vectorizer.fit_transform(texts)
    clf.fit(X, labels)
    # Save both
    dump(clf, model_path)
    dump(vectorizer, vec_path)
    print("Trained and saved model ->", model_path, "and vectorizer ->", vec_path)

if __name__ == '__main__':
    train_and_save()
