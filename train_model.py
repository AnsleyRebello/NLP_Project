# train_model.py (training script with NLTK preprocessing)
import os
import joblib
import pandas as pd
import numpy as np
import re
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix

# NLP imports
import nltk
from nltk.tokenize import word_tokenize
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt", quiet=True)

# Parameters
DATA_FILE = "marathi_hate_template.csv"  # replace with your actual file
MODEL_FILE = "marathi_hate_model.joblib"

# Devanagari word regex & stopwords
DEVANAGARI_RE = re.compile(r'[\u0900-\u097F]+')
MARATHI_STOPWORDS = set([
    "आहे", "होते", "नाही", "काय", "आणि", "पण", "तो", "ती", "हे", "मी",
    "तू", "आपण", "आपल्या", "आम्ही", "त्याने", "त्याची", "त्यांना", "कसे",
    "कोण", "जसे", "असे", "माझं", "तिचं", "त्याचं", "ते", "सर्व", "ही", "हा"
])

def load_data(path):
    if path.lower().endswith(('.xls','.xlsx')):
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path, encoding='utf-8')
    # expect columns: 'text' and 'label' or try to detect
    if 'text' not in df.columns:
        text_cols = [c for c in df.columns if any(k in c.lower() for k in ('text','sentence','comment','message'))]
        if text_cols:
            df.rename(columns={text_cols[0]: 'text'}, inplace=True)
        else:
            raise ValueError("No text column found")
    if 'label' not in df.columns:
        label_cols = [c for c in df.columns if any(k in c.lower() for k in ('label','class','category'))]
        if label_cols:
            df.rename(columns={label_cols[0]: 'label'}, inplace=True)
        else:
            raise ValueError("No label column found")
    df = df[['text','label']].dropna().astype(str)
    return df

def clean_and_tokenize_marathi(text):
    text = str(text).strip()
    text = " ".join(DEVANAGARI_RE.findall(text))
    if not text:
        return ""
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t not in MARATHI_STOPWORDS and len(t) > 1]
    return " ".join(tokens)

def build_and_train(df):
    # Preprocess: keep Devanagari tokens using NLTK pipeline
    df['text_proc'] = df['text'].apply(clean_and_tokenize_marathi)
    X = df['text_proc'].values
    y = df['label'].values

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)

    # Use TF-IDF on character n-grams (helps for morphology) + logistic regression
    vect = TfidfVectorizer(analyzer='char_wb', ngram_range=(3,5), max_features=20000)
    clf = LogisticRegression(max_iter=1000, class_weight='balanced', solver='liblinear')

    pipe = Pipeline([('tfidf', vect), ('clf', clf)])
    pipe.fit(X_train, y_train)

    # Save model
    joblib.dump(pipe, MODEL_FILE)

    # Evaluate
    y_pred = pipe.predict(X_test)
    print("Classification report:\n", classification_report(y_test, y_pred, zero_division=0))
    print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))

    return pipe

if __name__ == "__main__":
    df = load_data(DATA_FILE)
    print("Loaded", len(df), "rows")
    model = build_and_train(df)
    print("Model saved to", MODEL_FILE)
