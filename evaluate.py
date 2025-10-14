# evaluate.py (evaluation script with NLTK preprocessing)
import joblib
import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

# NLP imports
import nltk
from nltk.tokenize import word_tokenize
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt", quiet=True)

MODEL_FILE = "marathi_hate_model.joblib"
DATA_FILE = "marathi_hate_template.csv"  # or your real labelled CSV

DEVANAGARI_RE = re.compile(r'[\u0900-\u097F]+')
MARATHI_STOPWORDS = set([
    "आहे", "होते", "नाही", "काय", "आणि", "पण", "तो", "ती", "हे", "मी",
    "तू", "आपण", "आपल्या", "आम्ही", "त्याने", "त्याची", "त्यांना", "कसे",
    "कोण", "जसे", "असे", "माझं", "तिचं", "त्याचं", "ते", "सर्व", "ही", "हा"
])

def clean_and_tokenize_marathi(text):
    text = str(text).strip()
    text = " ".join(DEVANAGARI_RE.findall(text))
    if not text:
        return ""
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t not in MARATHI_STOPWORDS and len(t) > 1]
    return " ".join(tokens)

def load_model(path=MODEL_FILE):
    return joblib.load(path)

def load_data(path=DATA_FILE):
    if path.lower().endswith(('.xls','.xlsx')):
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path, encoding='utf-8')
    if 'text' not in df.columns:
        text_cols = [c for c in df.columns if any(k in c.lower() for k in ('text','sentence','comment','message'))]
        if text_cols:
            df.rename(columns={text_cols[0]: 'text'}, inplace=True)
    if 'label' not in df.columns:
        label_cols = [c for c in df.columns if any(k in c.lower() for k in ('label','class','category'))]
        if label_cols:
            df.rename(columns={label_cols[0]: 'label'}, inplace=True)
    df = df[['text','label']].dropna().astype(str)
    df['text_proc'] = df['text'].apply(clean_and_tokenize_marathi)
    return df

if __name__ == "__main__":
    model = load_model()
    df = load_data()
    X = df['text_proc'].values
    y = df['label'].values
    y_pred = model.predict(X)
    print(classification_report(y, y_pred, zero_division=0))
    cm = confusion_matrix(y, y_pred)
    print("Confusion matrix:\n", cm)
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.xlabel("Predicted"); plt.ylabel("Actual")
    plt.show()
