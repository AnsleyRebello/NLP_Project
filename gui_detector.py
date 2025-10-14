# gui_detector.py  (improved, robust, with NLTK preprocessing)
import os
import joblib
import re
import tkinter as tk
from tkinter import scrolledtext, filedialog, messagebox
import pandas as pd

# NLP imports
import nltk
from nltk.tokenize import word_tokenize

# Try to ensure necessary NLTK data is present (will download if missing)
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt", quiet=True)

# Config
MODEL_FILE_DEFAULT = "marathi_hate_model.joblib"
DEVANAGARI_RE = re.compile(r'[\u0900-\u097F]+')

# Minimal Marathi stopword list (add more as needed)
MARATHI_STOPWORDS = set([
    "आहे", "होते", "नाही", "काय", "आणि", "पण", "तो", "ती", "हे", "मी",
    "तू", "आपण", "आपल्या", "आम्ही", "त्याने", "त्याची", "त्यांना", "कसे",
    "कोण", "जसे", "असे", "माझं", "तिचं", "त्याचं", "ते", "सर्व", "ही", "हा"
])

def devanagari_tokens(text):
    """Keep only Devanagari tokens (backup function)."""
    return " ".join(DEVANAGARI_RE.findall(str(text)))

def clean_and_tokenize_marathi(text):
    """Full NLP preprocessing using NLTK for Marathi text."""
    text = str(text).strip()
    # Keep only Devanagari words
    text = " ".join(DEVANAGARI_RE.findall(text))
    if not text:
        return ""
    # Tokenize (uses punkt tokenizer)
    tokens = word_tokenize(text)
    # Remove stopwords and short tokens
    tokens = [t for t in tokens if t not in MARATHI_STOPWORDS and len(t) > 1]
    return " ".join(tokens)

def train_and_save_model_from_df(df, model_path=MODEL_FILE_DEFAULT):
    """Train a TF-IDF + LogisticRegression model from a dataframe with 'text' and 'label' columns."""
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.linear_model import LogisticRegression
    from sklearn.feature_extraction.text import TfidfVectorizer

    df = df.copy()
    # normalize column names
    if 'text' not in df.columns:
        text_cols = [c for c in df.columns if any(k in c.lower() for k in ('text','sentence','comment','message'))]
        if not text_cols:
            raise ValueError("No text-like column found")
        df.rename(columns={text_cols[0]: 'text'}, inplace=True)
    if 'label' not in df.columns:
        label_cols = [c for c in df.columns if any(k in c.lower() for k in ('label','class','category'))]
        if not label_cols:
            raise ValueError("No label-like column found")
        df.rename(columns={label_cols[0]: 'label'}, inplace=True)

    df = df[['text','label']].dropna().astype(str)
    df['text_proc'] = df['text'].apply(clean_and_tokenize_marathi)

    X = df['text_proc'].values
    y = df['label'].values

    # if too few classes or samples, raise
    if len(set(y)) < 2:
        raise ValueError("Need at least two classes to train (found: %s)" % set(y))

    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)
    vect = TfidfVectorizer(analyzer='char_wb', ngram_range=(3,5), max_features=20000)
    clf = LogisticRegression(max_iter=1000, class_weight='balanced', solver='liblinear')

    pipe = Pipeline([('tfidf', vect), ('clf', clf)])
    pipe.fit(X_train, y_train)

    joblib.dump(pipe, model_path)
    return pipe

class HateSpeechApp:
    def __init__(self, root):
        self.root = root
        root.title("Marathi Hate Speech Detector")
        root.geometry("720x520")

        self.model = None
        self.model_path = MODEL_FILE_DEFAULT
        self.loaded_dataset_path = None

        # Top row: Load model / Train buttons
        top = tk.Frame(root)
        top.pack(fill='x', pady=6)
        tk.Button(top, text="Load Model", command=self.load_model_file).pack(side='left', padx=6)
        tk.Button(top, text="Load Dataset (CSV/XLSX)", command=self.load_dataset_dialog).pack(side='left', padx=6)
        tk.Button(top, text="Train & Save Model (from loaded dataset)", command=self.train_from_loaded_dataset).pack(side='left', padx=6)
        tk.Button(top, text="Clear Output", command=self.clear_output).pack(side='right', padx=6)

        # Input label and box
        tk.Label(root, text="Enter Marathi text to classify:", font=("Arial", 12)).pack(anchor='w', padx=8)
        self.input_box = scrolledtext.ScrolledText(root, height=6)
        self.input_box.pack(fill='both', padx=8, pady=(4,8))

        # Example quick-fill buttons (safe, non-hateful) to test UI
        ex_frame = tk.Frame(root)
        ex_frame.pack(fill='x', padx=8, pady=(0,6))
        tk.Label(ex_frame, text="Examples:").pack(side='left')
        examples = [
            "आज हवामान खूप छान आहे।",
            "तो शाळेत गेला आणि मित्रांना भेटला।",
            "माझं नाव आरती आहे।",
            "[HATE_REMOVED]"  # placeholder to test masked entries (if any)
        ]
        for ex in examples:
            btn = tk.Button(ex_frame, text=(ex[:20] + "...") if len(ex) > 20 else ex, command=lambda e=ex: self.fill_example(e))
            btn.pack(side='left', padx=4)

        # Predict button and result
        ctrl = tk.Frame(root)
        ctrl.pack(pady=6)
        tk.Button(ctrl, text="Predict", command=self.predict_text, width=12).pack()

        self.result_label = tk.Label(root, text="", font=("Arial", 14, "bold"))
        self.result_label.pack(pady=6)

        # Details area (processed text, probabilities)
        tk.Label(root, text="Details:").pack(anchor='w', padx=8)
        self.details = scrolledtext.ScrolledText(root, height=10)
        self.details.pack(fill='both', padx=8, pady=(4,8))

        # Try auto-load default model if exists
        if os.path.exists(self.model_path):
            try:
                self.model = joblib.load(self.model_path)
                print(f"Loaded model from {self.model_path}")
            except Exception as e:
                messagebox.showwarning("Model Load Failed", f"Could not load default model: {e}")

    def load_model_file(self):
        path = filedialog.askopenfilename(title="Select model file (.joblib)", filetypes=[("Joblib","*.joblib"),("All files","*.*")])
        if not path:
            return
        try:
            self.model = joblib.load(path)
            self.model_path = path
            messagebox.showinfo("Model Loaded", f"Loaded model: {os.path.basename(path)}")
        except Exception as e:
            messagebox.showerror("Load Error", f"Failed to load model:\n{e}")

    def load_dataset_dialog(self):
        path = filedialog.askopenfilename(title="Select labelled dataset (CSV/XLSX)", filetypes=[("CSV/Excel","*.csv;*.xls;*.xlsx")])
        if not path:
            return
        self.loaded_dataset_path = path
        messagebox.showinfo("Dataset Selected", f"Selected dataset: {os.path.basename(path)}")

    def train_from_loaded_dataset(self):
        if not self.loaded_dataset_path:
            messagebox.showwarning("No dataset", "Please load a labelled dataset first (CSV/XLSX).")
            return
        try:
            if self.loaded_dataset_path.lower().endswith(('.xls', '.xlsx')):
                df = pd.read_excel(self.loaded_dataset_path)
            else:
                df = pd.read_csv(self.loaded_dataset_path, encoding='utf-8')
            model = train_and_save_model_from_df(df, model_path=self.model_path)
            self.model = model
            messagebox.showinfo("Training Complete", f"Model trained and saved to {self.model_path}")
        except Exception as e:
            messagebox.showerror("Training Error", f"Training failed:\n{e}")

    def fill_example(self, text):
        self.input_box.delete(1.0, tk.END)
        self.input_box.insert(tk.END, text)

    def predict_text(self):
        txt = self.input_box.get(1.0, tk.END).strip()
        if not txt:
            messagebox.showwarning("Input Missing", "Please enter text to classify.")
            return
        if self.model is None:
            messagebox.showwarning("No Model", "No model loaded. Click 'Load Model' or 'Train & Save Model'.")
            return
        try:
            proc = clean_and_tokenize_marathi(txt)
            pred = self.model.predict([proc])[0]
            probs = None
            try:
                if hasattr(self.model, "predict_proba"):
                    probs = self.model.predict_proba([proc])[0]
            except Exception:
                probs = None
            # update UI
            color = 'red' if str(pred).lower().startswith('hate') or str(pred).lower().startswith('1') else 'green'
            self.result_label.config(text=f"Prediction: {pred}", fg=color)
            self.details.delete(1.0, tk.END)
            self.details.insert(tk.END, f"Original: {txt}\nProcessed: {proc}\n\n")
            if probs is not None:
                try:
                    classes = self.model.classes_
                    prob_text = "\n".join([f"{c}: {p:.3f}" for c,p in zip(classes, probs)])
                    self.details.insert(tk.END, f"Probabilities:\n{prob_text}\n")
                except Exception:
                    self.details.insert(tk.END, f"Probabilities: {probs}\n")
        except Exception as e:
            messagebox.showerror("Prediction Error", f"Failed to predict:\n{e}")

    def clear_output(self):
        self.input_box.delete(1.0, tk.END)
        self.result_label.config(text="")
        self.details.delete(1.0, tk.END)

if __name__ == "__main__":
    try:
        root = tk.Tk()
    except Exception as e:
        print("Tkinter could not start. Error:", e)
        raise
    app = HateSpeechApp(root)
    root.mainloop()
