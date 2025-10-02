import pandas as pd
import tkinter as tk
from tkinter import scrolledtext, messagebox
import re
from collections import Counter

# Load the dataset from an Excel file with error handling
def load_dataset(file_path):
    try:
        # Read Excel file
        df = pd.read_excel(file_path)
        return df
    except Exception as e:
        print(f"Error reading Excel file: {e}")
        messagebox.showerror("File Error", f"Error reading the Excel file: {e}")
        return None  # Return None if there's an error

# Simple keyword-based hate speech detection for Marathi
def detect_hate_speech(text, hate_keywords, normal_keywords):
    """
    Simple hate speech detection using keyword matching
    Returns: (is_hate, confidence, detected_keywords)
    """
    if not text or not isinstance(text, str):
        return False, 0.0, []
    
    text_lower = text.lower()
    detected_hate = []
    detected_normal = []
    
    # Check for hate speech keywords
    for keyword in hate_keywords:
        if keyword.lower() in text_lower:
            detected_hate.append(keyword)
    
    # Check for normal keywords (positive indicators)
    for keyword in normal_keywords:
        if keyword.lower() in text_lower:
            detected_normal.append(keyword)
    
    # Simple scoring logic
    hate_score = len(detected_hate)
    normal_score = len(detected_normal)
    
    if hate_score > 0:
        confidence = min(0.9, (hate_score * 0.3) + 0.1)
        return True, confidence, detected_hate
    else:
        confidence = min(0.9, (normal_score * 0.2) + 0.1) if normal_score > 0 else 0.5
        return False, confidence, []

# Extract keywords from training data for classification
def extract_keywords_from_data(df):
    """
    Extract potential hate speech and normal keywords from the dataset
    Assumes the dataset has columns with text and labels
    """
    hate_keywords = set()
    normal_keywords = set()
    
    # Common Marathi hate speech indicators (you should expand this based on your data)
    default_hate_keywords = [
        'मूर्ख', 'बेवकूफ', 'गधा', 'कुत्रा', 'शैतान', 'दुष्ट',  # Basic negative words
        'मरून जा', 'नाश हो', 'घाण', 'कचरा'  # Stronger negative expressions
    ]
    
    # Common neutral/positive Marathi words
    default_normal_keywords = [
        'चांगला', 'सुंदर', 'अच्छा', 'मित्र', 'स्नेह', 'प्रेम',
        'धन्यवाद', 'शुभेच्छा', 'आनंद', 'खुशी'
    ]
    
    try:
        # Try to find appropriate columns
        text_columns = [col for col in df.columns if 'text' in col.lower() or 'comment' in col.lower() or 'message' in col.lower()]
        label_columns = [col for col in df.columns if 'label' in col.lower() or 'class' in col.lower() or 'category' in col.lower()]
        
        if text_columns and label_columns:
            text_col = text_columns[0]
            label_col = label_columns[0]
            
            # Extract words from hate speech examples
            hate_data = df[df[label_col].astype(str).str.contains('hate|offensive|toxic', case=False, na=False)]
            normal_data = df[~df[label_col].astype(str).str.contains('hate|offensive|toxic', case=False, na=False)]
            
            # Simple word extraction (you can make this more sophisticated)
            for text in hate_data[text_col].fillna(''):
                words = re.findall(r'\b\w+\b', str(text))
                hate_keywords.update([w for w in words if len(w) > 2])
            
            for text in normal_data[text_col].fillna(''):
                words = re.findall(r'\b\w+\b', str(text))
                normal_keywords.update([w for w in words if len(w) > 2])
    except Exception as e:
        print(f"Error extracting keywords: {e}")
    
    # Combine with default keywords
    hate_keywords.update(default_hate_keywords)
    normal_keywords.update(default_normal_keywords)
    
    return list(hate_keywords)[:50], list(normal_keywords)[:50]  # Limit to top 50 each

# Main class for the Marathi Hate Speech Detection application with GUI
class MarathiHateSpeechDetectorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Marathi Hate Speech Detector")
        self.root.geometry("500x500")

        # Load the dataset
        self.file_path = 'hate_4class_test.xlsx'  # Specify the dataset file path here
        self.df = load_dataset(self.file_path)

        if self.df is None:
            return  # If loading the dataset failed, exit the app

        # Extract keywords for classification
        self.hate_keywords, self.normal_keywords = extract_keywords_from_data(self.df)

        # Display dataset info
        info_frame = tk.Frame(root)
        info_frame.pack(pady=5)
        
        info_label = tk.Label(info_frame, text=f"Dataset loaded: {len(self.df)} samples")
        info_label.pack()

        # Input label
        self.label = tk.Label(root, text="Enter Marathi text to check for hate speech:")
        self.label.pack(pady=10)

        # Text input field (larger for longer text)
        self.input_frame = tk.Frame(root)
        self.input_frame.pack(pady=10)
        
        self.input_text = scrolledtext.ScrolledText(self.input_frame, width=60, height=4)
        self.input_text.pack()

        # Analyze button
        self.analyze_button = tk.Button(root, text="Analyze Text", command=self.analyze_text, 
                                      bg="#4CAF50", fg="white", font=("Arial", 12, "bold"))
        self.analyze_button.pack(pady=10)

        # Result frame
        self.result_frame = tk.Frame(root)
        self.result_frame.pack(pady=10, fill="both", expand=True)

        # Result label
        self.result_label = tk.Label(self.result_frame, text="Analysis Result:", font=("Arial", 12, "bold"))
        self.result_label.pack(anchor="w")

        # Classification result
        self.classification_label = tk.Label(self.result_frame, text="", font=("Arial", 14, "bold"))
        self.classification_label.pack(pady=5)

        # Confidence score
        self.confidence_label = tk.Label(self.result_frame, text="", font=("Arial", 10))
        self.confidence_label.pack()

        # Detected keywords
        self.keywords_label = tk.Label(self.result_frame, text="", font=("Arial", 10))
        self.keywords_label.pack(pady=5)

        # Output text area for detailed analysis
        self.output_area = scrolledtext.ScrolledText(self.result_frame, wrap=tk.WORD, width=60, height=8)
        self.output_area.pack(pady=10, fill="both", expand=True)

    def analyze_text(self):
        input_text = self.input_text.get(1.0, tk.END).strip()
        if not input_text:
            messagebox.showwarning("Input Error", "Please enter some Marathi text to analyze.")
            return

        # Perform hate speech detection
        is_hate, confidence, detected_keywords = detect_hate_speech(
            input_text, self.hate_keywords, self.normal_keywords
        )

        # Update result display
        if is_hate:
            self.classification_label.config(text="⚠️ HATE SPEECH DETECTED", fg="red")
            result_color = "red"
            result_text = "This text appears to contain hate speech or offensive content."
        else:
            self.classification_label.config(text="✅ NO HATE SPEECH DETECTED", fg="green")
            result_color = "green"
            result_text = "This text appears to be normal/non-offensive."

        # Display confidence
        self.confidence_label.config(text=f"Confidence: {confidence:.2%}")

        # Display detected keywords
        if detected_keywords:
            keywords_text = f"Flagged keywords: {', '.join(detected_keywords)}"
            self.keywords_label.config(text=keywords_text, fg="red")
        else:
            self.keywords_label.config(text="No offensive keywords detected", fg="green")

        # Detailed analysis in output area
        self.output_area.delete(1.0, tk.END)
        analysis_text = f"""
Detailed Analysis:
================

Input Text: {input_text}

Classification: {'Hate Speech' if is_hate else 'Normal Text'}
Confidence Score: {confidence:.2%}

Detection Method: Keyword-based analysis
Total Keywords Checked: {len(self.hate_keywords)} hate, {len(self.normal_keywords)} normal

{result_text}

{'Keywords that triggered detection: ' + ', '.join(detected_keywords) if detected_keywords else 'No offensive patterns detected.'}

Note: This is a simple keyword-based detector. For production use, 
consider implementing machine learning-based classification.
        """
        
        self.output_area.insert(tk.END, analysis_text)

# Execute the GUI application
if __name__ == "__main__":
    root = tk.Tk()
    app = MarathiHateSpeechDetectorApp(root)
    root.mainloop()
