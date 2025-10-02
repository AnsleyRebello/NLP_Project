import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import seaborn as sns
import re

# Load the dataset from an Excel file
def load_dataset(file_path):
    try:
        df = pd.read_excel(file_path)
        return df
    except Exception as e:
        print(f"Error reading Excel file: {e}")
        return None

# Simple keyword-based hate speech detection (same as in main.py)
def detect_hate_speech_simple(text, hate_keywords):
    """
    Simple hate speech detection using keyword matching
    Returns: boolean (True if hate speech detected)
    """
    if not text or not isinstance(text, str):
        return False
    
    text_lower = text.lower()
    
    # Check for hate speech keywords
    for keyword in hate_keywords:
        if keyword.lower() in text_lower:
            return True
    
    return False

# Extract keywords from training data
def extract_hate_keywords(df):
    """
    Extract hate speech keywords from the dataset
    """
    hate_keywords = set()
    
    # Default Marathi hate speech keywords
    default_keywords = [
        'मूर्ख', 'बेवकूफ', 'गधा', 'कुत्रा', 'शैतान', 'दुष्ट',
        'मरून जा', 'नाश हो', 'घाण', 'कचरा', 'वाईट', 'बेकार'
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
            
            # Simple word extraction
            for text in hate_data[text_col].fillna(''):
                words = re.findall(r'\b\w+\b', str(text))
                hate_keywords.update([w for w in words if len(w) > 2])
    except Exception as e:
        print(f"Error extracting keywords: {e}")
    
    # Combine with default keywords
    hate_keywords.update(default_keywords)
    
    return list(hate_keywords)[:30]  # Limit to top 30

# Evaluate the hate speech detection model
def evaluate_hate_speech_detection(df, hate_keywords):
    """
    Evaluate the performance of hate speech detection
    """
    # Try to find appropriate columns
    text_columns = [col for col in df.columns if 'text' in col.lower() or 'comment' in col.lower() or 'message' in col.lower()]
    label_columns = [col for col in df.columns if 'label' in col.lower() or 'class' in col.lower() or 'category' in col.lower()]
    
    if not text_columns or not label_columns:
        print("Could not find appropriate text and label columns in the dataset")
        print("Available columns:", df.columns.tolist())
        return None
    
    text_col = text_columns[0]
    label_col = label_columns[0]
    
    print(f"Using text column: {text_col}")
    print(f"Using label column: {label_col}")
    
    # Prepare true labels (assuming hate speech is marked as containing 'hate', 'offensive', etc.)
    y_true = df[label_col].astype(str).str.contains('hate|offensive|toxic', case=False, na=False).astype(int)
    
    # Prepare predictions
    y_pred = []
    for text in df[text_col].fillna(''):
        prediction = detect_hate_speech_simple(text, hate_keywords)
        y_pred.append(int(prediction))
    
    # Calculate metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'confusion_matrix': cm,
        'y_true': y_true,
        'y_pred': y_pred
    }

# Visualize evaluation results
def plot_evaluation_results(results):
    """
    Plot evaluation metrics and confusion matrix
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # Plot metrics
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    values = [results['accuracy'], results['precision'], results['recall'], results['f1_score']]
    
    axes[0].bar(metrics, values, color=['blue', 'green', 'orange', 'red'])
    axes[0].set_ylabel('Score')
    axes[0].set_title('Hate Speech Detection Performance Metrics')
    axes[0].set_ylim(0, 1)
    
    # Add value labels on bars
    for i, v in enumerate(values):
        axes[0].text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom')
    
    # Plot confusion matrix
    sns.heatmap(results['confusion_matrix'], annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Normal', 'Hate Speech'], 
                yticklabels=['Normal', 'Hate Speech'],
                ax=axes[1])
    axes[1].set_title('Confusion Matrix')
    axes[1].set_xlabel('Predicted')
    axes[1].set_ylabel('Actual')
    
    plt.tight_layout()
    plt.show()

# Main evaluation function
def evaluate_model():
    # Load the dataset
    file_path = 'hate_4class_test.xlsx'
    df = load_dataset(file_path)
    
    if df is None:
        print("Failed to load dataset")
        return
    
    print(f"Dataset loaded successfully: {len(df)} samples")
    print(f"Columns: {df.columns.tolist()}")
    print(f"Dataset shape: {df.shape}")
    
    # Extract hate keywords
    hate_keywords = extract_hate_keywords(df)
    print(f"Extracted {len(hate_keywords)} hate keywords: {hate_keywords[:10]}...")
    
    # Evaluate the model
    results = evaluate_hate_speech_detection(df, hate_keywords)
    
    if results:
        print("\n" + "="*50)
        print("HATE SPEECH DETECTION EVALUATION RESULTS")
        print("="*50)
        print(f"Accuracy:  {results['accuracy']:.3f}")
        print(f"Precision: {results['precision']:.3f}")
        print(f"Recall:    {results['recall']:.3f}")
        print(f"F1-Score:  {results['f1_score']:.3f}")
        print("\nConfusion Matrix:")
        print("                Predicted")
        print("Actual    Normal  Hate")
        print(f"Normal    {results['confusion_matrix'][0,0]:6d}  {results['confusion_matrix'][0,1]:4d}")
        print(f"Hate      {results['confusion_matrix'][1,0]:6d}  {results['confusion_matrix'][1,1]:4d}")
        
        # Plot results
        plot_evaluation_results(results)
        
        # Additional analysis
        total_samples = len(results['y_true'])
        hate_samples = sum(results['y_true'])
        normal_samples = total_samples - hate_samples
        
        print(f"\nDataset Distribution:")
        print(f"Total samples: {total_samples}")
        print(f"Hate speech samples: {hate_samples} ({hate_samples/total_samples*100:.1f}%)")
        print(f"Normal samples: {normal_samples} ({normal_samples/total_samples*100:.1f}%)")
    else:
        print("Evaluation failed. Please check your dataset format.")

# Execute the evaluation
if __name__ == "__main__":
    evaluate_model()
