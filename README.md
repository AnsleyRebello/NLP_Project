# Marathi Hate Speech Detector

A simple GUI application for detecting hate speech in Marathi text using keyword-based classification.

## How to Run

**Main Application:**
```
python main.py
```

**Evaluation Script:**
```
python evaluation.py
```

## Requirements

Install the required packages:
```
pip install pandas matplotlib openpyxl tkinter
```

For evaluation script (optional):
```
pip install scikit-learn seaborn
```

## Files

- **main.py** - Main GUI application for hate speech detection
- **evaluation.py** - Model evaluation and performance metrics
- **hate_4class_test.xlsx** - Training/test dataset with Marathi text and labels
- **README.md** - This file

## Usage

1. Run `main.py` to open the GUI
2. Enter Marathi text in the input area
3. Click "Analyze Text" to detect hate speech
4. View results including classification, confidence, and detected keywords

## Features

- **Real-time Analysis**: Instant hate speech detection
- **Confidence Scoring**: Shows how certain the model is
- **Keyword Detection**: Shows which words triggered the detection
- **Detailed Analysis**: Provides comprehensive analysis report
- **Simple Interface**: Easy-to-use GUI for non-technical users

## Dataset Format

The Excel file should contain:
- Text column (with names like 'text', 'comment', 'message')
- Label column (with names like 'label', 'class', 'category')
- Labels should contain 'hate', 'offensive', or 'toxic' for positive cases

## Model

Currently uses a simple keyword-based approach. For production use, consider implementing:
- Machine Learning models (SVM, Random Forest, etc.)
- Deep Learning approaches (LSTM, BERT, etc.)
- More sophisticated feature extraction

## Evaluation

Run `evaluation.py` to get:
- Accuracy, Precision, Recall, F1-Score
- Confusion Matrix
- Performance visualizations
- Dataset distribution analysis
