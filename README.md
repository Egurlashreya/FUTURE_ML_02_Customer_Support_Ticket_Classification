# Customer Support Ticket Classification using NLP

## Overview

This project implements a Machine Learning and Natural Language Processing (NLP) based Customer Support Ticket Classification System. The goal is to automatically categorize customer support tickets into predefined categories based on the ticket description.

Automating ticket classification helps organizations route customer issues to the appropriate support teams, reduce response times, and improve customer service efficiency.

---

## Problem Statement

Customer support teams receive thousands of tickets daily. Manually categorizing each ticket is time-consuming and prone to inconsistencies.

This project uses NLP techniques and Machine Learning algorithms to automatically classify support tickets into categories such as:

- Technical Issue
- Billing Inquiry
- Product Inquiry
- Refund Request
- Cancellation Request

---

## Features

- Text preprocessing and cleaning
- TF-IDF Vectorization
- Automatic ticket categorization
- Machine Learning based classification
- Model evaluation and performance analysis
- Classification report generation

---

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- TF-IDF Vectorizer
- Logistic Regression
- Jupyter Notebook

---

## Dataset Information

The dataset contains customer support tickets with information such as:

- Ticket Subject
- Ticket Description
- Ticket Type
- Ticket Priority
- Customer Details
- Ticket Status

Target Variable:

```text
Ticket Type
```

Categories:

- Technical Issue
- Billing Inquiry
- Product Inquiry
- Refund Request
- Cancellation Request

---

## Project Workflow

```text
Customer Support Tickets
            │
            ▼
Text Preprocessing
            │
            ▼
TF-IDF Vectorization
            │
            ▼
Train-Test Split
            │
            ▼
Logistic Regression Model
            │
            ▼
Prediction
            │
            ▼
Model Evaluation
```

---

## Methodology

### 1. Data Preprocessing

- Loaded the dataset
- Removed columns with excessive missing values
- Selected ticket descriptions as input features
- Selected ticket type as the target variable

### 2. Feature Extraction

Used TF-IDF (Term Frequency-Inverse Document Frequency) to convert ticket descriptions into numerical feature vectors.

```python
vectorizer = TfidfVectorizer(max_features=5000)
```

### 3. Train-Test Split

Split the dataset into training and testing sets.

```python
train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
```

### 4. Model Training

Trained a Logistic Regression classifier on the TF-IDF vectors.

```python
model = LogisticRegression(max_iter=1000)
```

### 5. Prediction and Evaluation

Evaluated model performance using:

- Accuracy Score
- Precision
- Recall
- F1 Score
- Classification Report

---

## Results

### Model Used

- Logistic Regression

### Performance

```text
Accuracy: 19.13%
```

### Classification Report

The model achieved similar performance across all ticket categories.

Due to significant overlap in ticket descriptions across different classes, the classification task proved challenging. Many ticket descriptions contained nearly identical language while belonging to different ticket types.

This project demonstrates the complete NLP classification workflow despite the limitations of the dataset.

---

## Challenges Faced

- Highly similar ticket descriptions across categories
- Limited distinguishing keywords between classes
- Overlapping language patterns
- Reduced classification accuracy due to dataset ambiguity

---

## Future Improvements

- Advanced text preprocessing
- Feature engineering
- Hyperparameter tuning
- Use of Word Embeddings (Word2Vec, GloVe)
- Transformer-based models (BERT)
- Ensemble classification methods

---

## Learning Outcomes

Through this project, I learned:

- NLP preprocessing techniques
- TF-IDF Vectorization
- Text classification workflows
- Logistic Regression for NLP tasks
- Model evaluation metrics
- Handling real-world dataset challenges

---

## Author

**Shreya Egurla**

Machine Learning Internship Project – Future Interns
