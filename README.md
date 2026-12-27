
# Intelligent Fraud Detection System

An end-to-end machine learning application for detecting potentially fraudulent credit card transactions using Random Forest classification.

## Live Demo

[Launch Fraud Detection Application](https://intelligent-fraud-detection-u.streamlit.app/)

## Problem Statement

Credit card fraud detection is a challenging machine learning problem due to extreme class imbalance. Traditional accuracy-based evaluation can be misleading because fraudulent transactions represent a very small proportion of the dataset.

This project focuses on identifying fraudulent transactions while minimizing false alarms.

## Dataset

- Source: [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- Total transactions: 284,807
- Legitimate transactions: 284,315
- Fraudulent transactions: 492
- Fraud percentage: 0.173%
- Input features: 30

## Key Features

- Exploratory Data Analysis (EDA)
- Correlation and feature distribution analysis
- Class imbalance handling using class weights
- Logistic Regression baseline
- Random Forest classification
- Stratified training, validation and testing split
- Validation-based threshold optimization
- Interactive fraud prediction interface
- Cloud deployment using Streamlit Community Cloud

## Project Architecture

```mermaid
flowchart TD
    A[Credit Card Dataset] --> B[Exploratory Data Analysis]
    B --> C[Data Preprocessing]
    C --> D[Stratified Data Splitting]
    D --> E[Model Training]
    E --> F[Model Evaluation]
    F --> G[Threshold Optimization]
    G --> H[Model Serialization]
    H --> I[Streamlit Application]
    I --> J[Cloud Deployment]
```

## Model Performance

Random Forest validation results at the selected classification threshold:

| Metric | Result |
|--------|--------|
| Accuracy | 99.95% |
| Precision | 91.80% |
| Recall | 75.68% |
| F1-score | 82.96% |
| Classification Threshold | 0.30 |

These are validation-set results, not independent final test results.

## Threshold Optimization

Instead of using the default classification threshold of 0.50, multiple thresholds were evaluated to balance precision and recall.

A threshold of 0.30 was selected based on validation F1-score.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib
- Streamlit
- Git and GitHub

## Project Structure

```text
intelligent-fraud-detection/
├── app/
│   ├── app.py
│   └── requirements.txt
├── data/
├── models/
│   ├── random_forest.pkl
│   └── thresholds.pkl
├── notebooks/
│   └── fraud_detection.ipynb
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation and Usage

Clone the repository:

```bash
git clone https://github.com/Udayaditya10/intelligent-fraud-detection.git
cd intelligent-fraud-detection
```

Install application dependencies:

```bash
pip install -r app/requirements.txt
```

Launch the application:

```bash
streamlit run app/app.py
```

To reproduce the training notebook, download the dataset from Kaggle, place creditcard.csv inside the data directory and install the root requirements.txt dependencies.

## Application Features

- Interactive transaction input
- Fraud probability estimation
- Threshold-based risk classification
- Transaction summary
- Input reset functionality

## Limitations

- The dataset contains anonymized PCA-transformed features.
- Model probability estimates are not necessarily calibrated.
- Earlier exploratory experiments used test data, so independent evaluation on fresh data is needed.
- The application is an educational prototype, not a production banking system.

## Future Improvements

- SHAP-based model explainability
- Business-cost-sensitive evaluation
- Batch transaction prediction
- Automated model monitoring

## Project Status

Completed and deployed.
