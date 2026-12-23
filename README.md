# Framingham Classification

## Project Overview
A Machine Learning project that predicts the 10-year coronary heart disease (CHD) classification using the Framingham dataset.

## Technologies Used
- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- Streamlit
- Joblib

## Machine Learning Model
- Logistic Regression
- Data preprocessing and missing-value handling
- Feature scaling
- Training and testing split
- Model evaluation using Accuracy, Precision, Recall, F1 Score and ROC AUC

## Features
- Data cleaning and preparation
- Exploratory data analysis
- CHD classification
- Confusion matrix
- ROC curve
- Feature importance visualization
- Interactive Streamlit application

## Project Structure

```text
Framingham_classification/
├── prepare_data.py
├── framingham.csv
├── train_model.py
├── heart_disease_model.pkl
├── app.py
├── requirements.txt
├── confusion_matrix.png
├── roc_curve.png
├── feature_importance.png
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

## Run Project

```bash
python prepare_data.py
python train_model.py
streamlit run app.py
```

## Author
GitHub: MuhammadSabeel394
## Live deploy link
-- https://framingham-classification.streamlit.app/

## Disclaimer
This project is for educational purposes only and is not intended for medical diagnosis.
