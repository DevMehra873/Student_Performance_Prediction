# AI-Powered Student Performance Prediction System

## 1. Project Overview & Problem Statement
This command-line Machine Learning application predicts a student's academic performance category (**Good Performance**, **Average Performance**, or **Needs Improvement**) by analyzing attendance percentage, weekly study hours, previous exam marks, assignment completion, classroom participation, and stress level.

## 2. Objectives & Key Features
- Clean and preprocess student academic records (missing values, duplicates, encoding, and feature scaling).
- Perform Exploratory Data Analysis (EDA) and generate visual insights.
- Train and compare three classification models: **Logistic Regression**, **Decision Tree**, and **Random Forest**.
- Save the best-performing model and serve predictions through an interactive terminal app with personalized observations and suggestions.

## 3. Technologies & Libraries Used
- Python 3
- Pandas, NumPy
- Matplotlib, Seaborn
- Scikit-learn
- Joblib

## 4. Dataset Details & Source
- **File:** `dataset/student_performance.csv`
- **Cleaned Records:** 12,470 rows, 16 columns
- **Source:** https://github.com/satya-30/AcademicPerformanceAnalysis/blob/main/Student_performance_10k.csv

## 5. Installation Instructions
1. Clone this repository:
   ```bash
   git clone https://github.com/DevMehra873/Student_Performance_Prediction.git
   cd Student_Performance_Prediction

 ## 6. Execution Commands
 python src/preprocessing.py
 python src/eda.py
 python src/train_model.py
 python main.py

  ## 6. outputs
 Model,CV Accuracy,Test Accuracy,Precision,Recall,F1-Score
 Logistic Regression,0.9941,0.9964,0.9964,0.9964,0.9964
 Decision Tree,1.0,1.0,1.0,1.0,1.0
 Random Forest,1.0,1.0,1.0,1.0,1.0

Best Model: Decision Tree (F1-Score: 1.0000)