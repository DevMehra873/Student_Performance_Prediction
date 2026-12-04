import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib
import os

def map_performance(grade):
    if grade <= 1:
        return "Good Performance"
    elif grade == 2:
        return "Average Performance"
    else:
        return "Needs Improvement"

def load_and_preprocess_data(filepath="dataset/student_performance.csv"):
    # 1. Load dataset
    df = pd.read_csv(filepath)
    print(f"Original dataset shape: {df.shape}")

    # 2. Remove duplicate records
    df = df.drop_duplicates()
    print(f"After removing duplicates: {df.shape}")

    # 3. Handle missing values
    for col in df.columns:
        if df[col].isnull().sum() > 0:
            if df[col].dtype in ["int64", "float64"]:
                df[col] = df[col].fillna(df[col].median())
            else:
                df[col] = df[col].fillna(df[col].mode()[0])

    # 4. Create the 3 performance categories from FinalGrade
    df["Performance_Category"] = df["FinalGrade"].apply(map_performance)

    # 5. Separate features (X) and target (y)
    X = df.drop(columns=["FinalGrade", "Performance_Category"])
    y = df["Performance_Category"]

    # 6. Encode categorical feature columns (if any)
    categorical_cols = X.select_dtypes(include=["object", "category"]).columns
    encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        encoders[col] = le

    # Encode target column
    target_encoder = LabelEncoder()
    y_encoded = target_encoder.fit_transform(y.astype(str))

    # 7. Split into training (80%) and testing (20%) sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )

    # 8. Apply feature scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 9. Save scaler, encoders, and feature names for prediction.py
    os.makedirs("models", exist_ok=True)
    joblib.dump(scaler, "models/scaler.pkl")
    joblib.dump(target_encoder, "models/target_encoder.pkl")
    joblib.dump(encoders, "models/feature_encoders.pkl")
    joblib.dump(X.columns.tolist(), "models/feature_columns.pkl")

    print("Preprocessing complete! Train/test split ready and scaler saved.")
    return X_train_scaled, X_test_scaled, y_train, y_test, X.columns.tolist()

if __name__ == "__main__":
    load_and_preprocess_data()
