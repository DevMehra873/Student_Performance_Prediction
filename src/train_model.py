import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

try:
    from src.preprocessing import load_and_preprocess_data
except ImportError:
    from preprocessing import load_and_preprocess_data


def train_and_evaluate():
    # 1. Load preprocessed train/test data
    X_train, X_test, y_train, y_test, feature_names = load_and_preprocess_data()
    target_encoder = joblib.load("models/target_encoder.pkl")
    class_names = target_encoder.classes_

    
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    }

    results = []
    best_model = None
    best_model_name = ""
    best_f1 = -1.0

    os.makedirs("reports", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    
    for idx, (name, model) in enumerate(models.items()):
        print(f"\nTraining {name}...")
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
        f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
        cm = confusion_matrix(y_test, y_pred)

        results.append({
            "Model": name,
            "CV Accuracy": round(cv_scores.mean(), 4),
            "Test Accuracy": round(acc, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1-Score": round(f1, 4),
        })

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names,
            ax=axes[idx],
        )
        axes[idx].set_title(f"{name}\n(F1: {f1:.4f})")
        axes[idx].set_xlabel("Predicted")
        axes[idx].set_ylabel("Actual")

        
        if f1 > best_f1:
            best_f1 = f1
            best_model = model
            best_model_name = name

    # 4. Save confusion matrices chart
    plt.tight_layout()
    plt.savefig("reports/confusion_matrices.png")
    plt.close()

  
    results_df = pd.DataFrame(results)
    print("\n=== Model Comparison Report ===")
    print(results_df.to_string(index=False))
    results_df.to_csv("reports/model_comparison.csv", index=False)

    
    joblib.dump(best_model, "models/best_model.pkl")
    print(f"\nBest Model: {best_model_name} (F1-Score: {best_f1:.4f})")
    print("Saved best model to 'models/best_model.pkl'")
    print("Saved evaluation report to 'reports/model_comparison.csv' and 'reports/confusion_matrices.png'")


if __name__ == "__main__":
    train_and_evaluate()