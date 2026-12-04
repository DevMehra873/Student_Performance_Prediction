import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

def map_performance(grade):
    if grade <= 1:
        return "Good Performance"
    elif grade == 2:
        return "Average Performance"
    else:
        return "Needs Improvement"

def run_eda(filepath="dataset/student_performance.csv"):
    os.makedirs("reports", exist_ok=True)
    df = pd.read_csv(filepath).drop_duplicates()
    df["Performance_Category"] = df["FinalGrade"].apply(map_performance)

   
    print("\n--- Dataset Info ---")
    print(df.info())
    print("\n--- Statistical Summary ---")
    print(df.describe())

   
    plt.figure(figsize=(7, 5))
    sns.countplot(
        data=df,
        x="Performance_Category",
        order=["Good Performance", "Average Performance", "Needs Improvement"],
        palette="viridis",
    )
    plt.title("Distribution of Student Performance Categories")
    plt.xlabel("Performance Category")
    plt.ylabel("Number of Students")
    plt.tight_layout()
    plt.savefig("reports/eda_target_distribution.png")
    plt.close()

    
    numeric_df = df.select_dtypes(include=["int64", "float64"])
    plt.figure(figsize=(12, 8))
    sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig("reports/eda_correlation_heatmap.png")
    plt.close()

    
    key_features = ["Attendance", "StudyHours", "ExamScore", "AssignmentCompletion", "Discussions"]
    for col in key_features:
        if col in df.columns:
            plt.figure(figsize=(7, 5))
            sns.boxplot(
                data=df,
                x="Performance_Category",
                y=col,
                order=["Good Performance", "Average Performance", "Needs Improvement"],
                palette="Set2",
            )
            plt.title(f"{col} vs Performance Category")
            plt.tight_layout()
            plt.savefig(f"reports/eda_{col.lower()}_boxplot.png")
            plt.close()

    print("\nEDA complete! All charts saved in the 'reports/' folder.")

if __name__ == "__main__":
    run_eda()