try:
    from src.prediction import predict_performance
except ImportError:
    from prediction import predict_performance


def get_float_input(prompt, min_val=0, max_val=100):
    while True:
        try:
            value = float(input(prompt))
            if min_val <= value <= max_val:
                return value
            print(f"Please enter a value between {min_val} and {max_val}.")
        except ValueError:
            print("Invalid input. Please enter a number.")


def get_int_input(prompt, valid_values):
    while True:
        try:
            value = int(input(prompt))
            if value in valid_values:
                return value
            print(f"Please enter one of: {valid_values}")
        except ValueError:
            print("Invalid input. Please enter a whole number.")


def run_cli():
    print("=" * 55)
    print("  AI-Powered Student Performance Prediction System")
    print("=" * 55)

    while True:
        print("\nEnter student details:")
        attendance = get_float_input("1. Attendance Percentage (0-100): ", 0, 100)
        study_hours = get_float_input("2. Study Hours per week (0-60): ", 0, 60)
        exam_score = get_float_input("3. Previous Exam Marks (0-100): ", 0, 100)
        assignments = get_float_input("4. Assignment Completion % (0-100): ", 0, 100)
        discussions = get_int_input("5. Classroom Participation (1 = Yes, 0 = No): ", [0, 1])
        stress_level = get_int_input("6. Stress Level (0 = Low, 1 = Medium, 2 = High): ", [0, 1, 2])

        student_data = {
            "Attendance": attendance,
            "StudyHours": study_hours,
            "ExamScore": exam_score,
            "AssignmentCompletion": assignments,
            "Discussions": discussions,
            "StressLevel": stress_level,
        }

        category, observations, suggestions = predict_performance(student_data)

        print("\n" + "-" * 55)
        print(f"Predicted Academic Performance: {category}")
        print("-" * 55)

        print("\nObservations:")
        for obs in observations:
            print(f" - {obs}")

        print("\nSuggestions:")
        for sug in suggestions:
            print(f" - {sug}")
        print("-" * 55)

        again = input("\nPredict for another student? (y/n): ").strip().lower()
        if again != "y":
            print("\nExiting application. Goodbye!")
            break


if __name__ == "__main__":
    run_cli()