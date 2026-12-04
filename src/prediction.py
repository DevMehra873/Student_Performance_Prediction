import joblib
import pandas as pd


def load_artifacts():
    model = joblib.load("models/best_model.pkl")
    scaler = joblib.load("models/scaler.pkl")
    target_encoder = joblib.load("models/target_encoder.pkl")
    feature_encoders = joblib.load("models/feature_encoders.pkl")
    feature_columns = joblib.load("models/feature_columns.pkl")
    return model, scaler, target_encoder, feature_encoders, feature_columns


def generate_suggestions(student_data, predicted_category):
    observations = []
    suggestions = []

    attendance = student_data.get("Attendance", 75)
    study_hours = student_data.get("StudyHours", 15)
    exam_score = student_data.get("ExamScore", 65)
    assignments = student_data.get("AssignmentCompletion", 75)
    discussions = student_data.get("Discussions", 1)
    stress = student_data.get("StressLevel", 1)

    if attendance < 75:
        observations.append(f"Attendance is low ({attendance}%).")
        suggestions.append("Aim for at least 80-85% attendance to avoid missing core lectures.")
    else:
        observations.append(f"Attendance is strong ({attendance}%).")

    if study_hours < 10:
        observations.append(f"Study hours are on the lower side ({study_hours} hrs).")
        suggestions.append("Increase focused self-study time by 1-2 hours daily using a fixed schedule.")
    else:
        observations.append(f"Study hours are consistent ({study_hours} hrs).")

    if exam_score < 60:
        observations.append(f"Previous exam score needs attention ({exam_score}%).")
        suggestions.append("Practice past exam papers and review weak topics weekly.")
    else:
        observations.append(f"Previous exam score is solid ({exam_score}%).")

    if assignments < 70:
        observations.append(f"Assignment completion is low ({assignments}%).")
        suggestions.append("Prioritize completing all assignments on time to strengthen fundamentals.")

    if discussions == 0:
        observations.append("Low classroom participation.")
        suggestions.append("Participate more in class discussions and ask questions when stuck.")

    if stress >= 2:
        observations.append("High stress level reported.")
        suggestions.append("Break study sessions into smaller blocks with short breaks to reduce burnout.")

    if not suggestions:
        suggestions.append("Keep up your current study routine and continue practicing consistently.")

    return observations, suggestions


def predict_performance(student_data):
    model, scaler, target_encoder, feature_encoders, feature_columns = load_artifacts()

    # Default values for any extra dataset columns not entered manually
    defaults = {
        "StudyHours": 15,
        "Attendance": 75,
        "Resources": 1,
        "Extracurricular": 1,
        "Motivation": 1,
        "Internet": 1,
        "Gender": 0,
        "Age": 20,
        "LearningStyle": 1,
        "OnlineCourses": 1,
        "Discussions": 1,
        "AssignmentCompletion": 75,
        "ExamScore": 65,
        "EduTech": 1,
        "StressLevel": 1,
    }

    row = {}
    for col in feature_columns:
        row[col] = student_data.get(col, defaults.get(col, 0))

    input_df = pd.DataFrame([row])[feature_columns]

    # Encode categorical columns if any were encoded during training
    for col, encoder in feature_encoders.items():
        if col in input_df.columns:
            try:
                input_df[col] = encoder.transform(input_df[col].astype(str))
            except ValueError:
                input_df[col] = 0

    input_scaled = scaler.transform(input_df)
    pred_encoded = model.predict(input_scaled)[0]
    predicted_category = target_encoder.inverse_transform([pred_encoded])[0]

    observations, suggestions = generate_suggestions(row, predicted_category)
    return predicted_category, observations, suggestions