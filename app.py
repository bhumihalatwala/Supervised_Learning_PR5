from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Smart Outcome Predictor",
    page_icon="🎓",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
CLF_PATH = BASE_DIR / "models" / "clf_pipeline.pkl"
REG_PATH = BASE_DIR / "models" / "reg_pipeline.pkl"


@st.cache_resource
def load_models():
    clf = joblib.load(CLF_PATH)
    reg = joblib.load(REG_PATH)
    return clf, reg


st.title("🎓 Smart Outcome Predictor")
st.caption(
    "Ensemble-based EdTech predictor for **Course Completion Status** "
    "(Stacking Classifier) and **Final Performance Score** (Stacking Regressor)."
)

if not CLF_PATH.exists() or not REG_PATH.exists():
    st.error("Model artifacts not found in `models/`. Please ensure `clf_pipeline.pkl` and `reg_pipeline.pkl` are present.")
    st.stop()

clf_model, reg_model = load_models()

tab_predict, tab_summary = st.tabs(["🔮 Student Predictor", "📊 Model Comparison"])

with tab_predict:
    with st.form("student_input_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.subheader("Student Profile")
            age = st.slider("Age", min_value=16, max_value=45, value=24)
            country_region = st.selectbox(
                "Country / Region",
                ["Asia", "Americas", "Europe", "Africa", "Oceania"],
            )
            education_background = st.selectbox(
                "Education Background",
                ["Undergrad", "Graduate", "WorkingPro", "HighSchool"],
            )
            device_type = st.selectbox(
                "Primary Device",
                ["Mobile", "Laptop", "Tablet"],
            )

        with col2:
            st.subheader("Course Details")
            course_category = st.selectbox(
                "Course Category",
                ["Data", "Programming", "Business", "Design", "Marketing"],
            )
            course_level = st.selectbox(
                "Course Level",
                ["Beginner", "Intermediate", "Advanced"],
            )
            week_of_year = st.slider("Start Week of Year", min_value=1, max_value=52, value=26)
            attendance_rate = st.slider(
                "Attendance Rate", min_value=0.30, max_value=1.00, value=0.85, step=0.01
            )

        with col3:
            st.subheader("Engagement & Assessments")
            sessions = st.number_input("Total Sessions", min_value=1, max_value=100, value=18)
            time_spent_hours = st.number_input(
                "Time Spent (Hours)", min_value=0.5, max_value=100.0, value=16.5, step=0.5
            )
            videos_watched = st.number_input("Videos Watched", min_value=0, max_value=200, value=23)
            quiz_attempts = st.number_input("Quiz Attempts", min_value=0, max_value=30, value=7)
            assignments_submitted = st.number_input(
                "Assignments Submitted", min_value=0, max_value=15, value=4
            )
            forum_posts = st.number_input("Forum Posts", min_value=0, max_value=20, value=1)
            avg_quiz_score = st.slider(
                "Average Quiz Score", min_value=0.0, max_value=100.0, value=67.0, step=0.5
            )

        submitted = st.form_submit_button("Predict Student Outcome", use_container_width=True)

    if submitted:
        input_df = pd.DataFrame([{
            "age": age,
            "country_region": country_region,
            "device_type": device_type,
            "education_background": education_background,
            "course_level": course_level,
            "course_category": course_category,
            "week_of_year": week_of_year,
            "sessions": sessions,
            "time_spent_hours": time_spent_hours,
            "videos_watched": videos_watched,
            "quiz_attempts": quiz_attempts,
            "assignments_submitted": assignments_submitted,
            "forum_posts": forum_posts,
            "avg_quiz_score": avg_quiz_score,
            "attendance_rate": attendance_rate,
        }])

        comp_pred = int(clf_model.predict(input_df)[0])
        comp_prob = float(clf_model.predict_proba(input_df)[0][1])
        score_pred = float(reg_model.predict(input_df)[0])
        score_pred = max(0.0, min(100.0, score_pred))

        st.divider()
        m1, m2, m3 = st.columns(3)
        status_label = "Completed ✅" if comp_pred == 1 else "Not Completed ⚠️"
        m1.metric("Predicted Completion Status", status_label)
        m2.metric("Completion Probability", f"{comp_prob * 100:.1f}%")
        m3.metric("Projected Final Score", f"{score_pred:.1f} / 100")

        if comp_prob >= 0.65:
            st.success(
                "Student is **on track** to complete the course. Continue regular engagement and weekly quizzes."
            )
        elif comp_prob >= 0.40:
            st.warning(
                "Student is in the **moderate risk** zone. Recommend targeted quiz practice and assignment reminders."
            )
        else:
            st.error(
                "Student is at **high risk of drop-off**. Recommend proactive mentor outreach and attendance support."
            )

with tab_summary:
    st.subheader("Classification Benchmark (Target: `completion_status`)")
    clf_table = pd.DataFrame([
        {"Model": "Stacking Classifier", "Train Acc": 0.7409, "Test Acc": 0.7433, "Precision": 0.6881, "Recall": 0.5769, "F1-Score": 0.6276, "ROC-AUC": 0.7944},
        {"Model": "Logistic Regression", "Train Acc": 0.7358, "Test Acc": 0.7442, "Precision": 0.6856, "Recall": 0.5872, "F1-Score": 0.6326, "ROC-AUC": 0.7940},
        {"Model": "Voting (Soft)", "Train Acc": 0.7507, "Test Acc": 0.7365, "Precision": 0.6790, "Recall": 0.5641, "F1-Score": 0.6162, "ROC-AUC": 0.7916},
        {"Model": "XGBoost Classifier", "Train Acc": 0.7450, "Test Acc": 0.7365, "Precision": 0.6779, "Recall": 0.5667, "F1-Score": 0.6173, "ROC-AUC": 0.7906},
        {"Model": "AdaBoost Classifier", "Train Acc": 0.7353, "Test Acc": 0.7365, "Precision": 0.6883, "Recall": 0.5436, "F1-Score": 0.6074, "ROC-AUC": 0.7850},
        {"Model": "Bagging Classifier", "Train Acc": 0.7750, "Test Acc": 0.7327, "Precision": 0.6707, "Recall": 0.5641, "F1-Score": 0.6128, "ROC-AUC": 0.7805},
        {"Model": "Decision Tree", "Train Acc": 0.7534, "Test Acc": 0.7144, "Precision": 0.6431, "Recall": 0.5359, "F1-Score": 0.5846, "ROC-AUC": 0.7531},
        {"Model": "Voting (Hard)", "Train Acc": 0.7486, "Test Acc": 0.7413, "Precision": 0.6971, "Recall": 0.5487, "F1-Score": 0.6141, "ROC-AUC": None},
    ])
    st.dataframe(clf_table, use_container_width=True, hide_index=True)

    st.subheader("Regression Benchmark (Target: `final_score`)")
    reg_table = pd.DataFrame([
        {"Model": "Stacking Regressor", "Train R²": 0.5055, "MAE": 7.7927, "RMSE": 9.7101, "Test R²": 0.4954},
        {"Model": "Ridge Regression", "Train R²": 0.4993, "MAE": 7.8158, "RMSE": 9.7297, "Test R²": 0.4933},
        {"Model": "XGBoost Regressor", "Train R²": 0.5134, "MAE": 7.8742, "RMSE": 9.8351, "Test R²": 0.4823},
        {"Model": "Bagging Regressor", "Train R²": 0.5485, "MAE": 8.0770, "RMSE": 10.0387, "Test R²": 0.4606},
        {"Model": "AdaBoost Regressor", "Train R²": 0.4346, "MAE": 8.5286, "RMSE": 10.5065, "Test R²": 0.4092},
        {"Model": "Decision Tree", "Train R²": 0.4884, "MAE": 8.6966, "RMSE": 10.7553, "Test R²": 0.3809},
    ])
    st.dataframe(reg_table, use_container_width=True, hide_index=True)
