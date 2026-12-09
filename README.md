# 🎓 Smart Outcome Predictor – Student Outcome & Score Prediction

**Live Application:** https://smart-outcome-predictor-project.streamlit.app/

## 📌 Project Overview

This project applies supervised ensemble machine learning techniques to predict student learning outcomes in an EdTech analytics environment.

The project focuses on **Bagging, Boosting (AdaBoost & XGBoost), Voting (Hard & Soft), and Stacking Ensembles** to build a robust system that predicts both whether a student will complete a course and their expected final performance score.

A Streamlit application is also included to demonstrate the models' predictions interactively.

---

## 🎯 Objectives

- Perform exploratory data analysis and understand student engagement and assessment patterns.
- Prevent target leakage and apply data-driven preprocessing (median imputation, scaling, and encoding).
- Implement single Decision Tree baselines and compare them against Bagging ensembles.
- Implement AdaBoost and XGBoost for both classification and regression, and analyze sequential learning.
- Combine diverse linear and tree-based learners using Hard Voting, Soft Voting, and Stacking ensembles.
- Evaluate classification models using Accuracy, Precision, Recall, F1-Score, and ROC-AUC.
- Evaluate regression models using MAE, RMSE, and R² Score.
- Select and deploy the best-performing ensemble models for course completion and score prediction.

---

## 📊 Dataset

The dataset (`Smart_Outcome_Predictor_Dataset_5200.xlsx`) contains **5,200 student records** with demographic, course, engagement, and assessment-related information.

### Target Variables

1. `completion_status` (Classification)
   - `0` – Not Completed
   - `1` – Completed
2. `final_score` (Regression)
   - Continuous score from `0` to `100`

### Main Features

- `age`
- `country_region`
- `device_type`
- `education_background`
- `course_level`
- `course_category`
- `week_of_year`
- `sessions`
- `time_spent_hours`
- `videos_watched`
- `quiz_attempts`
- `assignments_submitted`
- `forum_posts`
- `avg_quiz_score`
- `attendance_rate`

`student_id` is used only as an identifier and is excluded from model training.  
`course_start_date` is excluded because `week_of_year` matches its ISO week 100%.

---

## 🛠️ Technologies

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- Joblib
- Streamlit
- Jupyter Notebook

---

## 🔄 Data Preprocessing

- Separate 80/20 train-test splits for classification (stratified) and regression.
- Target leakage prevention (`final_score` excluded from classification features; `completion_status` excluded from regression features).
- Median imputation for missing values in `time_spent_hours`, `avg_quiz_score`, and `attendance_rate`.
- Standard Scaling for numerical features.
- One-Hot Encoding (`drop="first"`) for categorical features.

---

## 🤖 Models Implemented

### Baseline & Linear Models
- Decision Tree Classifier & Regressor
- Logistic Regression & Ridge Regression

### Bagging & Boosting Ensembles
- Bagging Classifier & Regressor
- AdaBoost Classifier & Regressor
- XGBoost Classifier & Regressor

### Voting & Stacking Ensembles
- Voting Classifier (Hard & Soft Voting)
- Stacking Classifier & Stacking Regressor

---

## 📏 Evaluation Metrics

### Classification Models
- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC

Additional evaluation includes ROC curves and confusion matrices.

### Regression Models
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

Additional evaluation includes RMSE comparison charts and Actual vs. Predicted plots.

---

## 📊 Comprehensive Model Performance Comparison

### Classification (`completion_status`)

| Model | Train Accuracy | Test Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stacking Classifier [Champion]** | **0.7409** | **0.7433** | **0.6881** | **0.5769** | **0.6276** | **0.7944** |
| **Logistic Regression** | 0.7358 | 0.7442 | 0.6856 | 0.5872 | 0.6326 | 0.7940 |
| **Voting (Soft)** | 0.7507 | 0.7365 | 0.6790 | 0.5641 | 0.6162 | 0.7916 |
| **XGBoost Classifier** | 0.7450 | 0.7365 | 0.6779 | 0.5667 | 0.6173 | 0.7906 |
| **AdaBoost Classifier** | 0.7353 | 0.7365 | 0.6883 | 0.5436 | 0.6074 | 0.7850 |
| **Bagging Classifier** | 0.7750 | 0.7327 | 0.6707 | 0.5641 | 0.6128 | 0.7805 |
| **Decision Tree** | 0.7534 | 0.7144 | 0.6431 | 0.5359 | 0.5846 | 0.7531 |
| **Voting (Hard)** | 0.7486 | 0.7413 | 0.6971 | 0.5487 | 0.6141 | — |

### Regression (`final_score`)

| Model | Train R² | MAE | RMSE | Test R² |
| :--- | :---: | :---: | :---: | :---: |
| **Stacking Regressor [Champion]** | **0.5055** | **7.7927** | **9.7101** | **0.4954** |
| **Ridge Regression** | 0.4993 | 7.8158 | 9.7297 | 0.4933 |
| **XGBoost Regressor** | 0.5134 | 7.8742 | 9.8351 | 0.4823 |
| **Bagging Regressor** | 0.5485 | 8.0770 | 10.0387 | 0.4606 |
| **AdaBoost Regressor** | 0.4346 | 8.5286 | 10.5065 | 0.4092 |
| **Decision Tree** | 0.4884 | 8.6966 | 10.7553 | 0.3809 |

---

## 🔍 Key Findings

- `avg_quiz_score`, `attendance_rate`, `time_spent_hours`, `sessions`, and `videos_watched` show the strongest positive relationships with both course completion and final score.
- Bagging noticeably reduces Decision Tree variance, improving classification ROC-AUC (`0.7531` → `0.7805`) and regression R² (`0.3809` → `0.4606`).
- Regularized shallow XGBoost (`max_depth=2`) outperforms AdaBoost on both tasks.
- Combining linear models (`LogisticRegression`, `Ridge`) with tree-based ensembles via **Stacking** captures both global linear trends and non-linear interactions, achieving the highest ROC-AUC (`0.7944`) and highest Test R² (`0.4954`).

---

## 🚀 Streamlit Application

The project includes a Streamlit application (`app.py`) that provides an interactive interface for predicting student course completion and projected final scores, along with a model comparison dashboard.

Run locally with:
```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## 🏁 Conclusion

This project demonstrates an end-to-end ensemble machine learning workflow for predicting student outcomes in an EdTech platform.

It compares single trees, Bagging, AdaBoost, XGBoost, Voting, and Stacking ensembles across both classification and regression tasks.

The **Stacking Classifier** and **Stacking Regressor** are selected for deployment to support early identification of at-risk students and enable timely academic interventions.

**Explanation Video:** https://drive.google.com/file/d/1SJSwJTL4uMsEE8Tug5Jov5MhRwqDThIT/view?usp=sharing