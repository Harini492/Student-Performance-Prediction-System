# 🎓 Student Performance Prediction System

> An end-to-end Machine Learning application that predicts a student's final exam score
> and categorises performance — built for final-year engineering capstones and AI/ML portfolios.

---

## 📌 Table of Contents
- [Project Abstract](#-project-abstract)
- [Problem Statement](#-problem-statement)
- [System Architecture](#-system-architecture)
- [Technology Stack](#-technology-stack)
- [Dataset](#-dataset)
- [ML Models](#-ml-models)
- [Quick Start](#-quick-start)
- [Project Structure](#-project-structure)
- [Screenshots](#-screenshots)
- [Future Enhancements](#-future-enhancements)
- [Resume Description](#-resume-description)

---

## 📝 Project Abstract

The **Student Performance Prediction System** is a complete end-to-end ML application
that predicts a student's final exam score from six key academic and behavioural indicators.
Built with **Python, Scikit-Learn, and Streamlit**, it covers the entire ML lifecycle —
synthetic data generation, preprocessing, model training (GridSearchCV + CV), evaluation,
and an interactive web dashboard with PDF report download.

---

## ❓ Problem Statement

Educational institutions often identify at-risk students too late for effective intervention.
This system provides an early-warning tool: given current academic metrics, it predicts
likely final exam performance and categorises students into:

| Score | Category | Action |
|-------|----------|--------|
| 85–100 | 🏆 Excellent | Maintain & mentor |
| 70–84  | 👍 Good | Minor improvements |
| 50–69  | 📘 Average | Targeted intervention |
| 0–49   | ⚠️ Needs Improvement | Urgent support |

---

## 🏗️ System Architecture

```
generate_dataset.py ──► data/dataset.csv (1,200 records)
                               │
                        train_model.py
                          ├── Preprocessing (imputation → outlier removal → encoding → scaling → split)
                          ├── EDA (8 charts → reports/plots/)
                          ├── GridSearchCV + 5-fold CV
                          │     ├── Linear Regression
                          │     ├── Decision Tree
                          │     ├── Random Forest
                          │     └── Gradient Boosting
                          ├── Evaluation (MAE / MSE / RMSE / R²)
                          └── models/best_model.pkl
                               │
                        prediction.py  (CLI + importable API)
                               │
                           app.py  (Streamlit web app)
                          ├── 🏠 Home Dashboard
                          ├── 🔮 Predict Score + PDF
                          ├── 📊 EDA Explorer
                          ├── 🤖 Model Insights
                          └── 📄 Documentation
```

---

## 🛠️ Technology Stack

| Component | Technology | Version |
|-----------|-----------|---------|
| Language | Python | 3.12 |
| Data Wrangling | Pandas, NumPy | 2.x / 1.26 |
| Machine Learning | Scikit-Learn | 1.4 |
| Statistical Outliers | SciPy | 1.12 |
| Visualisation | Matplotlib, Seaborn | 3.8 / 0.13 |
| Interactive Charts | Plotly | 5.18 |
| Web App | Streamlit | 1.31 |
| PDF Generation | ReportLab | 4.1 |
| Serialisation | Pickle / Joblib | stdlib |

---

## 📊 Dataset

- **Records:** 1,200 students  
- **Features:** 6 numeric/categorical  
- **Target:** Final Exam Score (0–100)  
- **Missing data:** ~5% randomly introduced, then median-imputed

| Feature | Type | Range |
|---------|------|-------|
| Attendance_Percentage | Float | 30–100 |
| Study_Hours_Per_Week | Float | 1–40 |
| Assignment_Completion_Rate | Float | 20–100 |
| Previous_Semester_Marks | Float | 30–100 |
| Participation_Score | Float | 1–10 |
| Extracurricular_Activities | Categorical | Yes / No |

---

## 🤖 ML Models

| Model | MAE | RMSE | R² | CV-R² |
|-------|-----|------|----|-------|
| Linear Regression | ~5.6 | ~7.0 | ~0.56 | ~0.60 |
| Decision Tree | ~7.3 | ~8.9 | ~0.29 | ~0.33 |
| Random Forest | ~5.9 | ~7.5 | ~0.50 | ~0.53 |
| Gradient Boosting | ~6.0 | ~7.5 | ~0.50 | ~0.56 |

---

## 🚀 Quick Start

```bash
# 1. Clone repository
git clone https://github.com/your-username/student-performance-predictor.git
cd student-performance-predictor

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate dataset & train models
python train_model.py

# 4. CLI prediction
python prediction.py

# 5. Launch Streamlit web app
streamlit run app.py
```

---

## 📁 Project Structure

```
student_performance/
├── data/
│   └── dataset.csv              # 1,200 synthetic student records
├── models/
│   └── best_model.pkl           # Pickled best model + preprocessing artefacts
├── reports/
│   └── plots/                   # EDA charts (PNG)
├── generate_dataset.py          # Synthetic data generator
├── train_model.py               # Full ML pipeline
├── prediction.py                # CLI + importable prediction API
├── app.py                       # Streamlit web application
├── requirements.txt             # Python dependencies
└── README.md
```

---

## 🔮 Future Enhancements

- **SHAP explainability** for per-prediction feature attribution
- Real student data via **LMS API** (Moodle / Canvas)
- Deep learning model **(MLP / LSTM)**
- Email / SMS alert system
- **Docker** + cloud deployment (AWS / GCP)
- Subject-wise multi-output regression
- **Mobile app** (React Native + FastAPI)

---

## 💼 Resume Description

```
Student Performance Prediction System | Python · Scikit-Learn · Streamlit

• Developed an end-to-end ML application predicting student final exam scores
  from 6 behavioural and academic features across 1,200 synthetic records.
• Implemented preprocessing pipeline (imputation, IQR outlier removal, StandardScaler),
  trained 4 regression models with GridSearchCV + 5-fold cross-validation.
• Deployed interactive Streamlit dashboard with real-time prediction, gauge charts,
  radar profiles, PDF report download, and performance categorisation.
• Best model: Linear Regression (R² ≈ 0.56, RMSE ≈ 7.0).
```

---

> Built for final-year engineering capstone & AI/ML Engineer portfolio 🚀
