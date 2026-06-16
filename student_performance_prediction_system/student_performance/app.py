"""
app.py
------
Streamlit web application for the Student Performance Prediction System.

Pages
-----
🏠 Home Dashboard
🔮 Predict Score
📊 EDA Explorer
🤖 Model Insights
📄 Documentation

Run:
    streamlit run app.py
"""

import os
import io
import pickle
import warnings
import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from reportlab.lib.pagesizes import letter
from reportlab.lib           import colors
from reportlab.lib.styles    import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus      import (SimpleDocTemplate, Paragraph, Spacer,
                                     Table, TableStyle, HRFlowable)
from reportlab.lib.units     import inch

from prediction import load_bundle, predict, categorise

warnings.filterwarnings("ignore")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ══════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════════════════
# CUSTOM CSS
# ══════════════════════════════════════════════════════════════════════════════

st.markdown("""
<style>
/* ── Global typography ──────────────────────────────────────── */
html, body, [class*="css"] { font-family: 'Segoe UI', sans-serif; }

/* ── Sidebar ────────────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1a1a2e 0%, #16213e 60%, #0f3460 100%);
}
[data-testid="stSidebar"] * { color: #e0e0e0 !important; }

/* ── Metric cards ───────────────────────────────────────────── */
[data-testid="stMetric"] {
    background: #f7f9fc;
    border-radius: 12px;
    padding: 16px;
    border-left: 4px solid #4f8ef7;
    box-shadow: 0 2px 8px rgba(0,0,0,0.07);
}

/* ── Primary button ─────────────────────────────────────────── */
.stButton > button {
    background: linear-gradient(135deg, #4f8ef7, #764ba2);
    color: white;
    border: none;
    border-radius: 8px;
    padding: 0.55rem 2rem;
    font-size: 1rem;
    font-weight: 600;
    transition: transform .15s, box-shadow .15s;
}
.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(79,142,247,.45);
}

/* ── Score gauge card ───────────────────────────────────────── */
.score-card {
    text-align: center;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    border-radius: 20px;
    padding: 2rem 1rem;
    box-shadow: 0 8px 32px rgba(102,126,234,.4);
}
.score-number { font-size: 4rem; font-weight: 800; line-height: 1; }
.score-label  { font-size: 1.3rem; margin-top: .4rem; opacity: .9; }
.score-cat    { font-size: 1.6rem; font-weight: 700; margin-top: .6rem; }

/* ── Section headers ────────────────────────────────────────── */
.section-header {
    font-size: 1.6rem;
    font-weight: 700;
    color: #1a1a2e;
    border-bottom: 3px solid #4f8ef7;
    padding-bottom: 6px;
    margin-bottom: 1.2rem;
}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_resource
def get_bundle():
    if not os.path.exists("models/best_model.pkl"):
        st.error("⚠️ Model not found. Run `python train_model.py` first.")
        st.stop()
    return load_bundle()


@st.cache_data
def get_dataset():
    if os.path.exists("data/dataset.csv"):
        return pd.read_csv("data/dataset.csv")
    return None


def make_gauge(score: float) -> go.Figure:
    """Plotly gauge chart for predicted score."""
    colour = ("#e74c3c" if score < 50 else
              "#f39c12" if score < 70 else
              "#2ecc71" if score < 85 else "#1abc9c")
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        number={"suffix": " / 100", "font": {"size": 36}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1},
            "bar":  {"color": colour, "thickness": 0.3},
            "steps": [
                {"range": [0,  50], "color": "#fdecea"},
                {"range": [50, 70], "color": "#fef9e7"},
                {"range": [70, 85], "color": "#eafaf1"},
                {"range": [85,100], "color": "#d5f5e3"},
            ],
            "threshold": {"line": {"color": colour, "width": 4},
                          "thickness": 0.8, "value": score},
        },
        title={"text": "Predicted Score", "font": {"size": 20}},
    ))
    fig.update_layout(height=280, margin=dict(t=60, b=10, l=20, r=20))
    return fig


def generate_pdf(result: dict, student_name: str = "Student") -> bytes:
    """Build a PDF report and return bytes."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter,
                            leftMargin=inch, rightMargin=inch,
                            topMargin=inch, bottomMargin=inch)

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("Title2", parent=styles["Title"],
                                 fontSize=20, textColor=colors.HexColor("#4f8ef7"),
                                 spaceAfter=6)
    h2_style = ParagraphStyle("H2", parent=styles["Heading2"],
                               fontSize=13, textColor=colors.HexColor("#1a1a2e"),
                               spaceBefore=14, spaceAfter=4)
    body = styles["BodyText"]

    cat_colour = {
        "Excellent": "#1abc9c", "Good": "#2ecc71",
        "Average": "#f39c12", "Needs Improvement": "#e74c3c"
    }.get(result["category"], "#4f8ef7")

    story = [
        Paragraph("🎓 Student Performance Report", title_style),
        Paragraph(f"Generated: {datetime.datetime.now().strftime('%d %b %Y, %H:%M')}", body),
        Spacer(1, 0.15 * inch),
        HRFlowable(width="100%", thickness=1, color=colors.HexColor("#4f8ef7")),
        Spacer(1, 0.15 * inch),

        Paragraph("Student Details", h2_style),
        Paragraph(f"<b>Name:</b> {student_name}", body),
        Spacer(1, 0.2 * inch),

        Paragraph("Input Metrics", h2_style),
    ]

    # Input table
    inp_data = [["Feature", "Value"]] + \
               [[k, str(v)] for k, v in result["input"].items()]
    inp_table = Table(inp_data, colWidths=[3.5 * inch, 3 * inch])
    inp_table.setStyle(TableStyle([
        ("BACKGROUND",  (0, 0), (-1, 0),  colors.HexColor("#4f8ef7")),
        ("TEXTCOLOR",   (0, 0), (-1, 0),  colors.white),
        ("FONTNAME",    (0, 0), (-1, 0),  "Helvetica-Bold"),
        ("FONTSIZE",    (0, 0), (-1, 0),  11),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.HexColor("#f7f9fc"), colors.white]),
        ("GRID",        (0, 0), (-1, -1),  0.5, colors.HexColor("#cccccc")),
        ("PADDING",     (0, 0), (-1, -1),  6),
    ]))
    story += [inp_table, Spacer(1, 0.25 * inch)]

    # Prediction result
    story += [
        Paragraph("Prediction Result", h2_style),
        Paragraph(
            f"<b>Predicted Final Exam Score :</b> "
            f"<font color='{cat_colour}'><b>{result['score']} / 100</b></font>", body),
        Paragraph(
            f"<b>Performance Category :</b> "
            f"<font color='{cat_colour}'><b>{result['emoji']}  {result['category']}</b></font>",
            body),
        Spacer(1, 0.15 * inch),
        HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#cccccc")),
        Spacer(1, 0.1 * inch),
        Paragraph("<i>This report was generated by the Student Performance "
                  "Prediction System.</i>", body),
    ]

    doc.build(story)
    return buf.getvalue()


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("## 🎓 Student Performance\nPrediction System")
    st.divider()
    page = st.radio(
        "Navigate",
        ["🏠 Home Dashboard", "🔮 Predict Score",
         "📊 EDA Explorer",   "🤖 Model Insights",
         "📄 Documentation"],
        label_visibility="collapsed",
    )
    st.divider()
    bundle = get_bundle()
    st.markdown(f"**Best Model:** {bundle['best_model_name']}")
    st.markdown(f"**R² Score:** {bundle['metrics']['R²']}")
    st.markdown(f"**RMSE:** {bundle['metrics']['RMSE']}")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — HOME DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════

if page == "🏠 Home Dashboard":
    st.markdown('<div class="section-header">🏠 Home Dashboard</div>',
                unsafe_allow_html=True)

    df = get_dataset()

    # KPI row
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("📚 Total Students", f"{len(df):,}" if df is not None else "—")
    c2.metric("🏆 Best Model",  bundle["best_model_name"])
    c3.metric("📈 R² Score",    bundle["metrics"]["R²"])
    c4.metric("📉 RMSE",        bundle["metrics"]["RMSE"])

    st.divider()

    if df is not None:
        col_l, col_r = st.columns(2)

        with col_l:
            st.subheader("Score Distribution")
            fig = px.histogram(df, x="Final_Exam_Score", nbins=30,
                               color_discrete_sequence=["#4f8ef7"],
                               labels={"Final_Exam_Score": "Final Exam Score"},
                               title="Distribution of Final Exam Scores")
            fig.update_layout(showlegend=False, height=320)
            st.plotly_chart(fig, use_container_width=True)

        with col_r:
            st.subheader("Performance Categories")
            bins   = [0, 50, 70, 85, 100]
            labels = ["Needs Improvement", "Average", "Good", "Excellent"]
            df["Category"] = pd.cut(df["Final_Exam_Score"], bins=bins,
                                    labels=labels, include_lowest=True)
            cat_counts = df["Category"].value_counts().reset_index()
            cat_counts.columns = ["Category", "Count"]
            fig2 = px.pie(cat_counts, names="Category", values="Count",
                          color_discrete_map={
                              "Excellent": "#1abc9c", "Good": "#2ecc71",
                              "Average": "#f39c12", "Needs Improvement": "#e74c3c"},
                          title="Student Category Breakdown")
            fig2.update_layout(height=320)
            st.plotly_chart(fig2, use_container_width=True)

        st.subheader("All Models Performance")
        res = bundle["all_results"]
        fig3 = px.bar(res, x="Model", y=["MAE", "RMSE"],
                      barmode="group", color_discrete_sequence=["#4f8ef7","#764ba2"],
                      title="MAE vs RMSE Across Models")
        st.plotly_chart(fig3, use_container_width=True)
    else:
        st.info("Run `python train_model.py` to generate the dataset and train models.")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — PREDICT SCORE
# ══════════════════════════════════════════════════════════════════════════════

elif page == "🔮 Predict Score":
    st.markdown('<div class="section-header">🔮 Predict Student Score</div>',
                unsafe_allow_html=True)

    with st.form("prediction_form"):
        student_name = st.text_input("Student Name (optional)", placeholder="e.g. Harini S")
        st.markdown("#### Academic & Behavioural Inputs")

        c1, c2, c3 = st.columns(3)
        attendance    = c1.slider("Attendance %",            30, 100, 75)
        study_hours   = c2.slider("Study Hours / Week",       1,  40, 15)
        assignment    = c3.slider("Assignment Completion %",  20, 100, 70)

        c4, c5, c6 = st.columns(3)
        prev_marks    = c4.slider("Previous Semester Marks", 30, 100, 65)
        participation = c5.slider("Participation Score",      1,  10,  5)
        extra         = c6.selectbox("Extracurricular Activities", ["Yes", "No"])

        submitted = st.form_submit_button("🔮 Predict", use_container_width=True)

    if submitted:
        result = predict(attendance, study_hours, assignment,
                         prev_marks, participation, extra, bundle)

        col_gauge, col_card = st.columns([1.2, 1])

        with col_gauge:
            st.plotly_chart(make_gauge(result["score"]), use_container_width=True)

        with col_card:
            st.markdown(f"""
            <div class="score-card">
              <div class="score-number">{result['score']}</div>
              <div class="score-label">/ 100</div>
              <div class="score-cat">{result['emoji']} {result['category']}</div>
            </div>
            """, unsafe_allow_html=True)

        st.divider()

        # Radar chart of inputs
        categories = ["Attendance", "Study Hours", "Assignment",
                      "Prev Marks", "Participation"]
        values_raw = [attendance, study_hours * 2.5,    # scale to 100
                      assignment, prev_marks, participation * 10]
        fig_r = go.Figure(go.Scatterpolar(
            r=values_raw + [values_raw[0]],
            theta=categories + [categories[0]],
            fill="toself", fillcolor="rgba(79,142,247,0.25)",
            line_color="#4f8ef7",
        ))
        fig_r.update_layout(
            polar=dict(radialaxis=dict(range=[0, 100])),
            title="Student Profile Radar", height=360,
        )
        st.plotly_chart(fig_r, use_container_width=True)

        # PDF download
        pdf_bytes = generate_pdf(result, student_name or "Student")
        st.download_button(
            label="📄 Download PDF Report",
            data=pdf_bytes,
            file_name=f"prediction_report_{datetime.date.today()}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — EDA EXPLORER
# ══════════════════════════════════════════════════════════════════════════════

elif page == "📊 EDA Explorer":
    st.markdown('<div class="section-header">📊 Exploratory Data Analysis</div>',
                unsafe_allow_html=True)

    df = get_dataset()
    if df is None:
        st.error("Dataset not found. Run `python train_model.py` first.")
        st.stop()

    tab1, tab2, tab3, tab4 = st.tabs(
        ["📈 Overview", "🔥 Correlations", "📦 Distributions", "🔀 Scatter"])

    with tab1:
        c1, c2 = st.columns(2)
        c1.metric("Rows", len(df))
        c2.metric("Columns", df.shape[1])
        st.dataframe(df.describe().round(2), use_container_width=True)

    with tab2:
        num_df = df.select_dtypes(include="number")
        fig, ax = plt.subplots(figsize=(9, 6))
        mask = np.triu(np.ones_like(num_df.corr(), dtype=bool))
        sns.heatmap(num_df.corr(), annot=True, fmt=".2f", cmap="coolwarm",
                    mask=mask, linewidths=0.5, ax=ax)
        ax.set_title("Correlation Heatmap", fontsize=13, fontweight="bold")
        st.pyplot(fig, use_container_width=True)

    with tab3:
        feature = st.selectbox("Select Feature", [c for c in df.columns
                                if c not in ("Student_ID", "Extracurricular_Activities")])
        fig2 = px.histogram(df, x=feature, nbins=30,
                            color_discrete_sequence=["#764ba2"],
                            marginal="box")
        st.plotly_chart(fig2, use_container_width=True)

    with tab4:
        x_col = st.selectbox("X-axis", ["Attendance_Percentage",
                                         "Study_Hours_Per_Week",
                                         "Assignment_Completion_Rate",
                                         "Previous_Semester_Marks"])
        fig3 = px.scatter(df, x=x_col, y="Final_Exam_Score",
                          color="Extracurricular_Activities",
                          opacity=0.6, trendline="ols",
                          title=f"{x_col} vs Final Exam Score")
        st.plotly_chart(fig3, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — MODEL INSIGHTS
# ══════════════════════════════════════════════════════════════════════════════

elif page == "🤖 Model Insights":
    st.markdown('<div class="section-header">🤖 Model Insights</div>',
                unsafe_allow_html=True)

    results_df = bundle["all_results"]

    st.subheader("Model Comparison Table")
    st.dataframe(results_df.style.highlight_max(subset=["R²", "CV-R²"], color="#d5f5e3")
                               .highlight_min(subset=["MAE", "RMSE"],  color="#d5f5e3"),
                 use_container_width=True)

    st.divider()
    col_a, col_b = st.columns(2)

    with col_a:
        fig_r2 = px.bar(results_df, x="Model", y="R²",
                        color="R²", color_continuous_scale="Blues",
                        title="R² Score by Model")
        st.plotly_chart(fig_r2, use_container_width=True)

    with col_b:
        fig_rmse = px.bar(results_df, x="Model", y="RMSE",
                          color="RMSE", color_continuous_scale="Reds",
                          title="RMSE by Model (lower is better)")
        st.plotly_chart(fig_rmse, use_container_width=True)

    # Feature importance image (if generated)
    img_path = "reports/plots/09_feature_importance.png"
    if os.path.exists(img_path):
        st.divider()
        st.subheader("Feature Importance")
        st.image(img_path, use_column_width=True)
    else:
        st.info("Run `python train_model.py` to generate feature importance charts.")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 5 — DOCUMENTATION
# ══════════════════════════════════════════════════════════════════════════════

elif page == "📄 Documentation":
    st.markdown('<div class="section-header">📄 Documentation</div>',
                unsafe_allow_html=True)

    with st.expander("📝 Project Abstract", expanded=True):
        st.markdown("""
The **Student Performance Prediction System** is a complete end-to-end machine learning
application that predicts a student's final exam score using six key academic and
behavioural indicators. Built with **Python, Scikit-Learn, and Streamlit**, it covers the
entire ML lifecycle — from synthetic data generation and preprocessing, through model
training and evaluation, to an interactive web application with real-time predictions
and downloadable PDF reports.
        """)

    with st.expander("❓ Problem Statement"):
        st.markdown("""
Educational institutions often identify at-risk students **too late** to intervene effectively.
This system provides an early-warning tool that, given a student's current academic metrics,
predicts their likely final exam performance and categorises them into actionable tiers
(**Excellent / Good / Average / Needs Improvement**), enabling timely support.
        """)

    with st.expander("🏗️ System Architecture"):
        st.code("""
generate_dataset.py  ──►  data/dataset.csv (1200 records)
                                 │
                          train_model.py
                            ├── Preprocessing
                            │     • Median imputation
                            │     • IQR outlier removal
                            │     • Label encoding
                            │     • StandardScaler
                            │     • 80/20 split
                            ├── EDA  (8 charts → reports/plots/)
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
        """, language="text")

    with st.expander("🛠️ Technology Stack"):
        st.table(pd.DataFrame({
            "Component"   : ["Language","Data Wrangling","Machine Learning",
                             "Visualisation","Web App","PDF Generation","Serialisation"],
            "Technology"  : ["Python 3.12","Pandas, NumPy","Scikit-Learn",
                             "Matplotlib, Seaborn, Plotly","Streamlit","ReportLab","Pickle / Joblib"],
        }))

    with st.expander("📋 Features & Dataset"):
        st.table(pd.DataFrame({
            "Feature": ["Attendance_Percentage","Study_Hours_Per_Week",
                        "Assignment_Completion_Rate","Previous_Semester_Marks",
                        "Participation_Score","Extracurricular_Activities"],
            "Type"   : ["Float","Float","Float","Float","Float","Categorical"],
            "Range"  : ["30–100","1–40","20–100","30–100","1–10","Yes / No"],
        }))

    with st.expander("🚀 Future Enhancements"):
        st.markdown("""
- **SHAP explainability** for per-prediction feature attribution
- Real student data integration via **LMS API** (Moodle / Canvas)
- Deep learning model (**MLP / LSTM**)
- Student alert notification system (email / SMS)
- **Docker** containerisation + cloud deployment (AWS / GCP)
- Subject-wise grade prediction (multi-output regression)
- **Mobile app** (React Native + FastAPI backend)
        """)

    with st.expander("💼 Resume Description"):
        st.code("""
Student Performance Prediction System | Python · Scikit-Learn · Streamlit

• Developed an end-to-end ML application predicting student final exam scores
  from 6 behavioural and academic features across 1,200 synthetic records.
• Implemented preprocessing pipeline (imputation, IQR outlier removal,
  StandardScaler), trained 4 regression models with GridSearchCV + 5-fold CV,
  and deployed an interactive Streamlit dashboard with real-time prediction,
  gauge charts, PDF report download, and performance categorisation.
• Best model: Linear Regression (R² ≈ 0.56, RMSE ≈ 7.0).
        """, language="text")
