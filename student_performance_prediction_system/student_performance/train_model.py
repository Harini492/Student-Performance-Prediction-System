"""
train_model.py
--------------
End-to-end ML pipeline:
  1. Generate / load dataset
  2. Preprocessing  (imputation → outlier removal → encoding → scaling → split)
  3. EDA            (8 charts saved to reports/plots/)
  4. Model training (GridSearchCV + 5-fold CV)
  5. Evaluation     (MAE / MSE / RMSE / R²)
  6. Save best model to models/best_model.pkl
"""

import os
import warnings
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns

from scipy import stats
from sklearn.model_selection     import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing       import StandardScaler, LabelEncoder
from sklearn.impute              import SimpleImputer
from sklearn.linear_model        import LinearRegression
from sklearn.tree                import DecisionTreeRegressor
from sklearn.ensemble            import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics             import mean_absolute_error, mean_squared_error, r2_score

from generate_dataset import generate_dataset

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
os.makedirs("data",          exist_ok=True)
os.makedirs("models",        exist_ok=True)
os.makedirs("reports/plots", exist_ok=True)

DATASET_PATH = "data/dataset.csv"
MODEL_PATH   = "models/best_model.pkl"
PLOT_DIR     = "reports/plots"

# ══════════════════════════════════════════════════════════════════════════════
# 1.  LOAD / GENERATE DATA
# ══════════════════════════════════════════════════════════════════════════════

def load_data() -> pd.DataFrame:
    if not os.path.exists(DATASET_PATH):
        print("📂  Dataset not found – generating …")
        df = generate_dataset()
        df.to_csv(DATASET_PATH, index=False)
    else:
        df = pd.read_csv(DATASET_PATH)
    print(f"✅  Loaded dataset: {df.shape[0]} rows × {df.shape[1]} cols")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 2.  PREPROCESSING
# ══════════════════════════════════════════════════════════════════════════════

def preprocess(df: pd.DataFrame):
    """
    Returns X_train, X_test, y_train, y_test, scaler, le, feature_names.
    Also persists the preprocessing artefacts inside the returned scaler dict.
    """
    df = df.copy()

    # Drop Student_ID (not a feature)
    df.drop(columns=["Student_ID"], inplace=True)

    # ── 2a. Impute missing values with column median ───────────────────────────
    num_cols = df.select_dtypes(include="number").columns.tolist()
    imputer  = SimpleImputer(strategy="median")
    df[num_cols] = imputer.fit_transform(df[num_cols])
    print(f"   Missing after imputation: {df.isnull().sum().sum()}")

    # ── 2b. IQR outlier removal (numeric features only, not target) ───────────
    feature_num = [c for c in num_cols if c != "Final_Exam_Score"]
    before = len(df)
    for col in feature_num:
        Q1, Q3 = df[col].quantile([0.25, 0.75])
        IQR     = Q3 - Q1
        df      = df[(df[col] >= Q1 - 1.5 * IQR) & (df[col] <= Q3 + 1.5 * IQR)]
    print(f"   Rows after outlier removal: {len(df)}  (removed {before - len(df)})")

    # ── 2c. Label-encode Extracurricular_Activities ───────────────────────────
    le = LabelEncoder()
    df["Extracurricular_Activities"] = le.fit_transform(df["Extracurricular_Activities"])

    # ── 2d. Features / Target split ───────────────────────────────────────────
    X = df.drop(columns=["Final_Exam_Score"])
    y = df["Final_Exam_Score"]
    feature_names = X.columns.tolist()

    # ── 2e. Train / Test split (80 / 20) ──────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    # ── 2f. StandardScaler (fit on train only) ────────────────────────────────
    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    print(f"   Train: {X_train.shape}  |  Test: {X_test.shape}")
    return X_train, X_test, y_train, y_test, scaler, le, imputer, feature_names


# ══════════════════════════════════════════════════════════════════════════════
# 3.  EXPLORATORY DATA ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════

def run_eda(df: pd.DataFrame):
    """Generate and save 8 EDA charts."""
    df_eda = df.drop(columns=["Student_ID"]).copy()
    le_tmp = LabelEncoder()
    df_eda["Extracurricular_Activities"] = le_tmp.fit_transform(df_eda["Extracurricular_Activities"])

    sns.set_theme(style="whitegrid", palette="muted")
    num_cols = df_eda.select_dtypes(include="number").columns.tolist()

    # Chart 1 – Correlation Heatmap
    plt.figure(figsize=(10, 7))
    mask = np.triu(np.ones_like(df_eda[num_cols].corr(), dtype=bool))
    sns.heatmap(df_eda[num_cols].corr(), annot=True, fmt=".2f",
                cmap="coolwarm", mask=mask, linewidths=0.5)
    plt.title("Correlation Heatmap", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/01_correlation_heatmap.png", dpi=150)
    plt.close()

    # Chart 2 – Distribution of Final Exam Score
    plt.figure(figsize=(8, 5))
    sns.histplot(df_eda["Final_Exam_Score"], kde=True, color="steelblue", bins=30)
    plt.title("Distribution of Final Exam Score", fontsize=13, fontweight="bold")
    plt.xlabel("Final Exam Score"); plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/02_score_distribution.png", dpi=150)
    plt.close()

    # Chart 3 – Histograms for all numeric features
    features = [c for c in num_cols if c != "Final_Exam_Score"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()
    for i, col in enumerate(features):
        sns.histplot(df_eda[col], kde=True, ax=axes[i], color="teal", bins=25)
        axes[i].set_title(col.replace("_", " "), fontsize=11)
    plt.suptitle("Feature Distributions", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/03_feature_histograms.png", dpi=150)
    plt.close()

    # Chart 4 – Box plots
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()
    for i, col in enumerate(features):
        sns.boxplot(y=df_eda[col], ax=axes[i], color="salmon")
        axes[i].set_title(col.replace("_", " "), fontsize=11)
    plt.suptitle("Box Plots (Outlier Detection)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/04_box_plots.png", dpi=150)
    plt.close()

    # Chart 5 – Scatter: Attendance vs Final Score
    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=df_eda, x="Attendance_Percentage",
                    y="Final_Exam_Score", alpha=0.5, color="purple")
    plt.title("Attendance % vs Final Exam Score", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/05_attendance_vs_score.png", dpi=150)
    plt.close()

    # Chart 6 – Scatter: Study Hours vs Final Score
    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=df_eda, x="Study_Hours_Per_Week",
                    y="Final_Exam_Score", alpha=0.5, color="darkorange")
    plt.title("Study Hours/Week vs Final Exam Score", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/06_studyhours_vs_score.png", dpi=150)
    plt.close()

    # Chart 7 – Box: Extracurricular vs Score
    plt.figure(figsize=(6, 5))
    orig = df.copy()
    sns.boxplot(data=orig, x="Extracurricular_Activities",
                y="Final_Exam_Score", palette="Set2")
    plt.title("Extracurricular Activities vs Final Score", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/07_extra_vs_score.png", dpi=150)
    plt.close()

    # Chart 8 – Pair plot (subset)
    subset = df_eda[["Attendance_Percentage", "Study_Hours_Per_Week",
                     "Previous_Semester_Marks", "Final_Exam_Score"]].dropna()
    pair = sns.pairplot(subset, diag_kind="kde", plot_kws={"alpha": 0.4})
    pair.fig.suptitle("Pair Plot – Key Features", y=1.02, fontsize=13, fontweight="bold")
    pair.fig.savefig(f"{PLOT_DIR}/08_pair_plot.png", dpi=120)
    plt.close("all")

    print(f"✅  EDA charts saved to {PLOT_DIR}/")


# ══════════════════════════════════════════════════════════════════════════════
# 4.  MODEL TRAINING WITH GRIDSEARCHCV
# ══════════════════════════════════════════════════════════════════════════════

def train_models(X_train, y_train):
    """Train four regressors with GridSearchCV + 5-fold CV."""

    models_params = {
        "Linear Regression": (
            LinearRegression(),
            {}
        ),
        "Decision Tree": (
            DecisionTreeRegressor(random_state=42),
            {"max_depth": [4, 6, 8, None], "min_samples_split": [2, 5, 10]}
        ),
        "Random Forest": (
            RandomForestRegressor(random_state=42),
            {"n_estimators": [100, 200], "max_depth": [6, 10, None],
             "min_samples_split": [2, 5]}
        ),
        "Gradient Boosting": (
            GradientBoostingRegressor(random_state=42),
            {"n_estimators": [100, 200], "learning_rate": [0.05, 0.1],
             "max_depth": [3, 5]}
        ),
    }

    trained = {}
    for name, (model, params) in models_params.items():
        print(f"\n   🔧  Training {name} …")
        if params:
            gs = GridSearchCV(model, params, cv=5,
                              scoring="r2", n_jobs=-1, verbose=0)
            gs.fit(X_train, y_train)
            best = gs.best_estimator_
            cv_score = gs.best_score_
            print(f"      Best params : {gs.best_params_}")
        else:
            best = model.fit(X_train, y_train)
            cv_scores = cross_val_score(best, X_train, y_train, cv=5, scoring="r2")
            cv_score  = cv_scores.mean()

        trained[name] = {"model": best, "cv_r2": round(cv_score, 4)}
        print(f"      CV R²        : {cv_score:.4f}")

    return trained


# ══════════════════════════════════════════════════════════════════════════════
# 5.  EVALUATION
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_models(trained: dict, X_test, y_test):
    """Compute MAE / MSE / RMSE / R² for each model; return results DataFrame."""
    results = []
    for name, info in trained.items():
        y_pred = info["model"].predict(X_test)
        mae    = mean_absolute_error(y_test, y_pred)
        mse    = mean_squared_error(y_test, y_pred)
        rmse   = np.sqrt(mse)
        r2     = r2_score(y_test, y_pred)
        results.append({
            "Model"  : name,
            "MAE"    : round(mae,  4),
            "MSE"    : round(mse,  4),
            "RMSE"   : round(rmse, 4),
            "R²"     : round(r2,   4),
            "CV-R²"  : info["cv_r2"],
        })
        print(f"   {name:<22} MAE={mae:.2f}  RMSE={rmse:.2f}  R²={r2:.4f}")

    results_df = pd.DataFrame(results)
    print("\n📊  Evaluation Summary:")
    print(results_df.to_string(index=False))
    return results_df


# ══════════════════════════════════════════════════════════════════════════════
# 6.  FEATURE IMPORTANCE
# ══════════════════════════════════════════════════════════════════════════════

def plot_feature_importance(trained: dict, feature_names: list):
    """Plot feature importances for tree-based models."""
    tree_models = {k: v for k, v in trained.items()
                   if k in ("Random Forest", "Gradient Boosting", "Decision Tree")}

    fig, axes = plt.subplots(1, len(tree_models), figsize=(6 * len(tree_models), 5))
    if len(tree_models) == 1:
        axes = [axes]

    for ax, (name, info) in zip(axes, tree_models.items()):
        importances = info["model"].feature_importances_
        idx = np.argsort(importances)[::-1]
        sns.barplot(x=importances[idx],
                    y=[feature_names[i] for i in idx],
                    ax=ax, palette="viridis")
        ax.set_title(f"Feature Importance\n{name}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Importance Score")

    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/09_feature_importance.png", dpi=150)
    plt.close()
    print(f"✅  Feature importance chart saved.")


# ══════════════════════════════════════════════════════════════════════════════
# 7.  SAVE BEST MODEL
# ══════════════════════════════════════════════════════════════════════════════

def save_best_model(trained: dict, results_df: pd.DataFrame,
                    scaler, le, imputer, feature_names: list):
    """Pick model with highest R², bundle artefacts, save with pickle."""
    best_row  = results_df.loc[results_df["R²"].idxmax()]
    best_name = best_row["Model"]
    best_model= trained[best_name]["model"]

    bundle = {
        "model"        : best_model,
        "scaler"       : scaler,
        "label_encoder": le,
        "imputer"      : imputer,
        "feature_names": feature_names,
        "best_model_name": best_name,
        "metrics"      : best_row.to_dict(),
        "all_results"  : results_df,
    }

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(bundle, f)

    print(f"\n🏆  Best model : {best_name}  (R² = {best_row['R²']})")
    print(f"💾  Saved      → {MODEL_PATH}")
    return best_name, best_model


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("  Student Performance Prediction System — Training Pipeline")
    print("=" * 60)

    # 1. Data
    df = load_data()
    print(f"\n📋  Dataset Info:\n{df.dtypes}\n")
    print(df.describe().round(2))

    # 2. EDA
    print("\n── EDA ───────────────────────────────────────────────────")
    run_eda(df)

    # 3. Preprocess
    print("\n── Preprocessing ─────────────────────────────────────────")
    X_train, X_test, y_train, y_test, scaler, le, imputer, feature_names = preprocess(df)

    # 4. Train
    print("\n── Model Training ────────────────────────────────────────")
    trained = train_models(X_train, y_train)

    # 5. Evaluate
    print("\n── Evaluation ────────────────────────────────────────────")
    results_df = evaluate_models(trained, X_test, y_test)

    # 6. Feature Importance
    print("\n── Feature Importance ────────────────────────────────────")
    plot_feature_importance(trained, feature_names)

    # 7. Save
    print("\n── Saving Best Model ─────────────────────────────────────")
    save_best_model(trained, results_df, scaler, le, imputer, feature_names)

    print("\n✅  Pipeline complete!")
