# ============================================================
# TELECOM CHURN PREDICTION
# A Comparative Machine Learning Study
# Author: Vasuki Nagesh, CMR University
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

# ML / Evaluation
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score, roc_auc_score, recall_score,
    precision_score, f1_score, roc_curve,
    confusion_matrix
)

from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from sklearn.inspection import permutation_importance
import xgboost as xgb
import os

# ------------------------------------------------------------
# OUTPUT DIRECTORIES
# ------------------------------------------------------------
os.makedirs("paper_outputs", exist_ok=True)
os.makedirs("paper_outputs/plots", exist_ok=True)

print("--- Execution Started: Telecom Churn Analysis ---")

# ------------------------------------------------------------
# 1. LOAD & PREPROCESS DATA
# ------------------------------------------------------------
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

df["Churn"] = (df["Churn"] == "Yes").astype(int)
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
).fillna(df["tenure"] * df["MonthlyCharges"])

df["tenure_group"] = pd.cut(
    df["tenure"],
    bins=[0, 12, 24, 48, 999],
    labels=["0-1Y", "1-2Y", "2-4Y", "4+Y"]
)

cat_cols = [
    "gender", "SeniorCitizen", "Partner", "Dependents",
    "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
    "tenure_group"
]

num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]

X = pd.get_dummies(df[cat_cols + num_cols], drop_first=True)
y = df["Churn"]

# ------------------------------------------------------------
# 2. TRAIN–TEST SPLIT
# ------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# ------------------------------------------------------------
# 3. MODEL PIPELINES (NO DATA LEAKAGE)
# ------------------------------------------------------------
models = {
    "Logistic Regression": {
        "pipe": ImbPipeline([
            ("smote", SMOTE(random_state=42)),
            ("scale", StandardScaler()),
            ("model", LogisticRegression(
                max_iter=1000, random_state=42
            ))
        ]),
        "params": {"model__C": [0.01, 0.1, 1, 10]}
    },
    "Random Forest": {
        "pipe": ImbPipeline([
            ("smote", SMOTE(random_state=42)),
            ("model", RandomForestClassifier(
                random_state=42, n_jobs=-1
            ))
        ]),
        "params": {
            "model__n_estimators": [100, 200],
            "model__max_depth": [5, 10]
        }
    },
    "XGBoost": {
        "pipe": ImbPipeline([
            ("smote", SMOTE(random_state=42)),
            ("scale", StandardScaler()),
            ("model", xgb.XGBClassifier(
                random_state=42,
                eval_metric="logloss"
            ))
        ]),
        "params": {
            "model__n_estimators": [100, 200],
            "model__max_depth": [3, 6],
            "model__learning_rate": [0.01, 0.1]
        }
    }
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# ------------------------------------------------------------
# 4. TRAINING & EVALUATION
# ------------------------------------------------------------
results = {}
roc_data = {}

print("Training models...")
for name, cfg in models.items():
    print(f" -> Tuning {name}...")
    grid = GridSearchCV(
        cfg["pipe"], cfg["params"],
        cv=cv, scoring="roc_auc", n_jobs=-1
    )
    grid.fit(X_train, y_train)

    y_prob = grid.predict_proba(X_test)[:, 1]
    y_pred = grid.predict(X_test)

    # Note: Using 'std_test_score' to avoid KeyError
    cv_std = grid.cv_results_['std_test_score'][grid.best_index_]

    results[name] = {
        "cv_auc_mean": round(grid.best_score_, 4),
        "cv_auc_std": round(cv_std, 4),
        "test_accuracy": round(accuracy_score(y_test, y_pred), 4),
        "test_roc_auc": round(roc_auc_score(y_test, y_prob), 4),
        "test_recall": round(recall_score(y_test, y_pred), 4),
        "test_precision": round(precision_score(y_test, y_pred), 4),
        "test_f1": round(f1_score(y_test, y_pred), 4)
    }

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_data[name] = (fpr, tpr, results[name]["test_roc_auc"])

# Dummy baseline
dummy = DummyClassifier(strategy="most_frequent")
dummy.fit(X_train, y_train)
results["Dummy Baseline"] = {
    "test_accuracy": round(
        accuracy_score(y_test, dummy.predict(X_test)), 4
    ),
    "test_roc_auc": 0.5,
    "test_recall": 0.0,
    "test_precision": 0.0,
    "test_f1": 0.0
}

# Save Table 1
results_df = pd.DataFrame(results).T
results_df.to_csv("paper_outputs/model_comparison_results.csv")
print("\nTable 1 saved to paper_outputs/model_comparison_results.csv")

# ------------------------------------------------------------
# 5. SELECT FINAL MODEL
# ------------------------------------------------------------
best_model_name = max(
    [m for m in models],
    key=lambda m: results[m]["test_roc_auc"]
)

best_cfg = models[best_model_name]
best_grid = GridSearchCV(
    best_cfg["pipe"], best_cfg["params"],
    cv=cv, scoring="roc_auc"
)
best_grid.fit(X_train, y_train)

print(f"Best model selected: {best_model_name}")

# ------------------------------------------------------------
# FIGURE 1 — ROC CURVES
# ------------------------------------------------------------
plt.figure(figsize=(7, 5))
for name, (fpr, tpr, auc) in roc_data.items():
    plt.plot(fpr, tpr, linewidth=2,
             label=f"{name} (AUC={auc:.3f})")

plt.plot([0, 1], [0, 1], "k--", alpha=0.6)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.tight_layout()
plt.savefig("paper_outputs/plots/fig1_roc_curves.png", dpi=300)
plt.close()

# ------------------------------------------------------------
# FIGURE 2 — CONFUSION MATRIX
# ------------------------------------------------------------
plt.figure(figsize=(5, 4))
cm = confusion_matrix(y_test, best_grid.predict(X_test))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.tight_layout()
plt.savefig("paper_outputs/plots/fig2_confusion_matrix.png", dpi=300)
plt.close()

# ------------------------------------------------------------
# FIGURE 3 — FEATURE IMPORTANCE
# ------------------------------------------------------------
print("Calculating feature importance...")
perm = permutation_importance(
    best_grid.best_estimator_,
    X_test,
    y_test,
    n_repeats=10,
    random_state=42,
    n_jobs=-1
)

feature_imp = pd.DataFrame({
    "feature": X.columns,
    "importance": perm.importances_mean
}).sort_values("importance", ascending=False).head(10)

feature_imp.to_csv(
    "paper_outputs/top_features.csv",
    index=False
)

plt.figure(figsize=(6, 5))
plt.barh(
    feature_imp.sort_values("importance")["feature"],
    feature_imp.sort_values("importance")["importance"],
    color="#2E86AB"
)
plt.xlabel("Permutation Importance")
plt.tight_layout()
plt.savefig("paper_outputs/plots/fig3_feature_importance.png", dpi=300)
plt.close()

# ------------------------------------------------------------
# 6. BUSINESS IMPACT (PROFIT CURVE)
# ------------------------------------------------------------
def calculate_profit_and_threshold(y_true, y_prob, cost=20, loss=100):
    data = pd.DataFrame({
        "y_true": y_true.values,
        "y_prob": y_prob
    }).sort_values("y_prob", ascending=False)

    thresholds = np.unique(data["y_prob"])
    profits = []

    for t in thresholds:
        y_pred = (data["y_prob"] >= t).astype(int)

        tp = np.sum((data["y_true"] == 1) & (y_pred == 1))
        fp = np.sum((data["y_true"] == 0) & (y_pred == 1))

        profit = (tp * loss) - ((tp + fp) * cost)
        profits.append(profit)

    best_idx = np.argmax(profits)
    return thresholds[best_idx], profits[best_idx], thresholds, profits

best_prob = best_grid.predict_proba(X_test)[:, 1]
best_threshold, max_profit, thresholds, profits = \
    calculate_profit_and_threshold(y_test, best_prob)
print(f"Optimal Threshold: {best_threshold:.3f}")
print(f"Projected Monthly Profit Uplift: ${max_profit:,.2f}")
y_opt_pred = (best_prob >= best_threshold).astype(int)
opt_metrics = {
    "accuracy": accuracy_score(y_test, y_opt_pred),
    "roc_auc": roc_auc_score(y_test, best_prob),  # unchanged
    "recall": recall_score(y_test, y_opt_pred),
    "precision": precision_score(y_test, y_opt_pred),
    "f1": f1_score(y_test, y_opt_pred)
}

print("\nMetrics at Optimal Threshold:")
for k, v in opt_metrics.items():
    print(f"{k}: {v:.4f}")
plt.figure(figsize=(5, 4))
cm_opt = confusion_matrix(y_test, y_opt_pred)
sns.heatmap(cm_opt, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix (Optimal Threshold)")
plt.tight_layout()
plt.savefig(
    "paper_outputs/plots/fig4_confusion_matrix_optimal_threshold.png",
    dpi=300
)
plt.close()
plt.figure(figsize=(6, 4))
plt.plot(thresholds, profits)
plt.xlabel("Decision Threshold")
plt.ylabel("Profit")
plt.title("Profit vs Decision Threshold")
plt.tight_layout()
plt.savefig("paper_outputs/plots/fig5_profit_curve.png", dpi=300)
plt.close()


print("-" * 30)
print(f"Projected Monthly Profit Uplift: ${max_profit:,.2f}")
print("-" * 30)
print("Execution Complete.")