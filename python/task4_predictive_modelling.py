import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve
)

# ============================================================
# COURSEWORK TWO - TASK 4
# PREDICTIVE MODELLING
#
# Topic:
# Climate Risks and Agricultural Crop Yields in Uganda
# ============================================================

print("=" * 75)
print("COURSEWORK TWO - TASK 4")
print("PREDICTIVE MODELLING")
print("Climate Risks and Agricultural Crop Yields in Uganda")
print("=" * 75)

# ============================================================
# 1. PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR
    / "data"
    / "datacleaned"
    / "uganda_climate_crop_yields_cleaned.csv"
)

CHART_DIR = BASE_DIR / "charts" / "task4"
RESULT_DIR = BASE_DIR / "analysis_results"
MODEL_DIR = BASE_DIR / "models"

CHART_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.20

# ============================================================
# 2. LOAD DATA
# ============================================================

df = pd.read_csv(INPUT_FILE)

print("\nDataset loaded successfully.")
print(f"Records: {len(df):,}")
print(f"Variables: {len(df.columns)}")

print("\nAvailable variables:")
for column in df.columns:
    print(f" - {column}")

# ============================================================
# 3. REGRESSION
# Predict Crop Yield
# ============================================================

print("\n")
print("=" * 75)
print("REGRESSION MODELLING")
print("=" * 75)

TARGET_REGRESSION = "Crop_Yield_Tonnes_Per_Ha"

# ------------------------------------------------------------
# Features
#
# IMPORTANT:
# Crop yield is excluded from predictors.
# Climate_Risk_Category is excluded because it is derived from
# Climate_Risk_Score and may create leakage/redundancy.
# ------------------------------------------------------------

regression_features = [
    "Annual_Rainfall_mm",
    "Average_Temperature_C",
    "Drought_Frequency",
    "Flood_Frequency",
    "Extreme_Weather_Index",
    "Soil_Fertility_Index",
    "Fertilizer_Use_Index",
    "Farm_Size_Ha",
    "Climate_Risk_Score",
    "Total_Extreme_Events"
]

X_reg = df[regression_features]
y_reg = df[TARGET_REGRESSION]

X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
    X_reg,
    y_reg,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE
)

print("\nTraining records:", len(X_train_reg))
print("Testing records:", len(X_test_reg))

# ============================================================
# 4. REGRESSION MODELS
# ============================================================

regression_models = {
    "Linear Regression": LinearRegression(),

    "Random Forest Regression": RandomForestRegressor(
        n_estimators=200,
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),

    "Gradient Boosting Regression": GradientBoostingRegressor(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=3,
        random_state=RANDOM_STATE
    )
}

regression_results = []
trained_regression_models = {}

for model_name, model in regression_models.items():

    print(f"\nTraining {model_name}...")

    model.fit(X_train_reg, y_train_reg)

    predictions = model.predict(X_test_reg)

    mae = mean_absolute_error(
        y_test_reg,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test_reg,
            predictions
        )
    )

    r2 = r2_score(
        y_test_reg,
        predictions
    )

    regression_results.append({
        "Model": model_name,
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "R_squared": round(r2, 4)
    })

    trained_regression_models[model_name] = model

    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R-squared: {r2:.4f}")

# ============================================================
# 5. REGRESSION RESULTS
# ============================================================

regression_results_df = pd.DataFrame(
    regression_results
)

regression_results_df = regression_results_df.sort_values(
    "RMSE"
)

print("\n")
print("REGRESSION MODEL COMPARISON")
print("-" * 75)
print(regression_results_df.to_string(index=False))

regression_results_df.to_csv(
    RESULT_DIR / "task4_regression_results.csv",
    index=False
)

best_regression_name = regression_results_df.iloc[0]["Model"]

best_regression_model = trained_regression_models[
    best_regression_name
]

print("\nBest regression model:")
print(best_regression_name)

# Save model
joblib.dump(
    best_regression_model,
    MODEL_DIR / "best_regression_model.joblib"
)

# ============================================================
# 6. ACTUAL VS PREDICTED
# ============================================================

best_regression_predictions = best_regression_model.predict(
    X_test_reg
)

plt.figure(figsize=(9, 7))

plt.scatter(
    y_test_reg,
    best_regression_predictions,
    alpha=0.6
)

minimum = min(
    y_test_reg.min(),
    best_regression_predictions.min()
)

maximum = max(
    y_test_reg.max(),
    best_regression_predictions.max()
)

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--"
)

plt.xlabel("Actual Crop Yield (Tonnes per Hectare)")
plt.ylabel("Predicted Crop Yield (Tonnes per Hectare)")

plt.title(
    f"Actual vs Predicted Crop Yield\n"
    f"{best_regression_name}"
)

plt.tight_layout()

plt.savefig(
    CHART_DIR / "01_actual_vs_predicted_yield.png",
    dpi=300
)

plt.close()

# ============================================================
# 7. REGRESSION FEATURE IMPORTANCE
# ============================================================

if hasattr(best_regression_model, "feature_importances_"):

    importance = pd.DataFrame({
        "Feature": regression_features,
        "Importance": best_regression_model.feature_importances_
    }).sort_values(
        "Importance",
        ascending=False
    )

    importance.to_csv(
        RESULT_DIR / "regression_feature_importance.csv",
        index=False
    )

    plt.figure(figsize=(10, 7))

    sns.barplot(
        data=importance,
        x="Importance",
        y="Feature"
    )

    plt.title(
        f"Feature Importance - {best_regression_name}"
    )

    plt.tight_layout()

    plt.savefig(
        CHART_DIR / "02_regression_feature_importance.png",
        dpi=300
    )

    plt.close()

# ============================================================
# 8. CLASSIFICATION
#
# Predict HIGH climate risk.
#
# High = 1
# Low/Moderate = 0
#
# IMPORTANT:
# Climate_Risk_Category itself is NOT used as a predictor.
# ============================================================

print("\n")
print("=" * 75)
print("CLASSIFICATION MODELLING")
print("=" * 75)

df["High_Climate_Risk"] = (
    df["Climate_Risk_Category"]
    .eq("High")
    .astype(int)
)

print("\nTarget distribution:")

print(
    df["High_Climate_Risk"]
    .value_counts()
    .rename(
        index={
            0: "Not High Risk",
            1: "High Risk"
        }
    )
)

# ------------------------------------------------------------
# Classification features
# ------------------------------------------------------------

classification_features = [
    "Annual_Rainfall_mm",
    "Average_Temperature_C",
    "Drought_Frequency",
    "Flood_Frequency",
    "Extreme_Weather_Index",
    "Soil_Fertility_Index",
    "Fertilizer_Use_Index",
    "Farm_Size_Ha",
    "Climate_Risk_Score",
    "Total_Extreme_Events"
]

X_cls = df[classification_features]

y_cls = df["High_Climate_Risk"]

X_train_cls, X_test_cls, y_train_cls, y_test_cls = train_test_split(
    X_cls,
    y_cls,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y_cls
)

print("\nClassification training records:", len(X_train_cls))
print("Classification testing records:", len(X_test_cls))

# ============================================================
# 9. CLASSIFICATION MODELS
# ============================================================

classification_models = {

    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=RANDOM_STATE
    ),

    "Random Forest Classification": RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),

    "Gradient Boosting Classification": GradientBoostingClassifier(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=3,
        random_state=RANDOM_STATE
    )
}

classification_results = []
trained_classification_models = {}

for model_name, model in classification_models.items():

    print(f"\nTraining {model_name}...")

    model.fit(
        X_train_cls,
        y_train_cls
    )

    predictions = model.predict(
        X_test_cls
    )

    probabilities = model.predict_proba(
        X_test_cls
    )[:, 1]

    accuracy = accuracy_score(
        y_test_cls,
        predictions
    )

    precision = precision_score(
        y_test_cls,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test_cls,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test_cls,
        predictions,
        zero_division=0
    )

    roc_auc = roc_auc_score(
        y_test_cls,
        probabilities
    )

    classification_results.append({
        "Model": model_name,
        "Accuracy": round(accuracy, 4),
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1_Score": round(f1, 4),
        "ROC_AUC": round(roc_auc, 4)
    })

    trained_classification_models[
        model_name
    ] = model

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-score: {f1:.4f}")
    print(f"ROC-AUC: {roc_auc:.4f}")

# ============================================================
# 10. CLASSIFICATION COMPARISON
# ============================================================

classification_results_df = pd.DataFrame(
    classification_results
)

classification_results_df = classification_results_df.sort_values(
    "ROC_AUC",
    ascending=False
)

print("\n")
print("CLASSIFICATION MODEL COMPARISON")
print("-" * 75)

print(
    classification_results_df.to_string(
        index=False
    )
)

classification_results_df.to_csv(
    RESULT_DIR / "task4_classification_results.csv",
    index=False
)

best_classification_name = (
    classification_results_df.iloc[0]["Model"]
)

best_classification_model = (
    trained_classification_models[
        best_classification_name
    ]
)

print("\nBest classification model:")
print(best_classification_name)

joblib.dump(
    best_classification_model,
    MODEL_DIR / "best_classification_model.joblib"
)

# ============================================================
# 11. CONFUSION MATRIX
# ============================================================

best_cls_predictions = best_classification_model.predict(
    X_test_cls
)

cm = confusion_matrix(
    y_test_cls,
    best_cls_predictions
)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=[
        "Not High Risk",
        "High Risk"
    ],
    yticklabels=[
        "Not High Risk",
        "High Risk"
    ]
)

plt.title(
    f"Confusion Matrix - {best_classification_name}"
)

plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.tight_layout()

plt.savefig(
    CHART_DIR / "03_confusion_matrix.png",
    dpi=300
)

plt.close()

# ============================================================
# 12. ROC CURVES
# ============================================================

plt.figure(figsize=(9, 7))

for model_name, model in trained_classification_models.items():

    probabilities = model.predict_proba(
        X_test_cls
    )[:, 1]

    fpr, tpr, _ = roc_curve(
        y_test_cls,
        probabilities
    )

    auc = roc_auc_score(
        y_test_cls,
        probabilities
    )

    plt.plot(
        fpr,
        tpr,
        label=f"{model_name} (AUC={auc:.3f})"
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.title(
    "ROC Curves - Climate Risk Classification"
)

plt.legend()

plt.tight_layout()

plt.savefig(
    CHART_DIR / "04_roc_curves.png",
    dpi=300
)

plt.close()

# ============================================================
# 13. CLASSIFICATION FEATURE IMPORTANCE
# ============================================================

if hasattr(
    best_classification_model,
    "feature_importances_"
):

    importance = pd.DataFrame({
        "Feature": classification_features,
        "Importance":
            best_classification_model.feature_importances_
    }).sort_values(
        "Importance",
        ascending=False
    )

elif hasattr(
    best_classification_model,
    "coef_"
):

    importance = pd.DataFrame({
        "Feature": classification_features,
        "Importance":
            np.abs(
                best_classification_model.coef_[0]
            )
    }).sort_values(
        "Importance",
        ascending=False
    )

else:

    importance = pd.DataFrame()

if not importance.empty:

    importance.to_csv(
        RESULT_DIR / "classification_feature_importance.csv",
        index=False
    )

    plt.figure(figsize=(10, 7))

    sns.barplot(
        data=importance,
        x="Importance",
        y="Feature"
    )

    plt.title(
        f"Feature Importance - {best_classification_name}"
    )

    plt.tight_layout()

    plt.savefig(
        CHART_DIR / "05_classification_feature_importance.png",
        dpi=300
    )

    plt.close()

# ============================================================
# 14. CLASSIFICATION REPORT
# ============================================================

classification_report_text = classification_report(
    y_test_cls,
    best_cls_predictions,
    target_names=[
        "Not High Risk",
        "High Risk"
    ],
    zero_division=0
)

with open(
    RESULT_DIR / "classification_report.txt",
    "w",
    encoding="utf-8"
) as f:

    f.write(
        classification_report_text
    )

# ============================================================
# 15. FINAL SUMMARY
# ============================================================

best_regression_row = (
    regression_results_df.iloc[0]
)

best_classification_row = (
    classification_results_df.iloc[0]
)

summary_path = (
    RESULT_DIR
    / "task4_predictive_modelling_summary.txt"
)

with open(
    summary_path,
    "w",
    encoding="utf-8"
) as f:

    f.write(
        "COURSEWORK TWO - TASK 4\n"
    )

    f.write(
        "PREDICTIVE MODELLING\n"
    )

    f.write(
        "Climate Risks and Agricultural Crop Yields in Uganda\n"
    )

    f.write("=" * 75 + "\n\n")

    f.write(
        "EXPERIMENT SETTINGS\n"
    )

    f.write(
        f"Random state: {RANDOM_STATE}\n"
    )

    f.write(
        f"Test proportion: {TEST_SIZE:.0%}\n\n"
    )

    f.write(
        "REGRESSION\n"
    )

    f.write("-" * 40 + "\n")

    f.write(
        f"Best model: {best_regression_row['Model']}\n"
    )

    f.write(
        f"MAE: {best_regression_row['MAE']:.4f}\n"
    )

    f.write(
        f"RMSE: {best_regression_row['RMSE']:.4f}\n"
    )

    f.write(
        f"R-squared: "
        f"{best_regression_row['R_squared']:.4f}\n\n"
    )

    f.write(
        "CLASSIFICATION\n"
    )

    f.write("-" * 40 + "\n")

    f.write(
        f"Best model: "
        f"{best_classification_row['Model']}\n"
    )

    f.write(
        f"Accuracy: "
        f"{best_classification_row['Accuracy']:.4f}\n"
    )

    f.write(
        f"Precision: "
        f"{best_classification_row['Precision']:.4f}\n"
    )

    f.write(
        f"Recall: "
        f"{best_classification_row['Recall']:.4f}\n"
    )

    f.write(
        f"F1-score: "
        f"{best_classification_row['F1_Score']:.4f}\n"
    )

    f.write(
        f"ROC-AUC: "
        f"{best_classification_row['ROC_AUC']:.4f}\n\n"
    )

    f.write(
        "METHODOLOGICAL NOTES\n"
    )

    f.write("-" * 40 + "\n")

    f.write(
        "Climate_Risk_Category was excluded from classification "
        "predictors because it is the target used to create "
        "High_Climate_Risk.\n"
    )

    f.write(
        "Crop_Yield_Tonnes_Per_Ha was excluded from classification "
        "predictors because it is the target of the regression model "
        "and should not be used to predict climate risk.\n"
    )

print("\n")
print("=" * 75)
print("TASK 4 COMPLETED SUCCESSFULLY")
print("=" * 75)

print("\nBest regression model:")
print(best_regression_name)

print(
    f"RMSE: "
    f"{best_regression_row['RMSE']:.4f}"
)

print(
    f"R-squared: "
    f"{best_regression_row['R_squared']:.4f}"
)

print("\nBest classification model:")
print(best_classification_name)

print(
    f"ROC-AUC: "
    f"{best_classification_row['ROC_AUC']:.4f}"
)

print(
    f"Recall: "
    f"{best_classification_row['Recall']:.4f}"
)

print("\nCharts saved to:")
print(CHART_DIR)

print("\nResults saved to:")
print(RESULT_DIR)

print("\nModels saved to:")
print(MODEL_DIR)