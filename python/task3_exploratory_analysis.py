import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ============================================================
# COURSEWORK TWO - TASK 3
# EXPLORATORY DATA ANALYSIS
# Climate Risks and Agricultural Crop Yields in Uganda
# ============================================================

print("=" * 70)
print("COURSEWORK TWO - TASK 3")
print("EXPLORATORY DATA ANALYSIS")
print("=" * 70)

# ------------------------------------------------------------
# 1. PATHS
# ------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR
    / "data"
    / "datacleaned"
    / "uganda_climate_crop_yields_cleaned.csv"
)

CHART_DIR = BASE_DIR / "charts" / "task3"
RESULT_DIR = BASE_DIR / "analysis_results"

CHART_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# 2. LOAD DATA
# ------------------------------------------------------------

df = pd.read_csv(INPUT_FILE)

print("\nDataset loaded successfully.")
print(f"Records: {len(df):,}")
print(f"Variables: {len(df.columns)}")

print("\nColumns:")
print(df.columns.tolist())

# ------------------------------------------------------------
# 3. DESCRIPTIVE STATISTICS
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("DESCRIPTIVE STATISTICS")
print("=" * 70)

numeric_columns = [
    "Annual_Rainfall_mm",
    "Average_Temperature_C",
    "Drought_Frequency",
    "Flood_Frequency",
    "Extreme_Weather_Index",
    "Soil_Fertility_Index",
    "Fertilizer_Use_Index",
    "Farm_Size_Ha",
    "Climate_Risk_Score",
    "Crop_Yield_Tonnes_Per_Ha",
]

statistics = df[numeric_columns].describe().round(3)

print(statistics)

statistics.to_csv(
    RESULT_DIR / "task3_descriptive_statistics.csv"
)

# ------------------------------------------------------------
# 4. YIELD BY CLIMATE RISK
# ------------------------------------------------------------

print("\nAverage crop yield by climate risk:")

risk_yield = (
    df.groupby("Climate_Risk_Category")[
        "Crop_Yield_Tonnes_Per_Ha"
    ]
    .agg(["count", "mean", "median", "std"])
    .round(3)
)

print(risk_yield)

risk_yield.to_csv(
    RESULT_DIR / "yield_by_climate_risk.csv"
)

plt.figure(figsize=(9, 6))

sns.boxplot(
    data=df,
    x="Climate_Risk_Category",
    y="Crop_Yield_Tonnes_Per_Ha"
)

plt.title("Crop Yield Distribution by Climate Risk Category")
plt.xlabel("Climate Risk Category")
plt.ylabel("Crop Yield (Tonnes per Hectare)")
plt.tight_layout()

plt.savefig(
    CHART_DIR / "01_yield_by_climate_risk.png",
    dpi=300
)

plt.close()

# ------------------------------------------------------------
# 5. YIELD BY CROP
# ------------------------------------------------------------

crop_yield = (
    df.groupby("Crop")[
        "Crop_Yield_Tonnes_Per_Ha"
    ]
    .agg(["count", "mean", "median", "std"])
    .sort_values("mean", ascending=False)
    .round(3)
)

print("\nAverage yield by crop:")
print(crop_yield)

crop_yield.to_csv(
    RESULT_DIR / "yield_by_crop.csv"
)

plt.figure(figsize=(10, 6))

sns.barplot(
    data=df,
    x="Crop",
    y="Crop_Yield_Tonnes_Per_Ha",
    estimator="mean",
    errorbar=None
)

plt.title("Average Crop Yield by Crop")
plt.xlabel("Crop")
plt.ylabel("Average Yield (Tonnes per Hectare)")
plt.xticks(rotation=20)
plt.tight_layout()

plt.savefig(
    CHART_DIR / "02_average_yield_by_crop.png",
    dpi=300
)

plt.close()

# ------------------------------------------------------------
# 6. YIELD BY REGION
# ------------------------------------------------------------

region_yield = (
    df.groupby("Region")[
        "Crop_Yield_Tonnes_Per_Ha"
    ]
    .agg(["count", "mean", "median", "std"])
    .sort_values("mean", ascending=False)
    .round(3)
)

print("\nAverage yield by region:")
print(region_yield)

region_yield.to_csv(
    RESULT_DIR / "yield_by_region.csv"
)

plt.figure(figsize=(9, 6))

sns.barplot(
    data=df,
    x="Region",
    y="Crop_Yield_Tonnes_Per_Ha",
    estimator="mean",
    errorbar=None
)

plt.title("Average Crop Yield by Region")
plt.xlabel("Region")
plt.ylabel("Average Yield (Tonnes per Hectare)")
plt.tight_layout()

plt.savefig(
    CHART_DIR / "03_average_yield_by_region.png",
    dpi=300
)

plt.close()

# ------------------------------------------------------------
# 7. RAINFALL VS YIELD
# ------------------------------------------------------------

correlation_rainfall = df[
    [
        "Annual_Rainfall_mm",
        "Crop_Yield_Tonnes_Per_Ha"
    ]
].corr().iloc[0, 1]

print(
    f"\nRainfall-Yield correlation: "
    f"{correlation_rainfall:.3f}"
)

plt.figure(figsize=(9, 6))

sns.scatterplot(
    data=df,
    x="Annual_Rainfall_mm",
    y="Crop_Yield_Tonnes_Per_Ha",
    hue="Climate_Risk_Category",
    alpha=0.6
)

plt.title("Annual Rainfall and Crop Yield")
plt.xlabel("Annual Rainfall (mm)")
plt.ylabel("Crop Yield (Tonnes per Hectare)")
plt.tight_layout()

plt.savefig(
    CHART_DIR / "04_rainfall_vs_yield.png",
    dpi=300
)

plt.close()

# ------------------------------------------------------------
# 8. TEMPERATURE VS YIELD
# ------------------------------------------------------------

correlation_temperature = df[
    [
        "Average_Temperature_C",
        "Crop_Yield_Tonnes_Per_Ha"
    ]
].corr().iloc[0, 1]

print(
    f"Temperature-Yield correlation: "
    f"{correlation_temperature:.3f}"
)

plt.figure(figsize=(9, 6))

sns.scatterplot(
    data=df,
    x="Average_Temperature_C",
    y="Crop_Yield_Tonnes_Per_Ha",
    hue="Climate_Risk_Category",
    alpha=0.6
)

plt.title("Average Temperature and Crop Yield")
plt.xlabel("Average Temperature (°C)")
plt.ylabel("Crop Yield (Tonnes per Hectare)")
plt.tight_layout()

plt.savefig(
    CHART_DIR / "05_temperature_vs_yield.png",
    dpi=300
)

plt.close()

# ------------------------------------------------------------
# 9. DROUGHT VS YIELD
# ------------------------------------------------------------

correlation_drought = df[
    [
        "Drought_Frequency",
        "Crop_Yield_Tonnes_Per_Ha"
    ]
].corr().iloc[0, 1]

print(
    f"Drought-Yield correlation: "
    f"{correlation_drought:.3f}"
)

plt.figure(figsize=(9, 6))

sns.boxplot(
    data=df,
    x="Drought_Frequency",
    y="Crop_Yield_Tonnes_Per_Ha"
)

plt.title("Crop Yield by Drought Frequency")
plt.xlabel("Drought Frequency")
plt.ylabel("Crop Yield (Tonnes per Hectare)")
plt.tight_layout()

plt.savefig(
    CHART_DIR / "06_drought_vs_yield.png",
    dpi=300
)

plt.close()

# ------------------------------------------------------------
# 10. FLOOD VS YIELD
# ------------------------------------------------------------

correlation_flood = df[
    [
        "Flood_Frequency",
        "Crop_Yield_Tonnes_Per_Ha"
    ]
].corr().iloc[0, 1]

print(
    f"Flood-Yield correlation: "
    f"{correlation_flood:.3f}"
)

plt.figure(figsize=(9, 6))

sns.boxplot(
    data=df,
    x="Flood_Frequency",
    y="Crop_Yield_Tonnes_Per_Ha"
)

plt.title("Crop Yield by Flood Frequency")
plt.xlabel("Flood Frequency")
plt.ylabel("Crop Yield (Tonnes per Hectare)")
plt.tight_layout()

plt.savefig(
    CHART_DIR / "07_flood_vs_yield.png",
    dpi=300
)

plt.close()

# ------------------------------------------------------------
# 11. CLIMATE RISK SCORE VS YIELD
# ------------------------------------------------------------

correlation_risk = df[
    [
        "Climate_Risk_Score",
        "Crop_Yield_Tonnes_Per_Ha"
    ]
].corr().iloc[0, 1]

print(
    f"Climate Risk Score-Yield correlation: "
    f"{correlation_risk:.3f}"
)

plt.figure(figsize=(9, 6))

sns.regplot(
    data=df,
    x="Climate_Risk_Score",
    y="Crop_Yield_Tonnes_Per_Ha",
    scatter_kws={"alpha": 0.4}
)

plt.title("Climate Risk Score and Crop Yield")
plt.xlabel("Climate Risk Score")
plt.ylabel("Crop Yield (Tonnes per Hectare)")
plt.tight_layout()

plt.savefig(
    CHART_DIR / "08_climate_risk_score_vs_yield.png",
    dpi=300
)

plt.close()

# ------------------------------------------------------------
# 12. YEARLY YIELD TREND
# ------------------------------------------------------------

yearly_yield = (
    df.groupby("Year")[
        "Crop_Yield_Tonnes_Per_Ha"
    ]
    .mean()
    .reset_index()
)

print("\nYearly average yield:")
print(yearly_yield.round(3))

yearly_yield.to_csv(
    RESULT_DIR / "yearly_yield_trend.csv",
    index=False
)

plt.figure(figsize=(11, 6))

sns.lineplot(
    data=yearly_yield,
    x="Year",
    y="Crop_Yield_Tonnes_Per_Ha",
    marker="o"
)

plt.title("Average Crop Yield Trend Over Time")
plt.xlabel("Year")
plt.ylabel("Average Yield (Tonnes per Hectare)")
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    CHART_DIR / "09_yearly_yield_trend.png",
    dpi=300
)

plt.close()

# ------------------------------------------------------------
# 13. CORRELATION MATRIX
# ------------------------------------------------------------

correlation_columns = [
    "Annual_Rainfall_mm",
    "Average_Temperature_C",
    "Drought_Frequency",
    "Flood_Frequency",
    "Extreme_Weather_Index",
    "Soil_Fertility_Index",
    "Fertilizer_Use_Index",
    "Farm_Size_Ha",
    "Climate_Risk_Score",
    "Crop_Yield_Tonnes_Per_Ha",
]

correlation_matrix = df[correlation_columns].corr().round(3)

print("\nCorrelation matrix:")
print(correlation_matrix)

correlation_matrix.to_csv(
    RESULT_DIR / "task3_correlation_matrix.csv"
)

plt.figure(figsize=(12, 9))

sns.heatmap(
    correlation_matrix,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0
)

plt.title("Correlation Matrix of Climate, Agricultural and Yield Variables")
plt.tight_layout()

plt.savefig(
    CHART_DIR / "10_correlation_heatmap.png",
    dpi=300
)

plt.close()

# ------------------------------------------------------------
# 14. CROP AND RISK COMPARISON
# ------------------------------------------------------------

crop_risk = (
    df.groupby(
        ["Crop", "Climate_Risk_Category"]
    )["Crop_Yield_Tonnes_Per_Ha"]
    .mean()
    .reset_index()
)

crop_risk.to_csv(
    RESULT_DIR / "crop_risk_yield_comparison.csv",
    index=False
)

plt.figure(figsize=(11, 6))

sns.barplot(
    data=crop_risk,
    x="Crop",
    y="Crop_Yield_Tonnes_Per_Ha",
    hue="Climate_Risk_Category"
)

plt.title("Average Crop Yield by Crop and Climate Risk")
plt.xlabel("Crop")
plt.ylabel("Average Yield (Tonnes per Hectare)")
plt.tight_layout()

plt.savefig(
    CHART_DIR / "11_crop_risk_yield_comparison.png",
    dpi=300
)

plt.close()

# ------------------------------------------------------------
# 15. SUMMARY REPORT
# ------------------------------------------------------------

highest_crop = crop_yield["mean"].idxmax()
highest_crop_yield = crop_yield.loc[highest_crop, "mean"]

highest_region = region_yield["mean"].idxmax()
highest_region_yield = region_yield.loc[highest_region, "mean"]

risk_means = (
    df.groupby("Climate_Risk_Category")[
        "Crop_Yield_Tonnes_Per_Ha"
    ].mean()
)

summary_file = RESULT_DIR / "task3_summary.txt"

with open(summary_file, "w", encoding="utf-8") as f:

    f.write("COURSEWORK TWO - TASK 3\n")
    f.write("EXPLORATORY DATA ANALYSIS\n")
    f.write("Climate Risks and Agricultural Crop Yields in Uganda\n")
    f.write("=" * 70 + "\n\n")

    f.write(f"Number of records: {len(df):,}\n")
    f.write(f"Number of variables: {len(df.columns)}\n\n")

    f.write("KEY FINDINGS\n")
    f.write("-" * 50 + "\n")

    f.write(
        f"Highest average-yielding crop: "
        f"{highest_crop} ({highest_crop_yield:.3f} tonnes/ha)\n"
    )

    f.write(
        f"Highest average-yielding region: "
        f"{highest_region} ({highest_region_yield:.3f} tonnes/ha)\n"
    )

    f.write(
        f"Rainfall-yield correlation: "
        f"{correlation_rainfall:.3f}\n"
    )

    f.write(
        f"Temperature-yield correlation: "
        f"{correlation_temperature:.3f}\n"
    )

    f.write(
        f"Drought-yield correlation: "
        f"{correlation_drought:.3f}\n"
    )

    f.write(
        f"Flood-yield correlation: "
        f"{correlation_flood:.3f}\n"
    )

    f.write(
        f"Climate risk score-yield correlation: "
        f"{correlation_risk:.3f}\n"
    )

    f.write("\nAverage yield by climate risk:\n")

    for category, value in risk_means.items():
        f.write(f"{category}: {value:.3f} tonnes/ha\n")

print("\n" + "=" * 70)
print("TASK 3 COMPLETED SUCCESSFULLY")
print("=" * 70)

print(f"\nCharts saved to:")
print(CHART_DIR)

print(f"\nAnalysis results saved to:")
print(RESULT_DIR)

print("\nGenerated charts:")

for chart in sorted(CHART_DIR.glob("*.png")):
    print(f"  - {chart.name}")