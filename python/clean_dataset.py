from pathlib import Path
import pandas as pd
import numpy as np

# ============================================================
# COURSEWORK TWO
# TASK 2 - DATA CLEANING AND PREPARATION
#
# Research Topic:
# Climate Risks and Agricultural Crop Yields in Uganda
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

RAW_FILE = BASE_DIR / "data" / "dataraw" / "uganda_climate_crop_yields.csv"
CLEAN_DIR = BASE_DIR / "data" / "datacleaned"
RESULT_DIR = BASE_DIR / "analysis_results"

CLEAN_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

CLEAN_FILE = CLEAN_DIR / "uganda_climate_crop_yields_cleaned.csv"
QUALITY_FILE = RESULT_DIR / "task2_quality_report.txt"


print("=" * 70)
print("COURSEWORK TWO - TASK 2")
print("DATA CLEANING AND PREPARATION")
print("=" * 70)

# ------------------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------------------

df = pd.read_csv(RAW_FILE)

print("\nOriginal dataset:")
print(f"Records: {len(df):,}")
print(f"Variables: {len(df.columns)}")

# Keep a copy for quality reporting
original_rows = len(df)
original_columns = len(df.columns)

# ------------------------------------------------------------
# 2. DATA TYPES
# ------------------------------------------------------------

print("\nData types:")
print(df.dtypes)

# ------------------------------------------------------------
# 3. MISSING VALUES
# ------------------------------------------------------------

missing_before = df.isnull().sum()

print("\nMissing values before cleaning:")
print(missing_before[missing_before > 0])

total_missing_before = int(df.isnull().sum().sum())

# ------------------------------------------------------------
# 4. DUPLICATES
# ------------------------------------------------------------

duplicates_before = int(df.duplicated().sum())

print(f"\nDuplicate rows before cleaning: {duplicates_before}")

if duplicates_before > 0:
    df = df.drop_duplicates()

# ------------------------------------------------------------
# 5. VALIDATE NUMERIC VARIABLES
# ------------------------------------------------------------

numeric_columns = [
    "Year",
    "Annual_Rainfall_mm",
    "Average_Temperature_C",
    "Drought_Frequency",
    "Flood_Frequency",
    "Extreme_Weather_Index",
    "Soil_Fertility_Index",
    "Fertilizer_Use_Index",
    "Farm_Size_Ha",
    "Climate_Risk_Score",
    "Crop_Yield_Tonnes_Per_Ha"
]

# Convert numeric columns safely
for column in numeric_columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")

# ------------------------------------------------------------
# 6. HANDLE INVALID VALUES
# ------------------------------------------------------------

# Rainfall cannot be negative
df.loc[df["Annual_Rainfall_mm"] < 0, "Annual_Rainfall_mm"] = np.nan

# Temperature must be within a realistic range
df.loc[
    (df["Average_Temperature_C"] < 10)
    | (df["Average_Temperature_C"] > 40),
    "Average_Temperature_C"
] = np.nan

# Frequencies cannot be negative
for column in ["Drought_Frequency", "Flood_Frequency"]:
    df.loc[df[column] < 0, column] = np.nan

# Farm size must be positive
df.loc[df["Farm_Size_Ha"] <= 0, "Farm_Size_Ha"] = np.nan

# Crop yield must be positive
df.loc[df["Crop_Yield_Tonnes_Per_Ha"] <= 0, "Crop_Yield_Tonnes_Per_Ha"] = np.nan

# ------------------------------------------------------------
# 7. HANDLE MISSING NUMERIC VALUES
# ------------------------------------------------------------

for column in numeric_columns:
    if df[column].isnull().any():
        df[column] = df[column].fillna(df[column].median())

# ------------------------------------------------------------
# 8. HANDLE CATEGORICAL VALUES
# ------------------------------------------------------------

categorical_columns = [
    "Region",
    "Crop",
    "Irrigation_Access",
    "Climate_Risk_Category"
]

for column in categorical_columns:
    if df[column].isnull().any():
        df[column] = df[column].fillna(df[column].mode()[0])

# ------------------------------------------------------------
# 9. RECREATE CLIMATE RISK CATEGORY
# ------------------------------------------------------------

df["Climate_Risk_Category"] = pd.cut(
    df["Climate_Risk_Score"],
    bins=[-np.inf, 1.0, 2.0, np.inf],
    labels=["Low", "Moderate", "High"]
)

# ------------------------------------------------------------
# 10. CREATE DERIVED VARIABLES
# ------------------------------------------------------------

# Total extreme weather events
df["Total_Extreme_Events"] = (
    df["Drought_Frequency"]
    + df["Flood_Frequency"]
)

# Rainfall category
df["Rainfall_Category"] = pd.cut(
    df["Annual_Rainfall_mm"],
    bins=[-np.inf, 800, 1200, np.inf],
    labels=["Low", "Moderate", "High"]
)

# Temperature risk
df["Temperature_Risk"] = np.where(
    df["Average_Temperature_C"] >= 27,
    "High",
    np.where(
        df["Average_Temperature_C"] >= 25,
        "Moderate",
        "Low"
    )
)

# ------------------------------------------------------------
# 11. ROUND NUMERIC VARIABLES
# ------------------------------------------------------------

for column in [
    "Annual_Rainfall_mm",
    "Average_Temperature_C",
    "Extreme_Weather_Index",
    "Soil_Fertility_Index",
    "Fertilizer_Use_Index",
    "Farm_Size_Ha",
    "Climate_Risk_Score",
    "Crop_Yield_Tonnes_Per_Ha"
]:
    df[column] = df[column].round(2)

# ------------------------------------------------------------
# 12. FINAL QUALITY CHECK
# ------------------------------------------------------------

missing_after = df.isnull().sum()
total_missing_after = int(df.isnull().sum().sum())

duplicates_after = int(df.duplicated().sum())

# ------------------------------------------------------------
# 13. SAVE CLEAN DATASET
# ------------------------------------------------------------

df.to_csv(CLEAN_FILE, index=False)

# ------------------------------------------------------------
# 14. SAVE QUALITY REPORT
# ------------------------------------------------------------

report = f"""
COURSEWORK TWO - TASK 2 DATA QUALITY REPORT
============================================================

Research Topic:
Climate Risks and Agricultural Crop Yields in Uganda

ORIGINAL DATASET
------------------------------------------------------------
Records: {original_rows:,}
Variables: {original_columns}

QUALITY CHECKS
------------------------------------------------------------
Missing values before cleaning: {total_missing_before}
Duplicate rows before cleaning: {duplicates_before}

Missing values after cleaning: {total_missing_after}
Duplicate rows after cleaning: {duplicates_after}

FINAL DATASET
------------------------------------------------------------
Records: {len(df):,}
Variables: {len(df.columns)}

OUTPUT FILE
------------------------------------------------------------
{CLEAN_FILE}

KEY VARIABLES
------------------------------------------------------------
Target variable:
Crop_Yield_Tonnes_Per_Ha

Climate variables:
Annual_Rainfall_mm
Average_Temperature_C
Drought_Frequency
Flood_Frequency
Extreme_Weather_Index
Climate_Risk_Score

Agricultural variables:
Soil_Fertility_Index
Fertilizer_Use_Index
Farm_Size_Ha
Irrigation_Access

Categorical variables:
Region
Crop
Climate_Risk_Category

DERIVED VARIABLES
------------------------------------------------------------
Total_Extreme_Events
Rainfall_Category
Temperature_Risk

DATA QUALITY CONCLUSION
------------------------------------------------------------
The dataset was checked for missing values, duplicate records,
invalid numeric values and categorical inconsistencies.

Numeric missing values were handled using median imputation,
while categorical missing values were handled using the mode.

The cleaned dataset is suitable for exploratory analysis,
statistical analysis, visualization and predictive modelling.
"""

QUALITY_FILE.write_text(report, encoding="utf-8")

# ------------------------------------------------------------
# 15. DISPLAY SUMMARY
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("DATA CLEANING COMPLETED")
print("=" * 70)

print(f"\nOriginal records: {original_rows:,}")
print(f"Final records: {len(df):,}")

print(f"\nMissing values before: {total_missing_before}")
print(f"Missing values after: {total_missing_after}")

print(f"\nDuplicates before: {duplicates_before}")
print(f"Duplicates after: {duplicates_after}")

print(f"\nFinal variables: {len(df.columns)}")

print(f"\nClean dataset saved to:")
print(CLEAN_FILE)

print(f"\nQuality report saved to:")
print(QUALITY_FILE)

print("\nDataset preview:")
print(df.head())

print("\nCrop yield statistics:")
print(df["Crop_Yield_Tonnes_Per_Ha"].describe())

print("\nClimate risk distribution:")
print(df["Climate_Risk_Category"].value_counts())

print("\nTASK 2 COMPLETED SUCCESSFULLY")