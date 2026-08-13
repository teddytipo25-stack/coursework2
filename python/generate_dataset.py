from pathlib import Path
import numpy as np
import pandas as pd

# ============================================================
# CLIMATE RISKS AND AGRICULTURAL CROP YIELDS IN UGANDA
# DATASET GENERATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

RAW_DIR = BASE_DIR / "dataraw"
CLEAN_DIR = BASE_DIR / "datacleaned"

RAW_DIR.mkdir(parents=True, exist_ok=True)
CLEAN_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = RAW_DIR / "uganda_climate_crop_yields.csv"

np.random.seed(42)

# Number of observations
N = 2000

# Ugandan regions
regions = ["Central", "Eastern", "Northern", "Western"]

# Major crops
crops = ["Maize", "Beans", "Cassava", "Rice", "Coffee"]

# Years
years = np.random.randint(2010, 2026, N)

region = np.random.choice(
    regions,
    N,
    p=[0.28, 0.27, 0.23, 0.22]
)

crop = np.random.choice(
    crops,
    N,
    p=[0.30, 0.22, 0.18, 0.15, 0.15]
)

# Climate variables
annual_rainfall = np.random.normal(1100, 250, N)
temperature = np.random.normal(25.0, 1.8, N)

drought_frequency = np.random.poisson(2, N)
flood_frequency = np.random.poisson(1, N)

# Extreme weather index
extreme_weather_index = (
    drought_frequency * 0.55
    + flood_frequency * 0.45
    + np.random.normal(0, 0.3, N)
)

# Soil and agricultural variables
soil_fertility = np.random.normal(60, 15, N)
fertilizer_use = np.random.normal(55, 20, N)
farm_size = np.random.lognormal(mean=1.0, sigma=0.5, size=N)

# Irrigation access
irrigation_access = np.random.choice(
    ["Yes", "No"],
    N,
    p=[0.25, 0.75]
)

# Calculate crop yield
crop_effect = {
    "Maize": 2.4,
    "Beans": 1.7,
    "Cassava": 4.0,
    "Rice": 3.1,
    "Coffee": 1.9
}

yield_base = np.array([crop_effect[c] for c in crop])

yield_value = (
    yield_base
    + (soil_fertility - 60) * 0.025
    + (fertilizer_use - 55) * 0.012
    + (annual_rainfall - 1100) * 0.0008
    - drought_frequency * 0.18
    - flood_frequency * 0.12
    - np.maximum(temperature - 26, 0) * 0.30
    + np.where(irrigation_access == "Yes", 0.35, 0)
    + np.random.normal(0, 0.35, N)
)

yield_value = np.maximum(yield_value, 0.3)

# Climate risk category
climate_risk_score = (
    drought_frequency * 0.35
    + flood_frequency * 0.25
    + np.maximum(temperature - 25, 0) * 0.20
    + np.maximum(900 - annual_rainfall, 0) / 500 * 0.20
)

risk_category = pd.cut(
    climate_risk_score,
    bins=[-np.inf, 1.0, 2.0, np.inf],
    labels=["Low", "Moderate", "High"]
)

# Build dataset
df = pd.DataFrame({
    "Year": years,
    "Region": region,
    "Crop": crop,
    "Annual_Rainfall_mm": np.round(annual_rainfall, 2),
    "Average_Temperature_C": np.round(temperature, 2),
    "Drought_Frequency": drought_frequency,
    "Flood_Frequency": flood_frequency,
    "Extreme_Weather_Index": np.round(extreme_weather_index, 2),
    "Soil_Fertility_Index": np.round(soil_fertility, 2),
    "Fertilizer_Use_Index": np.round(fertilizer_use, 2),
    "Farm_Size_Ha": np.round(farm_size, 2),
    "Irrigation_Access": irrigation_access,
    "Climate_Risk_Score": np.round(climate_risk_score, 2),
    "Climate_Risk_Category": risk_category,
    "Crop_Yield_Tonnes_Per_Ha": np.round(yield_value, 2)
})

# Save
df.to_csv(OUTPUT_FILE, index=False)

print("=" * 65)
print("CLIMATE & AGRICULTURAL DATASET GENERATED")
print("=" * 65)
print(f"Records: {len(df):,}")
print(f"Variables: {len(df.columns)}")
print(f"Output: {OUTPUT_FILE}")
print()
print("Regions:")
print(df["Region"].value_counts())
print()
print("Crops:")
print(df["Crop"].value_counts())
print()
print("Climate Risk:")
print(df["Climate_Risk_Category"].value_counts())
print()
print("Yield statistics:")
print(df["Crop_Yield_Tonnes_Per_Ha"].describe())
print()
print("Dataset generation completed successfully.")