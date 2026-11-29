import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib

# =========================================================
# STEP 4 — DATA TRANSFORMATION
# =========================================================

# 1. Load the selected model dataset
df = pd.read_csv("crop_recommendation_data.csv")

print("Original selected dataset:", df.shape)


# =========================================================
# 2. CHECK AVAILABLE COLUMNS
# =========================================================

print("\nAvailable columns:")
print(df.columns.tolist())


# =========================================================
# 3. CONVERT NUMERICAL COLUMNS TO NUMERIC
# =========================================================

numeric_columns = [
    "n",
    "p",
    "k",
    "temperature",
    "humidity",
    "ph",
    "rainfall"
]

for col in numeric_columns:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")


# =========================================================
# 4. HANDLE MISSING NUMERICAL VALUES
# =========================================================

for col in numeric_columns:
    if col in df.columns:
        df[col] = df[col].fillna(df[col].median())


# =========================================================
# 5. ENCODE CATEGORICAL FEATURES
# =========================================================

categorical_columns = [
    "soil_type",
    "season",
    "district",
    "region"
]

label_encoders = {}

for col in categorical_columns:

    if col in df.columns:

        encoder = LabelEncoder()

        df[col] = encoder.fit_transform(
            df[col].astype(str)
        )

        label_encoders[col] = encoder


# =========================================================
# 6. ENCODE TARGET VARIABLE: CROP
# =========================================================

crop_encoder = LabelEncoder()

df["crop"] = crop_encoder.fit_transform(
    df["crop"].astype(str)
)


# =========================================================
# 7. SEPARATE FEATURES (X) AND TARGET (Y)
# =========================================================

X = df.drop("crop", axis=1)
y = df["crop"]


# =========================================================
# 8. SCALE FEATURES
# =========================================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

X_scaled = pd.DataFrame(
    X_scaled,
    columns=X.columns
)


# =========================================================
# 9. CREATE FINAL TRANSFORMED DATASET
# =========================================================

transformed_df = X_scaled.copy()

transformed_df["crop"] = y.values


# =========================================================
# 10. CHECK TRANSFORMED DATA
# =========================================================

print("\n==========================================")
print("TRANSFORMATION RESULTS")
print("==========================================")

print("\nTransformed dataset shape:")
print(transformed_df.shape)

print("\nTransformed columns:")
print(transformed_df.columns.tolist())

print("\nRemaining missing values:")
print(transformed_df.isnull().sum().sum())

print("\nFirst 5 transformed records:")
print(transformed_df.head())


# =========================================================
# 11. SAVE TRANSFORMED DATASET
# =========================================================

transformed_df.to_csv(
    "transformed_crop_data.csv",
    index=False
)


# =========================================================
# 12. SAVE TRANSFORMATION OBJECTS
# =========================================================

joblib.dump(
    label_encoders,
    "label_encoders.pkl"
)

joblib.dump(
    crop_encoder,
    "crop_encoder.pkl"
)

joblib.dump(
    scaler,
    "feature_scaler.pkl"
)


# =========================================================
# FINAL MESSAGE
# =========================================================

print("\n==========================================")
print("STEP 4: DATA TRANSFORMATION COMPLETE ✅")
print("==========================================")

print("Saved → transformed_crop_data.csv")
print("Saved → label_encoders.pkl")
print("Saved → crop_encoder.pkl")
print("Saved → feature_scaler.pkl")