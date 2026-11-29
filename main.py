import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
import joblib


# =========================================================
# STEP 5A — RANDOM FOREST CROP RECOMMENDATION
# =========================================================

# ---------------------------------------------------------
# 1. LOAD TRANSFORMED DATA
# ---------------------------------------------------------

df = pd.read_csv("transformed_crop_data.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

print("\nColumns:")
print(df.columns.tolist())


# ---------------------------------------------------------
# 2. SEPARATE FEATURES (X) AND TARGET (Y)
# ---------------------------------------------------------

X = df.drop("crop", axis=1)
y = df["crop"]

print("\nNumber of input features:", X.shape[1])
print("Number of crop classes:", y.nunique())


# ---------------------------------------------------------
# 3. SPLIT DATA INTO TRAINING AND TESTING SETS
# ---------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\n==========================================")
print("TRAIN-TEST SPLIT")
print("==========================================")

print("Training records:", X_train.shape[0])
print("Testing records:", X_test.shape[0])


# ---------------------------------------------------------
# 4. CREATE RANDOM FOREST MODEL
# ---------------------------------------------------------

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)


# ---------------------------------------------------------
# 5. TRAIN THE MODEL
# ---------------------------------------------------------

print("\nTraining Random Forest...")

model.fit(X_train, y_train)

print("Training complete! ✅")


# ---------------------------------------------------------
# 6. MAKE PREDICTIONS
# ---------------------------------------------------------

y_pred = model.predict(X_test)


# ---------------------------------------------------------
# 7. CALCULATE ACCURACY
# ---------------------------------------------------------

accuracy = accuracy_score(y_test, y_pred)

print("\n==========================================")
print("MODEL PERFORMANCE")
print("==========================================")

print(f"Random Forest Accuracy: {accuracy * 100:.2f}%")


# ---------------------------------------------------------
# 8. CLASSIFICATION REPORT
# ---------------------------------------------------------

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)


# ---------------------------------------------------------
# 9. CONFUSION MATRIX
# ---------------------------------------------------------

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)


# ---------------------------------------------------------
# 10. FEATURE IMPORTANCE
# ---------------------------------------------------------

feature_importance = pd.DataFrame({
    "feature": X.columns,
    "importance": model.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by="importance",
    ascending=False
)

print("\n==========================================")
print("FEATURE IMPORTANCE")
print("==========================================")

print(feature_importance)


# ---------------------------------------------------------
# 11. SAVE FEATURE IMPORTANCE
# ---------------------------------------------------------

feature_importance.to_csv(
    "random_forest_feature_importance.csv",
    index=False
)


# ---------------------------------------------------------
# 12. SAVE MODEL
# ---------------------------------------------------------

joblib.dump(
    model,
    "random_forest_crop_model.pkl"
)

print("\nModel saved:")
print("→ random_forest_crop_model.pkl")

print("\nFeature importance saved:")
print("→ random_forest_feature_importance.csv")


# ---------------------------------------------------------
# FINAL SUMMARY
# ---------------------------------------------------------

print("\n==========================================")
print("RANDOM FOREST COMPLETE ✅")
print("==========================================")

print(f"Accuracy: {accuracy * 100:.2f}%")
print("Number of trees:", model.n_estimators)
print("Number of crop classes:", y.nunique())