import joblib
import pandas as pd
import numpy as np

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


# =========================================================
# STEP 5B — K-MEANS REGIONAL AGRO-CLIMATIC CLUSTERING
# =========================================================

# ---------------------------------------------------------
# 1. LOAD DATA
# ---------------------------------------------------------

df_scaled = pd.read_csv("transformed_crop_data.csv")
df_raw = pd.read_csv("crop_recommendation_data.csv")

print("==========================================")
print("ALGORITHM 2: K-MEANS CLUSTERING")
print("==========================================")

print(f"Dataset size: {df_scaled.shape}")


# ---------------------------------------------------------
# 2. PREPARE FEATURES
# ---------------------------------------------------------

# Remove crop because K-Means should discover
# groups based on agricultural characteristics,
# NOT because we already told it the crop.

X = df_scaled.drop("crop", axis=1)

print(f"Number of clustering features: {X.shape[1]}")
print("\nFeatures used:")
print(X.columns.tolist())


# ---------------------------------------------------------
# 3. TEST DIFFERENT VALUES OF K
# ---------------------------------------------------------

print("\n==========================================")
print("TESTING NUMBER OF CLUSTERS")
print("==========================================")

k_values = range(2, 11)

inertia_values = []
silhouette_values = []

for k in k_values:

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(X)

    inertia_values.append(model.inertia_)

    score = silhouette_score(X, labels)

    silhouette_values.append(score)

    print(
        f"K = {k} | "
        f"Inertia = {model.inertia_:.2f} | "
        f"Silhouette Score = {score:.4f}"
    )


# ---------------------------------------------------------
# 4. SELECT K
# ---------------------------------------------------------

best_index = np.argmax(silhouette_values)
best_k = list(k_values)[best_index]

print("\n==========================================")
print("CLUSTER SELECTION")
print("==========================================")

print("Best K based on Silhouette Score:", best_k)
print(
    "Best Silhouette Score:",
    round(silhouette_values[best_index], 4)
)


# ---------------------------------------------------------
# 5. FIT FINAL K-MEANS MODEL
# ---------------------------------------------------------

kmeans = KMeans(
    n_clusters=best_k,
    random_state=42,
    n_init=10
)

cluster_labels = kmeans.fit_predict(X)


# ---------------------------------------------------------
# 6. ATTACH CLUSTER LABELS
# ---------------------------------------------------------

df_scaled["cluster"] = cluster_labels
df_raw["cluster"] = cluster_labels


# ---------------------------------------------------------
# 7. CREATE CLUSTER PROFILES
# ---------------------------------------------------------

profile_cols = [
    "rainfall",
    "temperature",
    "humidity",
    "ph",
    "n",
    "p",
    "k"
]

# Keep only columns that actually exist
profile_cols = [
    col for col in profile_cols
    if col in df_raw.columns
]

cluster_profiles = (
    df_raw
    .groupby("cluster")[profile_cols]
    .mean()
    .round(2)
)

cluster_counts = (
    df_raw["cluster"]
    .value_counts()
    .sort_index()
)

cluster_profiles["record_count"] = cluster_counts


print("\n==========================================")
print("AGRO-CLIMATIC CLUSTER PROFILES")
print("==========================================")

print(cluster_profiles)


# ---------------------------------------------------------
# 8. SHOW TOP CROPS IN EACH CLUSTER
# ---------------------------------------------------------

if "crop" in df_raw.columns:

    print("\n==========================================")
    print("TOP 3 CROPS IN EACH CLUSTER")
    print("==========================================")

    for cluster in sorted(df_raw["cluster"].unique()):

        top_crops = (
            df_raw[
                df_raw["cluster"] == cluster
            ]["crop"]
            .value_counts()
            .head(3)
            .index
            .tolist()
        )

        print(
            f"Cluster {cluster}: "
            f"{', '.join(map(str, top_crops))}"
        )


# ---------------------------------------------------------
# 9. SHOW DISTRICTS IN EACH CLUSTER
# ---------------------------------------------------------

if "district" in df_raw.columns:

    print("\n==========================================")
    print("DISTRICTS IN EACH CLUSTER")
    print("==========================================")

    for cluster in sorted(df_raw["cluster"].unique()):

        districts = (
            df_raw[
                df_raw["cluster"] == cluster
            ]["district"]
            .dropna()
            .unique()
        )

        print(f"\nCluster {cluster}:")

        print(
            ", ".join(
                map(str, districts)
            )
        )


# ---------------------------------------------------------
# 10. SAVE CLUSTERED DATA
# ---------------------------------------------------------

df_scaled.to_csv(
    "kmeans_clustered_scaled.csv",
    index=False
)

df_raw.to_csv(
    "kmeans_clustered_profiles.csv",
    index=False
)

cluster_profiles.to_csv(
    "cluster_summary_table.csv"
)


# ---------------------------------------------------------
# 11. SAVE K-MEANS MODEL
# ---------------------------------------------------------

joblib.dump(
    kmeans,
    "kmeans_agro_model.pkl"
)


# ---------------------------------------------------------
# 12. SAVE K VALUES + SCORES
# ---------------------------------------------------------

evaluation_df = pd.DataFrame({
    "K": list(k_values),
    "Inertia": inertia_values,
    "Silhouette_Score": silhouette_values
})

evaluation_df.to_csv(
    "kmeans_evaluation.csv",
    index=False
)


# ---------------------------------------------------------
# FINAL SUMMARY
# ---------------------------------------------------------

print("\n==========================================")
print("K-MEANS CLUSTERING COMPLETE ✅")
print("==========================================")

print(f"Selected K: {best_k}")

print(
    f"Silhouette Score: "
    f"{silhouette_values[best_index]:.4f}"
)

print("\nSaved files:")

print("→ kmeans_clustered_scaled.csv")
print("→ kmeans_clustered_profiles.csv")
print("→ cluster_summary_table.csv")
print("→ kmeans_evaluation.csv")
print("→ kmeans_agro_model.pkl")