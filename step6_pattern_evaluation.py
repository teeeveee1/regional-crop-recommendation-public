
import pandas as pd
import joblib
import ast

print("==========================================")
print("STEP 6: PATTERN EVALUATION")
print("==========================================")


# =========================================================
# 1. RANDOM FOREST EVALUATION
# =========================================================

print("\n==========================================")
print("RANDOM FOREST RESULTS")
print("==========================================")

rf_features = pd.read_csv(
    "random_forest_feature_importance.csv"
)

rf_features = rf_features.sort_values(
    by="importance",
    ascending=False
)

print("\nTop 10 Important Features:")

print(
    rf_features.head(10).to_string(
        index=False
    )
)


# =========================================================
# 2. K-MEANS EVALUATION
# =========================================================

print("\n==========================================")
print("K-MEANS RESULTS")
print("==========================================")

kmeans_eval = pd.read_csv(
    "kmeans_evaluation.csv"
)

best_row = kmeans_eval.loc[
    kmeans_eval["Silhouette_Score"].idxmax()
]

print(
    f"Selected K: {int(best_row['K'])}"
)

print(
    f"Best Silhouette Score: "
    f"{best_row['Silhouette_Score']:.4f}"
)


# Load cluster profiles

cluster_profiles = pd.read_csv(
    "cluster_summary_table.csv"
)

print("\nCluster Profiles:")

print(
    cluster_profiles.to_string(
        index=False
    )
)


# =========================================================
# 3. APRIORI EVALUATION
# =========================================================

print("\n==========================================")
print("APRIORI RESULTS")
print("==========================================")

apriori_rules = pd.read_csv(
    "apriori_crop_rules.csv"
)

print(
    "Total crop-related rules:",
    len(apriori_rules)
)


# Sort rules by lift

top_lift = apriori_rules.sort_values(
    by="lift",
    ascending=False
).head(10).copy()


# Convert itemsets into readable strings

def format_itemset(value):
    if isinstance(value, str):
        if value.startswith("frozenset("):
            value = ast.literal_eval(
                value[len("frozenset("):-1]
            )
        else:
            value = ast.literal_eval(value)

    return ", ".join(sorted(value))


top_lift["antecedents"] = top_lift["antecedents"].apply(
    format_itemset
)

top_lift["consequents"] = top_lift["consequents"].apply(
    format_itemset
)


print("\nTop 10 Rules by Lift:")

print(
    top_lift[
        [
            "antecedents",
            "consequents",
            "support",
            "confidence",
            "lift"
        ]
    ].to_string(index=False)
)


# =========================================================
# 4. SAVE EVALUATION RESULTS
# =========================================================

rf_features.head(10).to_csv(
    "evaluation_rf_features.csv",
    index=False
)

top_lift.to_csv(
    "evaluation_apriori_top_rules.csv",
    index=False
)

cluster_profiles.to_csv(
    "evaluation_kmeans_clusters.csv",
    index=False
)


# =========================================================
# FINAL SUMMARY
# =========================================================

print("\n==========================================")
print("PATTERN EVALUATION COMPLETE")
print("==========================================")

print("\nFiles saved:")

print("→ evaluation_rf_features.csv")
print("→ evaluation_kmeans_clusters.csv")
print("→ evaluation_apriori_top_rules.csv")

print("\nAll three mining algorithms have")
print("now been evaluated.")
