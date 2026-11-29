import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

# =========================================================
# STEP 5 — APRIORI ASSOCIATION RULE MINING
# =========================================================

print("==========================================")
print("ALGORITHM 3: APRIORI ASSOCIATION MINING")
print("==========================================")


# =========================================================
# 1. LOAD INTEGRATED DATA
# =========================================================

df = pd.read_csv("integrated_crop_dw.csv")

print("Dataset shape:", df.shape)

print("\nColumns:")
print(df.columns.tolist())


# =========================================================
# 2. PREPARE NUMERICAL VARIABLES
# =========================================================
# Apriori needs categorical items.
# Therefore numerical values are converted into
# LOW / MEDIUM / HIGH categories.

numeric_columns = [
    "n",
    "p",
    "k",
    "temperature",
    "humidity",
    "ph",
    "rainfall"
]

# Use only columns that actually exist
numeric_columns = [
    col for col in numeric_columns
    if col in df.columns
]

for col in numeric_columns:

    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

    df[col + "_level"] = pd.qcut(
        df[col],
        q=3,
        labels=["low", "medium", "high"],
        duplicates="drop"
    )


# =========================================================
# 3. CREATE TRANSACTIONS
# =========================================================

transactions = []

for _, row in df.iterrows():

    items = []

    # Numerical conditions
    for col in numeric_columns:

        level_col = col + "_level"

        if pd.notna(row[level_col]):

            items.append(
                col + "_" + str(row[level_col])
            )

    # Soil
    if "soil_type" in df.columns:
        if pd.notna(row["soil_type"]):

            items.append(
                "soil_" +
                str(row["soil_type"]).strip().lower()
            )

    # Season
    if "season" in df.columns:
        if pd.notna(row["season"]):

            items.append(
                "season_" +
                str(row["season"]).strip().lower()
            )

    # Region
    if "region" in df.columns:
        if pd.notna(row["region"]):

            items.append(
                "region_" +
                str(row["region"]).strip().lower()
            )

    # Crop
    if "crop" in df.columns:
        if pd.notna(row["crop"]):

            items.append(
                "crop_" +
                str(row["crop"]).strip().lower()
            )

    transactions.append(items)


print("\nTransactions created:", len(transactions))


# =========================================================
# 4. ONE-HOT ENCODING
# =========================================================

encoder = TransactionEncoder()

encoded_data = encoder.fit(
    transactions
).transform(
    transactions
)

transaction_df = pd.DataFrame(
    encoded_data,
    columns=encoder.columns_
)

print(
    "Transaction matrix:",
    transaction_df.shape
)


# =========================================================
# 5. FIND FREQUENT ITEMSETS
# =========================================================

print("\n==========================================")
print("FINDING FREQUENT ITEMSETS")
print("==========================================")

frequent_itemsets = apriori(
    transaction_df,
    min_support=0.01,
    use_colnames=True
)

frequent_itemsets["itemset_length"] = (
    frequent_itemsets["itemsets"].apply(len)
)

print(
    "Frequent itemsets found:",
    len(frequent_itemsets)
)


# =========================================================
# 6. GENERATE ASSOCIATION RULES
# =========================================================

print("\n==========================================")
print("GENERATING ASSOCIATION RULES")
print("==========================================")

if len(frequent_itemsets) > 0:

    rules = association_rules(
        frequent_itemsets,
        metric="confidence",
        min_threshold=0.50
    )

else:

    rules = pd.DataFrame()


print(
    "Total association rules:",
    len(rules)
)


# =========================================================
# 7. KEEP ONLY RULES THAT LEAD TO A CROP
# =========================================================

def contains_crop(itemset):

    return any(
        str(item).startswith("crop_")
        for item in itemset
    )


if len(rules) > 0:

    crop_rules = rules[
        rules["consequents"].apply(
            contains_crop
        )
    ].copy()

else:

    crop_rules = pd.DataFrame()


# =========================================================
# 8. REMOVE RULES WHERE CROP IS ALREADY IN THE INPUT
# =========================================================

if len(crop_rules) > 0:

    crop_rules = crop_rules[
        ~crop_rules["antecedents"].apply(
            contains_crop
        )
    ].copy()


# =========================================================
# 9. SORT RULES
# =========================================================

if len(crop_rules) > 0:

    crop_rules = crop_rules.sort_values(
        by=["lift", "confidence"],
        ascending=False
    )


# =========================================================
# 10. DISPLAY TOP AGRICULTURAL RULES
# =========================================================

print("\n==========================================")
print("TOP AGRICULTURAL ASSOCIATION RULES")
print("==========================================")


if len(crop_rules) > 0:

    display_rules = crop_rules[
        [
            "antecedents",
            "consequents",
            "support",
            "confidence",
            "lift"
        ]
    ].head(20)

    print(
        display_rules.to_string(
            index=False
        )
    )

else:

    print("No crop-related rules found.")


# =========================================================
# 11. CREATE READABLE RULES
# =========================================================

def format_items(itemset):

    return ", ".join(
        sorted(
            str(item)
            for item in itemset
        )
    )


if len(crop_rules) > 0:

    readable_rules = crop_rules.copy()

    readable_rules["IF_conditions"] = (
        readable_rules["antecedents"]
        .apply(format_items)
    )

    readable_rules["THEN_crop"] = (
        readable_rules["consequents"]
        .apply(format_items)
    )

    readable_rules["support"] = (
        readable_rules["support"].round(4)
    )

    readable_rules["confidence"] = (
        readable_rules["confidence"].round(4)
    )

    readable_rules["lift"] = (
        readable_rules["lift"].round(4)
    )

    readable_rules = readable_rules[
        [
            "IF_conditions",
            "THEN_crop",
            "support",
            "confidence",
            "lift"
        ]
    ]


# =========================================================
# 12. SAVE RESULTS
# =========================================================

frequent_itemsets.to_csv(
    "apriori_frequent_itemsets.csv",
    index=False
)

if len(rules) > 0:

    rules.to_csv(
        "apriori_all_rules.csv",
        index=False
    )

if len(crop_rules) > 0:

    crop_rules.to_csv(
        "apriori_crop_rules.csv",
        index=False
    )

    readable_rules.to_csv(
        "apriori_readable_rules.csv",
        index=False
    )


# =========================================================
# FINAL SUMMARY
# =========================================================

print("\n==========================================")
print("APRIORI ASSOCIATION MINING COMPLETE ✅")
print("==========================================")

print(
    "Frequent itemsets:",
    len(frequent_itemsets)
)

print(
    "Total rules:",
    len(rules)
)

print(
    "Crop-related rules:",
    len(crop_rules)
)

print("\nSaved:")

print("→ apriori_frequent_itemsets.csv")

if len(rules) > 0:
    print("→ apriori_all_rules.csv")

if len(crop_rules) > 0:
    print("→ apriori_crop_rules.csv")
    print("→ apriori_readable_rules.csv")