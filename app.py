import streamlit as st
import pandas as pd
import joblib
import plotly.express as px


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Regional Crop Recommendation System",
    page_icon="🌾",
    layout="wide"
)


# =========================================================
# LOAD DATA AND MODELS
# =========================================================

@st.cache_data
def load_csv(path):
    data = pd.read_csv(path)
    data.columns = data.columns.str.strip().str.lower()
    return data


@st.cache_resource
def load_model(path):
    return joblib.load(path)


try:
    # Main integrated data
    df = load_csv("integrated_crop_dw.csv")

    # Random Forest model
    rf_model = load_model("random_forest_crop_model.pkl")

    # Transformation objects used during training
    label_encoders = load_model("label_encoders.pkl")
    crop_encoder = load_model("crop_encoder.pkl")
    feature_scaler = load_model("feature_scaler.pkl")

    # K-Means data
    cluster_data = load_csv("kmeans_clustered_profiles.csv")
    cluster_summary = load_csv("cluster_summary_table.csv")

    # Apriori data
    apriori_rules = load_csv("evaluation_apriori_top_rules.csv")

except FileNotFoundError as e:

    st.error(
        f"Required file not found: {e}. "
        "Make sure all data, model and transformation files "
        "are in the app directory."
    )

    st.stop()

except Exception as e:

    st.error("Failed to load one or more required files.")

    st.code(str(e))

    st.stop()


# =========================================================
# TITLE
# =========================================================

st.title(
    "🌾 Regional Crop Recommendation & Agricultural Analytics System"
)

st.write(
    "A Data Warehousing and Data Mining based system for "
    "regional agricultural analysis and crop recommendation."
)

st.divider()


# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.title("🌾 Navigation")

page = st.sidebar.radio(
    "Select Module",
    [
        "🏠 Overview",
        "🌱 Crop Recommendation",
        "📊 Agricultural Analytics",
        "🗺️ Regional Clusters",
        "🔗 Agricultural Associations",
        "🤖 Model Evaluation"
    ]
)


# =========================================================
# OVERVIEW
# =========================================================

if page == "🏠 Overview":

    st.header("Project Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Records",
        f"{len(df):,}"
    )

    col2.metric(
        "Crops",
        df["crop"].nunique()
    )

    col3.metric(
        "Districts",
        df["district"].nunique()
    )

    col4.metric(
        "Seasons",
        df["season"].nunique()
    )

    st.divider()

    st.subheader("📌 About the System")

    st.write(
        """
        This system integrates agricultural datasets containing
        soil, climatic, regional, crop, yield and price information.

        Data Warehousing techniques are used to clean, transform
        and integrate the datasets.

        Three Data Mining algorithms are applied:

        • Random Forest → Crop Recommendation

        • K-Means → Regional Agricultural Clustering

        • Apriori → Agricultural Association Rule Mining
        """
    )

    st.subheader("📁 Integrated Dataset")

    st.dataframe(
        df.head(20),
        use_container_width=True
    )


# =========================================================
# CROP RECOMMENDATION
# =========================================================

elif page == "🌱 Crop Recommendation":

    st.header("🌱 Crop Recommendation")

    st.write(
        "Enter soil and environmental conditions to predict a suitable crop."
    )

    # -----------------------------------------------------
    # NUMERICAL INPUTS
    # -----------------------------------------------------

    col1, col2 = st.columns(2)

    with col1:

        n = st.number_input(
            "Nitrogen (N)",
            min_value=0.0,
            value=50.0
        )

        p = st.number_input(
            "Phosphorus (P)",
            min_value=0.0,
            value=40.0
        )

        k = st.number_input(
            "Potassium (K)",
            min_value=0.0,
            value=40.0
        )

        temperature = st.number_input(
            "Temperature (°C)",
            value=25.0
        )

    with col2:

        humidity = st.number_input(
            "Humidity (%)",
            min_value=0.0,
            max_value=100.0,
            value=70.0
        )

        ph = st.number_input(
            "Soil pH",
            min_value=0.0,
            max_value=14.0,
            value=6.5
        )

        rainfall = st.number_input(
            "Rainfall (mm)",
            min_value=0.0,
            value=200.0
        )

    # -----------------------------------------------------
    # CATEGORICAL INPUTS
    # -----------------------------------------------------

    col3, col4 = st.columns(2)

    with col3:

        soil_type = st.selectbox(
            "Soil Type",
            [
                "black",
                "red",
                "loamy",
                "sandy",
                "laterite",
                "alluvial",
                "clayey"
            ]
        )

        # Keep these user-friendly names
        season = st.selectbox(
            "Season",
            [
                "monsoon(kharif)",
                "winter(rabi)",
                "summer",
                "whole year"
            ]
        )

    with col4:

        district = st.selectbox(
            "District",
            [
                "bagalkote",
                "ballari",
                "belagavi",
                "bengaluru rural",
                "bengaluru urban",
                "bidar",
                "chamarajanagara",
                "chikkaballapura",
                "chikkamagaluru",
                "chitradurga",
                "dakshina kannada",
                "davanagere",
                "dharwad",
                "gadag",
                "hassan",
                "haveri",
                "kalaburagi",
                "kodagu",
                "kolar",
                "koppala",
                "mandya",
                "mysuru",
                "raichur",
                "ramanagara",
                "shivamogga",
                "tumakuru",
                "udupi",
                "uttara kannada",
                "vijayapura",
                "yadgir"
            ]
        )

        region = st.selectbox(
            "Region",
            [
                "north karnataka",
                "south karnataka",
                "coastal karnataka",
                "malnad"
            ]
        )

    st.divider()

    # -----------------------------------------------------
    # PREDICTION
    # -----------------------------------------------------

    if st.button(
        "🌾 Recommend Crop",
        use_container_width=True
    ):

        # Convert the friendly season names shown to the user
        # into the exact values used when training the model.
        season_model_value = {
            "monsoon(kharif)": "kharif",
            "winter(rabi)": "rabi",
            "summer": "summer",
            "whole year": "whole year"
        }

        input_data = pd.DataFrame({
            "n": [float(n)],
            "p": [float(p)],
            "k": [float(k)],
            "temperature": [float(temperature)],
            "humidity": [float(humidity)],
            "ph": [float(ph)],
            "rainfall": [float(rainfall)],
            "soil_type": [str(soil_type)],
            "season": [season_model_value[season]],
            "district": [str(district)],
            "region": [str(region)]
        })

        try:

            # -------------------------------------------------
            # APPLY SAME LABEL ENCODERS USED DURING TRAINING
            # -------------------------------------------------

            categorical_columns = [
                "soil_type",
                "season",
                "district",
                "region"
            ]

            for col in categorical_columns:

                encoder = label_encoders[col]

                value = input_data.loc[0, col]

                if value not in encoder.classes_:

                    st.error(
                        f"Unknown value '{value}' for {col}."
                    )

                    st.stop()

                input_data[col] = encoder.transform(
                    [value]
                )

            # -------------------------------------------------
            # MATCH TRAINING FEATURE ORDER
            # -------------------------------------------------

            expected_cols = getattr(
                rf_model,
                "feature_names_in_",
                None
            )

            if expected_cols is not None:

                missing = [
                    c
                    for c in expected_cols
                    if c not in input_data.columns
                ]

                if missing:

                    st.error(
                        "Model expects columns that are "
                        f"not provided: {missing}"
                    )

                    st.stop()

                input_data = input_data[
                    list(expected_cols)
                ]

            # -------------------------------------------------
            # APPLY SAME STANDARD SCALER USED DURING TRAINING
            # -------------------------------------------------

            input_scaled = feature_scaler.transform(
                input_data
            )

            input_scaled = pd.DataFrame(
                input_scaled,
                columns=input_data.columns
            )

            # -------------------------------------------------
            # RANDOM FOREST PREDICTION
            # -------------------------------------------------

            prediction = rf_model.predict(
                input_scaled
            )

            # -------------------------------------------------
            # CONVERT NUMERIC CLASS BACK TO CROP NAME
            # -------------------------------------------------

            crop_name = crop_encoder.inverse_transform(
                prediction
            )[0]

            st.success(
                f"🌱 Recommended Crop: **{str(crop_name).title()}**"
            )

        except Exception as e:

            st.error(
                "Prediction could not be completed. "
                "Please check the model and transformation files."
            )

            st.code(str(e))

# =========================================================
# AGRICULTURAL ANALYTICS
# =========================================================

elif page == "📊 Agricultural Analytics":

    st.header("📊 Agricultural Analytics")

    # -----------------------------------------------------
    # CROP DISTRIBUTION
    # -----------------------------------------------------

    crop_counts = (
        df["crop"]
        .value_counts()
        .head(15)
        .reset_index()
    )

    crop_counts.columns = [
        "crop",
        "count"
    ]

    fig1 = px.bar(
        crop_counts,
        x="crop",
        y="count",
        title="Top 15 Crops in Dataset"
    )

    st.plotly_chart(
        fig1,
        use_container_width=True
    )

    # -----------------------------------------------------
    # DISTRICT ANALYSIS
    # -----------------------------------------------------

    district_counts = (
        df["district"]
        .value_counts()
        .reset_index()
    )

    district_counts.columns = [
        "district",
        "records"
    ]

    fig2 = px.bar(
        district_counts,
        x="district",
        y="records",
        title="Agricultural Records by District"
    )

    st.plotly_chart(
        fig2,
        use_container_width=True
    )

    # -----------------------------------------------------
    # SEASON ANALYSIS
    # -----------------------------------------------------

    season_counts = (
        df["season"]
        .value_counts()
        .reset_index()
    )

    season_counts.columns = [
        "season",
        "records"
    ]

    fig3 = px.pie(
        season_counts,
        names="season",
        values="records",
        title="Records by Season"
    )

    st.plotly_chart(
        fig3,
        use_container_width=True
    )


# =========================================================
# K-MEANS CLUSTERS
# =========================================================

elif page == "🗺️ Regional Clusters":

    st.header("🗺️ Regional Agricultural Clusters")

    st.write(
        "K-Means groups regions with similar agricultural and "
        "environmental characteristics."
    )

    st.subheader("Cluster Summary")

    st.dataframe(
        cluster_summary,
        use_container_width=True
    )

    st.subheader("Cluster Distribution")

    cluster_counts = (
        cluster_data["cluster"]
        .value_counts()
        .sort_index()
        .reset_index()
    )

    cluster_counts.columns = [
        "cluster",
        "records"
    ]

    fig = px.bar(
        cluster_counts,
        x="cluster",
        y="records",
        title="Number of Records in Each Cluster"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Cluster Profiles")

    profile_columns = [
        col
        for col in [
            "cluster",
            "rainfall",
            "temperature",
            "humidity",
            "ph",
            "n",
            "p",
            "k"
        ]
        if col in cluster_data.columns
    ]

    st.dataframe(
        cluster_data[
            profile_columns
        ]
        .groupby("cluster")
        .mean(numeric_only=True)
        .round(2),
        use_container_width=True
    )


# =========================================================
# APRIORI ASSOCIATION RULES
# =========================================================

elif page == "🔗 Agricultural Associations":

    st.header("🔗 Agricultural Association Rules")

    st.write(
        """
        Apriori identifies combinations of agricultural conditions
        that frequently occur together.
        """
    )


    st.subheader("Top Association Rules")

    # Convert technical labels into readable agricultural terms
    label_map = {
        "n_low": "Low Nitrogen",
        "n_medium": "Medium Nitrogen",
        "n_high": "High Nitrogen",
        "p_low": "Low Phosphorus",
        "p_medium": "Medium Phosphorus",
        "p_high": "High Phosphorus",
        "k_low": "Low Potassium",
        "k_medium": "Medium Potassium",
        "k_high": "High Potassium",
        "ph_low": "Low pH",
        "ph_medium": "Medium pH",
        "ph_high": "High pH",
        "temperature_low": "Low Temperature",
        "temperature_medium": "Moderate Temperature",
        "temperature_high": "High Temperature",
        "humidity_low": "Low Humidity",
        "humidity_medium": "Medium Humidity",
        "humidity_high": "High Humidity",
        "rainfall_low": "Low Rainfall",
        "rainfall_medium": "Medium Rainfall",
        "rainfall_high": "High Rainfall",
        "soil_black": "Black Soil",
        "soil_alluvial": "Alluvial Soil",
        "season_rabi": "Rabi Season",
        "season_kharif": "Kharif Season",
        "season_zaid": "Zaid Season",
        "region_north karnataka": "North Karnataka",
    }

    def readable_itemset(value):
        items = value.split(", ")
        readable = []

        for item in items:
            if item.startswith("crop_"):
                readable.append(item.replace("crop_", "").replace("_", " ").title())
            else:
                readable.append(
                    label_map.get(item, item.replace("_", " ").title())
                )

        return ", ".join(readable)

    display_rules = apriori_rules.head(30).copy()

    display_rules["antecedents"] = display_rules["antecedents"].apply(
        readable_itemset
    )

    display_rules["consequents"] = display_rules["consequents"].apply(
        readable_itemset
    )

    display_rules = display_rules[
        ["antecedents", "consequents", "support", "confidence", "lift"]
    ]

    display_rules = display_rules.rename(columns={
        "antecedents": "Agricultural Conditions",
        "consequents": "Associated Outcomes",
        "support": "Support",
        "confidence": "Confidence",
        "lift": "Lift"
    })

    st.dataframe(
        display_rules,
        width="stretch",
        hide_index=True
    )

# =========================================================
# MODEL EVALUATION
# =========================================================

elif page == "🤖 Model Evaluation":

    st.header("🤖 Data Mining Model Evaluation")

    # -----------------------------------------------------
    # RANDOM FOREST
    # -----------------------------------------------------

    st.subheader("🌳 Random Forest")

    st.metric(
        "Classification Accuracy",
        "91.37%"
    )

    st.write(
        "Random Forest is used to recommend crops based "
        "on soil and environmental conditions."
    )

    st.divider()

    # -----------------------------------------------------
    # K-MEANS
    # -----------------------------------------------------

    st.subheader("🗺️ K-Means")

    try:

        kmeans_eval = pd.read_csv(
            "kmeans_evaluation.csv"
        )

        st.dataframe(
            kmeans_eval,
            use_container_width=True
        )

    except FileNotFoundError:

        st.info(
            "K-Means evaluation file could not be loaded."
        )

    except Exception as e:

        st.info(
            "K-Means evaluation file could not be loaded."
        )

        st.code(str(e))

    st.write(
        "K-Means is used to group regions with similar "
        "agricultural characteristics."
    )

    st.divider()

    # -----------------------------------------------------
    # APRIORI
    # -----------------------------------------------------

    st.subheader("🔗 Apriori")

    st.write(
        f"Association rules discovered: "
        f"**{len(apriori_rules):,}**"
    )

    st.write(
        "Apriori is used to discover relationships between "
        "crop conditions and agricultural factors."
    )

    st.divider()

    # -----------------------------------------------------
    # RANDOM FOREST FEATURE IMPORTANCE
    # -----------------------------------------------------

    st.subheader(
        "🌳 Random Forest Feature Importance"
    )

    try:

        feature_importance = pd.read_csv(
            "random_forest_feature_importance.csv"
        )

        fig = px.bar(
            feature_importance,
            x="importance",
            y="feature",
            orientation="h",
            title="Feature Importance"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    except FileNotFoundError:

        st.info(
            "Feature importance file could not be loaded."
        )

    except Exception as e:

        st.info(
            "Feature importance file could not be loaded."
        )

        st.code(str(e))


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "Regional Crop Recommendation & Agricultural Analytics System | "
    "Data Warehousing and Data Mining Project"
)