# Regional Crop Recommendation System

A data mining project focused on agricultural data analysis and crop recommendation using machine learning techniques.

## Project Overview

This project explores agricultural data using three data mining approaches:

- **Random Forest:** Crop classification and recommendation based on soil and environmental conditions.
- **K-Means:** Grouping agricultural records based on similar characteristics.
- **Apriori:** Discovering associations between agricultural conditions and crop outcomes.

A Streamlit dashboard is also included to present crop recommendations and analytical results.

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Joblib
- Streamlit
- Plotly
- MLxtend

## Project Files

| File | Description |
|---|---|
| `app.py` | Streamlit dashboard |
| `main.py` | Random Forest model training and evaluation |
| `step4_transformation.py` | Data transformation and encoding |
| `step5_kmeans.py` | K-Means clustering |
| `step5_apriori.py` | Apriori association-rule mining |
| `step6_pattern_evaluation.py` | Model and pattern evaluation |
| `requirements.txt` | Python dependencies |

## Setup

Clone the repository:

```bash
git clone https://github.com/teeeveee1/regional-crop-recommendation-public.git
cd regional-crop-recommendation-public
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

## Data and Model Files

The datasets and generated model files are not included in this public repository.

The scripts expect input datasets and intermediate files to be available locally under the filenames referenced in the code. Trained models, encoders and generated analytical outputs are also required by parts of the dashboard.

These files must be obtained or generated separately before running the complete workflow. Please check the original dataset licences and attribution requirements before redistributing any data.

## Running the Dashboard

Once the required local datasets and model artifacts have been prepared:

```bash
streamlit run app.py
```

## Project Scope

The project demonstrates the application of data preprocessing, classification, clustering and association-rule mining to agricultural data. It was developed as part of a Data Warehousing and Data Mining academic project.

## Future Improvements

- Expand the datasets with additional regional agricultural records.
- Improve model validation and comparison.
- Add more interactive agricultural visualizations.
- Integrate updated weather and agricultural information.
