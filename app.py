# =============================================================================
#  Can Agriculture Tell a Country's Development Level?
#  Classifying World Bank income groups from agricultural indicators
#
#  SKELETON - every "TODO" is a part you write yourself.
#  Run locally:  streamlit run app.py
# =============================================================================

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------
DATA_PATH = "data/agri_income.csv"  # relative path -> works on Streamlit Cloud
RANDOM_STATE = 42

TARGET = "income_group"
CLASS_ORDER = ["Low", "Lower-middle", "Upper-middle", "High"]

NUMERIC_FEATURES = [
    "agri_value_added_pct_gdp",
    "agri_employment_pct",
    "cereal_yield_kg_per_ha",
    "fertilizer_kg_per_ha",
    "arable_land_pct",
    "agri_land_pct",
    "rural_population_pct",
    "food_production_index",
]
CATEGORICAL_FEATURES = ["region"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Identifiers: NOT predictors. "iso3" is only used to group the train/test split by country.
ID_COLUMNS = ["country", "iso3", "year"]

st.set_page_config(page_title="Agriculture & Development", layout="wide")


# -----------------------------------------------------------------------------
# Data loading (cached so it runs only once)
# -----------------------------------------------------------------------------
@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


# -----------------------------------------------------------------------------
# Train / test split - grouped by country to avoid leakage between years
# -----------------------------------------------------------------------------
@st.cache_data
def split_data(df: pd.DataFrame):
    X = df[FEATURES]          # predictors only (no country / iso3 / year)
    y = df[TARGET]

    # Split by COUNTRY: all years of a country go either to train or to test,
    # otherwise near-identical neighbouring years would leak into the test set.
    # test_size=0.2 -> 20% of the countries (not rows) form the test set.
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    train_idx, test_idx = next(gss.split(X, y, groups=df["iso3"]))

    return X.iloc[train_idx], X.iloc[test_idx], y.iloc[train_idx], y.iloc[test_idx]


# -----------------------------------------------------------------------------
# Model (cached so it is trained only once)
# -----------------------------------------------------------------------------
@st.cache_resource
def train_model(X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    # Every step is fitted on the TRAINING set only (no data leakage):
    #   - numeric: missing values -> median (robust to the skewed, outlier-heavy indicators)
    #   - region:  one-hot encoding; unseen categories are ignored instead of raising an error
    #   - no scaler: Random Forest splits on thresholds, so it is not sensitive to scale
    preprocessor = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE)),
    ])

    model.fit(X_train, y_train)
    return model


# -----------------------------------------------------------------------------
# Load data, split it and train the model
# -----------------------------------------------------------------------------
df = load_data(DATA_PATH)

X_train, X_test, y_train, y_test = split_data(df)
model = train_model(X_train, y_train)

y_pred = model.predict(X_test)  # test set is imputed with the TRAINING medians
accuracy = accuracy_score(y_test, y_pred)
error_rate = 1 - accuracy


# -----------------------------------------------------------------------------
# Sidebar - model performance stays visible on every tab
# -----------------------------------------------------------------------------
with st.sidebar:
    st.header("Model performance")
    st.metric("Test accuracy", f"{accuracy:.1%}")
    st.metric("Error rate", f"{error_rate:.1%}")
    st.caption("Random Forest · test set = 20% of countries, unseen during training")


# -----------------------------------------------------------------------------
# Header
# -----------------------------------------------------------------------------
st.title("Can Agriculture Tell a Country's Development Level?")
st.caption("Classifying World Bank income groups from agricultural indicators")

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "1 · Data Overview",
    "2 · Visualization",
    "3 · Pre-processing",
    "4 · Feature Importance",
    "5 · Model",
    "6 · Prediction",
])

# =============================================================================
# TAB 1 - Data Overview
# =============================================================================
with tab1:
    st.header("Data overview")
    # TODO: problem description + why it matters today + who benefits (a few sentences)
    # TODO: dataset name and source links (WDI + OGHIST, CC BY 4.0)
    # TODO: what one row represents, which column is the target, which are the predictors
    st.dataframe(df.head(20))
    # TODO: shape, data types (df.dtypes), df.describe()
    # TODO: class distribution of TARGET (value_counts + bar chart, ordered by CLASS_ORDER)

# =============================================================================
# TAB 2 - Visualization (at least 2 chart types, explanation beside EVERY chart)
# =============================================================================
with tab2:
    st.header("Data visualization")
    # Tip: use st.columns([2, 1]) -> chart on the left, explanation on the right.
    # Tip: st.selectbox to let the user pick the variable.

    # TODO: Scatter plot - two numeric variables coloured by income group
    # TODO: Histogram   - distribution of one numeric variable (skewness?)
    # TODO: Box plot    - one numeric variable across the income groups
    # For each: fig, ax = plt.subplots() ... st.pyplot(fig), plus a 2-4 sentence explanation

# =============================================================================
# TAB 3 - Pre-processing (demonstration on the whole data is allowed here)
# =============================================================================
with tab3:
    st.header("Data pre-processing")
    # TODO: Missing values - count per column (before), chosen imputation method + reason,
    #       result after imputation. Mention that in the model this is done inside the Pipeline.
    # TODO: Correlation heatmap of NUMERIC_FEATURES + interpretation (redundant pairs?)
    # TODO: Encoding of "region" - show before / after (e.g. pd.get_dummies on a few rows)
    # TODO: Scale check - compare value ranges (describe / box plots) and write your decision:
    #       does Random Forest need normalization? Why / why not?

# =============================================================================
# TAB 4 - Feature Importance (on the TRAINING set only)
# =============================================================================
with tab4:
    st.header("Feature importance & selection")
    # TODO: Random Forest feature_importances_ from the trained pipeline
    #       (feature names: model.named_steps[...].get_feature_names_out())
    # TODO: sorted table + bar chart
    # TODO: interpretation - most / least important, does it match the Tab 2 charts?
    # Optional: second technique (e.g. correlation or RFE) and compare

# =============================================================================
# TAB 5 - Classification Model
# =============================================================================
with tab5:
    st.header("Classification model")
    # TODO: explain the grouped 80/20 split and the leakage-free Pipeline
    # TODO: explain why Random Forest (vs kNN)
    # TODO: show test accuracy and error rate (also in the sidebar)
    # Optional: confusion matrix / classification report

# =============================================================================
# TAB 6 - Make a Prediction
# =============================================================================
with tab6:
    st.header("Make a prediction")
    # TODO: st.form with one input per feature:
    #       st.number_input / st.slider for NUMERIC_FEATURES (sensible min/max from df)
    #       st.selectbox for "region"
    # TODO: on submit -> build a one-row DataFrame with the FEATURES columns
    #       -> model.predict(...) and model.predict_proba(...)
    #       (the same Pipeline applies the same pre-processing automatically)
    # TODO: show predicted class clearly + class probabilities, accuracy / error next to it
