# =============================================================================
#  Can Agriculture Tell a Country's Development Level?
#  Classifying World Bank income groups from agricultural indicators
#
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

# Human-readable names for charts and the prediction form
LABELS = {
    "agri_value_added_pct_gdp": "Agriculture value added (% of GDP)",
    "agri_employment_pct": "Employment in agriculture (% of total)",
    "cereal_yield_kg_per_ha": "Cereal yield (kg per hectare)",
    "fertilizer_kg_per_ha": "Fertilizer use (kg per ha of arable land)",
    "arable_land_pct": "Arable land (% of land area)",
    "agri_land_pct": "Agricultural land (% of land area)",
    "rural_population_pct": "Rural population (% of total)",
    "food_production_index": "Food production index (2014-2016 = 100)",
    "region": "World Bank region",
}
WDI_CODES = {
    "agri_value_added_pct_gdp": "NV.AGR.TOTL.ZS",
    "agri_employment_pct": "SL.AGR.EMPL.ZS",
    "cereal_yield_kg_per_ha": "AG.YLD.CREL.KG",
    "fertilizer_kg_per_ha": "AG.CON.FERT.ZS",
    "arable_land_pct": "AG.LND.ARBL.ZS",
    "agri_land_pct": "AG.LND.AGRI.ZS",
    "rural_population_pct": "SP.RUR.TOTL.ZS",
    "food_production_index": "AG.PRD.FOOD.XD",
}
# One fixed colour per class (poor -> rich), reused in every chart
PALETTE = dict(zip(CLASS_ORDER, ["#d7301f", "#fc8d59", "#91bfdb", "#4575b4"]))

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

    # --- Problem and relevance -------------------------------------------------
    st.subheader("The problem")
    st.markdown(
        """
As countries develop, people move out of farming and the farms that remain become far more
productive. This app asks whether that **structure of agriculture alone** (how many people
work in it, how much of the economy it makes up, how much fertilizer is used, how high the
yields are) is enough to tell which **World Bank income group** a country belongs to.

**Why it matters today:** agriculture is at the centre of the UN Sustainable Development Goals
(SDG 2, *Zero Hunger*), of food security after recent food-price shocks, and of adaptation to
climate change. Agricultural statistics are often available earlier and for more places than
reliable income data.

**Who could benefit:** development agencies and NGOs that want a quick, transparent view of where a
country's agricultural sector stands compared with income peers; policy makers that track
structural transformation; and students and researchers studying the link between farming and
development.
"""
    )

    # --- Data source -----------------------------------------------------------
    st.subheader("Dataset and source")
    st.markdown(
        """
- **Predictors:** World Bank, *World Development Indicators (WDI)*, downloaded via the World Bank API -
  [databank.worldbank.org/source/world-development-indicators](https://databank.worldbank.org/source/world-development-indicators)
- **Target:** World Bank, *Historical classification by income (OGHIST)* -
  [datahelpdesk.worldbank.org/knowledgebase/articles/906519](https://datahelpdesk.worldbank.org/knowledgebase/articles/906519)
- **License:** Creative Commons Attribution 4.0 (CC BY 4.0). The two sources were merged with
  `prepare_data.py` (see the GitHub repository).
"""
    )

    # --- Rows, target, predictors ---------------------------------------------
    st.subheader("Rows, target and predictors")
    st.markdown(
        f"""
- **One row = one country in one year** (e.g. *Türkiye, 2015*), years {df['year'].min()}-{df['year'].max()}.
- **Target:** `income_group` - the World Bank income group of that country in that year
  (*Low*, *Lower-middle*, *Upper-middle*, *High*). It is defined by GNI per capita, therefore
  **no income or GDP-per-capita variable is used as a predictor** (that would leak the answer).
- **Identifiers (not used as predictors):** `country`, `iso3`, `year`.
"""
    )
    predictors_table = pd.DataFrame({
        "column": FEATURES,
        "description": [LABELS[c] for c in FEATURES],
        "type": ["numeric"] * len(NUMERIC_FEATURES) + ["categorical"] * len(CATEGORICAL_FEATURES),
        "WDI code": [WDI_CODES.get(c, "country metadata") for c in FEATURES],
    })
    st.dataframe(predictors_table, hide_index=True, width="stretch")

    # --- Preview, shape, types, summary ---------------------------------------
    st.subheader("Data preview")
    st.dataframe(df.head(20), width="stretch")
    st.caption("Empty cells (None) are missing values - they are handled in Tab 3 and inside the model pipeline.")

    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", f"{df.shape[0]:,}")
    c2.metric("Columns", df.shape[1])
    c3.metric("Countries", df["iso3"].nunique())

    col_types, col_desc = st.columns([1, 3])
    with col_types:
        st.markdown("**Data types**")
        st.dataframe(df.dtypes.astype(str).rename("dtype"), width="stretch")
    with col_desc:
        st.markdown("**Summary statistics (`describe()`)**")
        st.dataframe(df[NUMERIC_FEATURES].describe().T.round(2), width="stretch")

    # --- Class distribution ----------------------------------------------------
    st.subheader("Class distribution of the target")
    counts = df[TARGET].value_counts().reindex(CLASS_ORDER)
    col_chart, col_text = st.columns([2, 1])
    with col_chart:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.bar(counts.index, counts.values, color=[PALETTE[c] for c in counts.index])
        for i, v in enumerate(counts.values):
            ax.text(i, v + 15, str(v), ha="center")
        ax.set_title("Number of country-years per income group")
        ax.set_xlabel("Income group")
        ax.set_ylabel("Number of rows")
        st.pyplot(fig)
        plt.close(fig)
    with col_text:
        st.dataframe(
            pd.DataFrame({"rows": counts, "share": (counts / counts.sum()).map("{:.1%}".format)}),
            width="stretch",
        )
        st.markdown(
            "The four classes are **reasonably balanced** (21%-30% each), so accuracy is a fair "
            "metric and no resampling is needed. A model that always guessed the largest class "
            f"(*High*) would reach only about {counts.max() / counts.sum():.0%}."
        )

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
