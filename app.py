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
    st.markdown(
        "All charts use the whole dataset (exploration only - nothing here changes the data the "
        "model uses). Colours always go from **red = Low** to **blue = High** income. "
        "Use the drop-down menus to explore other variables; the explanations update with them."
    )

    # What each variable tells us - used in the explanations below
    VAR_NOTES = {
        "agri_value_added_pct_gdp": "In poorer economies farming is a large part of total output; as other sectors grow, its share shrinks.",
        "agri_employment_pct": "This is the classic sign of structural transformation: workers leave farming as a country gets richer.",
        "cereal_yield_kg_per_ha": "Higher yields reflect better seeds, machinery, irrigation and fertilizer - all easier to afford in richer countries.",
        "fertilizer_kg_per_ha": "Fertilizer is an input that costs money, so its use rises with income; a few tiny or desert economies (e.g. Faroe Islands, Singapore) report extreme values.",
        "arable_land_pct": "This mostly reflects geography (climate, terrain) rather than development, so it is not expected to separate the classes well.",
        "agri_land_pct": "Includes pasture; it depends a lot on geography, with only a weak link to income.",
        "rural_population_pct": "Urbanisation goes hand in hand with development, so richer countries have a smaller rural share.",
        "food_production_index": "An index relative to 2014-2016 (=100) that mainly captures growth over time within a country, not the level of development.",
    }

    def class_medians(col: str) -> pd.Series:
        return df.groupby(TARGET)[col].median().reindex(CLASS_ORDER)

    # --- 1) Scatter plot -------------------------------------------------------
    st.subheader("1 · Scatter plot: two indicators coloured by income group")
    s1, s2, s3 = st.columns([2, 2, 1])
    x_var = s1.selectbox("x-axis", NUMERIC_FEATURES, index=NUMERIC_FEATURES.index("agri_employment_pct"),
                         format_func=LABELS.get, key="scatter_x")
    y_var = s2.selectbox("y-axis", NUMERIC_FEATURES, index=NUMERIC_FEATURES.index("cereal_yield_kg_per_ha"),
                         format_func=LABELS.get, key="scatter_y")
    log_y = s3.checkbox("log scale (y)", value=True, key="scatter_log")

    col_chart, col_text = st.columns([2, 1])
    with col_chart:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        sns.scatterplot(data=df, x=x_var, y=y_var, hue=TARGET, hue_order=CLASS_ORDER,
                        palette=PALETTE, s=14, alpha=0.6, edgecolor=None, ax=ax)
        if log_y:
            ax.set_yscale("log")
        ax.set_title(f"{LABELS[y_var]} vs {LABELS[x_var]}")
        ax.set_xlabel(LABELS[x_var])
        ax.set_ylabel(LABELS[y_var] + (" - log scale" if log_y else ""))
        ax.legend(title="Income group", fontsize=8)
        st.pyplot(fig)
        plt.close(fig)
    with col_text:
        rho = df[[x_var, y_var]].corr(method="spearman").iloc[0, 1]
        st.markdown(
            f"""
**What it shows:** each dot is one country-year; its colour is the income group.

**What we observe:** the two indicators have a Spearman correlation of **{rho:.2f}**.
{VAR_NOTES[x_var]} {VAR_NOTES[y_var]}

**Meaning for classification:** if the colours form separate bands, these two variables
together already separate the classes. With the default pair, *Low*-income countries sit at
high farm employment and low yields, *High*-income countries at the opposite corner, while the
two middle groups **overlap** - they will be the hardest to tell apart.
"""
        )
        if log_y:
            st.caption("The log scale is used because yields and fertilizer use are strongly right-skewed.")

    st.divider()

    # --- 2) Histogram ----------------------------------------------------------
    st.subheader("2 · Histogram: distribution of one indicator")
    h1, h2 = st.columns([3, 1])
    hist_var = h1.selectbox("Variable", NUMERIC_FEATURES, index=NUMERIC_FEATURES.index("fertilizer_kg_per_ha"),
                            format_func=LABELS.get, key="hist_var")
    clip = h2.checkbox("hide top 1% (zoom)", value=True, key="hist_clip")

    col_chart, col_text = st.columns([2, 1])
    values = df[hist_var].dropna()
    shown = values[values <= values.quantile(0.99)] if clip else values
    with col_chart:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(shown, bins=40, color="#4575b4", edgecolor="white")
        ax.axvline(values.mean(), color="#d7301f", linestyle="--", label=f"mean = {values.mean():,.1f}")
        ax.axvline(values.median(), color="black", linestyle=":", label=f"median = {values.median():,.1f}")
        ax.set_title(f"Distribution of {LABELS[hist_var]}")
        ax.set_xlabel(LABELS[hist_var])
        ax.set_ylabel("Number of country-years")
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)
    with col_text:
        skew = values.skew()
        shape = ("strongly right-skewed" if skew > 1 else "moderately right-skewed" if skew > 0.5
                 else "roughly symmetric" if skew > -0.5 else "left-skewed")
        st.markdown(
            f"""
**What it shows:** how often each value of the indicator occurs.

**What we observe:** the distribution is **{shape}** (skewness = {skew:.2f}); the mean
({values.mean():,.1f}) is {'well above' if values.mean() > 1.2 * values.median() else 'close to'}
the median ({values.median():,.1f}). The maximum is {values.max():,.1f}.
{VAR_NOTES[hist_var]}

**Meaning for classification:** skewed variables with extreme values are one reason to fill
missing values with the **median** instead of the mean (Tab 3). Random Forest is not disturbed
by skewness or outliers, because it only uses thresholds.
"""
        )

    st.divider()

    # --- 3) Box plot -----------------------------------------------------------
    st.subheader("3 · Box plot: one indicator across income groups")
    b1, b2 = st.columns([3, 1])
    box_var = b1.selectbox("Variable", NUMERIC_FEATURES, index=NUMERIC_FEATURES.index("agri_employment_pct"),
                           format_func=LABELS.get, key="box_var")
    box_log = b2.checkbox("log scale", value=False, key="box_log")

    col_chart, col_text = st.columns([2, 1])
    with col_chart:
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.boxplot(data=df, x=TARGET, y=box_var, hue=TARGET, order=CLASS_ORDER, hue_order=CLASS_ORDER,
                    palette=PALETTE, fliersize=2, legend=False, ax=ax)
        if box_log:
            ax.set_yscale("log")
        ax.set_title(f"{LABELS[box_var]} by income group")
        ax.set_xlabel("Income group")
        ax.set_ylabel(LABELS[box_var] + (" - log scale" if box_log else ""))
        st.pyplot(fig)
        plt.close(fig)
    with col_text:
        med = class_medians(box_var)
        monotonic = med.is_monotonic_increasing or med.is_monotonic_decreasing
        ratio = med.max() / max(med.min(), 1e-9)  # how far apart the extreme groups are
        if monotonic and ratio >= 3:
            trend = "They change **steadily and strongly** from Low to High income."
            meaning = ("the boxes of the extreme groups barely overlap, so this is a **strong predictor**; "
                       "the overlap between neighbouring groups shows where the model will make mistakes.")
        elif monotonic and ratio >= 1.5:
            trend = "They change steadily but **moderately** from Low to High income."
            meaning = "the boxes overlap a lot, so this variable is a **moderate predictor** that helps mainly in combination with others."
        else:
            trend = "The differences between the groups are **small**" + ("." if monotonic else " and not steady.")
            meaning = "the boxes overlap heavily, so this variable alone is a **weak predictor**."
        st.markdown(
            f"""
**What it shows:** the median (line), the middle 50% (box) and outliers (dots) of the
indicator in each income group.

**What we observe:** the medians are
{', '.join(f'*{c}* {v:,.1f}' for c, v in med.items())}.
{trend}
{VAR_NOTES[box_var]}

**Meaning for classification:** {meaning}
"""
        )

# =============================================================================
# TAB 3 - Pre-processing (demonstration on the whole data is allowed here)
# =============================================================================
with tab3:
    st.header("Data pre-processing")
    st.info(
        "**Data leakage note:** the techniques below are *demonstrated* on the whole dataset to "
        "explain the data. For the model, imputation and encoding are steps of a scikit-learn "
        "`Pipeline` that is fitted on the **training set only** and then applied unchanged to the "
        "test set and to the input in Tab 6 (see Tab 5)."
    )

    # --- 1) Missing values -----------------------------------------------------
    st.subheader("1 · Missing values: detection and median imputation")
    missing = pd.DataFrame({
        "missing values": df[FEATURES].isna().sum(),
        "share": df[FEATURES].isna().mean().map("{:.1%}".format),
    })
    col_before, col_text = st.columns([1, 1])
    with col_before:
        st.markdown("**Before:** missing values per predictor")
        st.dataframe(missing, width="stretch")
    with col_text:
        st.markdown(
            f"""
**Why it is needed:** {int(df[FEATURES].isna().any(axis=1).sum()):,} of {len(df):,} rows have at
least one missing value - not every country reports every indicator every year. Dropping these
rows would throw away {int(df[FEATURES].isna().any(axis=1).mean() * 100)}% of the data. Recent
scikit-learn versions can let Random Forest handle gaps internally, but explicit imputation keeps
the step transparent and fills gaps in the user's input in Tab 6 the same way.

**Method - median:** the histograms in Tab 2 show that several indicators (fertilizer use,
cereal yield, food production index) are **strongly right-skewed** with extreme values. The
median is robust to these, while the mean would be pulled up by a few extreme countries.
`region` has no missing values; any unseen category is ignored by the encoder.
"""
        )

    demo_imputer = SimpleImputer(strategy="median")
    imputed = pd.DataFrame(demo_imputer.fit_transform(df[NUMERIC_FEATURES]), columns=NUMERIC_FEATURES)
    example_rows = df.index[df[NUMERIC_FEATURES].isna().any(axis=1)][:5]
    col_b, col_a = st.columns(2)
    with col_b:
        st.markdown("**Before imputation** (rows with gaps)")
        st.dataframe(df.loc[example_rows, ["country", "year"] + NUMERIC_FEATURES[:4]], width="stretch")
    with col_a:
        st.markdown("**After imputation** (gaps filled with the column median)")
        st.dataframe(
            pd.concat([df.loc[example_rows, ["country", "year"]], imputed.loc[example_rows, NUMERIC_FEATURES[:4]].round(1)], axis=1),
            width="stretch",
        )
    st.caption(
        "Effect on the summary statistics: the medians stay the same, the standard deviations shrink "
        "slightly because filled values sit in the centre - "
        + ", ".join(f"{LABELS[c].split(' (')[0]}: std {df[c].std():,.1f} → {imputed[c].std():,.1f}"
                    for c in ["cereal_yield_kg_per_ha", "agri_employment_pct"])
        + "."
    )

    st.divider()

    # --- 2) Correlation analysis ----------------------------------------------
    st.subheader("2 · Correlation analysis of the numeric predictors")
    corr = df[NUMERIC_FEATURES].corr()
    col_chart, col_text = st.columns([3, 2])
    with col_chart:
        fig, ax = plt.subplots(figsize=(7, 5.5))
        short = [LABELS[c].split(" (")[0] for c in NUMERIC_FEATURES]
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1,
                    xticklabels=short, yticklabels=short, ax=ax, annot_kws={"size": 8})
        ax.set_title("Pearson correlation between numeric predictors")
        plt.setp(ax.get_xticklabels(), rotation=40, ha="right")
        st.pyplot(fig)
        plt.close(fig)
    with col_text:
        pairs = (corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack()
                 .sort_values(key=abs, ascending=False).head(4))
        st.markdown("**Strongest pairs**")
        st.dataframe(
            pd.DataFrame({"pair": [f"{LABELS[a].split(' (')[0]} ↔ {LABELS[b].split(' (')[0]}" for a, b in pairs.index],
                          "r": pairs.values.round(2)}),
            hide_index=True, width="stretch",
        )
        st.markdown(
            """
**Interpretation:** *agriculture's share of GDP*, *employment in agriculture* and *rural
population* form a strongly related group (r ≈ 0.67-0.80): they all measure how agrarian an
economy is. *Fertilizer use* and *cereal yield* are moderately related (more inputs → higher
yields). Land-use variables are almost unrelated to the others.

**Decision:** no pair is so strongly correlated (|r| > 0.9) that one variable is a pure copy of
another, so all predictors are kept. Random Forest copes well with correlated inputs, but the
redundancy matters when reading importances in Tab 4 - correlated variables share importance.
"""
        )

    st.divider()

    # --- 3) Encoding -----------------------------------------------------------
    st.subheader("3 · One-hot encoding of the categorical variable `region`")
    col_text, col_demo = st.columns([1, 2])
    with col_text:
        st.markdown(
            f"""
**Why it is needed:** `region` is text with {df['region'].nunique()} categories, but scikit-learn
models need numbers. The regions have **no natural order**, so instead of numbering them
(which would invent an order) each region becomes its own 0/1 column (**one-hot encoding**).

In the model this is `OneHotEncoder(handle_unknown="ignore")`, fitted on the training set.
"""
        )
    with col_demo:
        demo = df.drop_duplicates("region").head(4)[["country", "region"]]
        encoded = pd.get_dummies(demo["region"], prefix="region", dtype=int)
        st.markdown("**Before**")
        st.dataframe(demo, hide_index=True, width="stretch")
        st.markdown("**After**")
        st.dataframe(pd.concat([demo[["country"]], encoded], axis=1), hide_index=True, width="stretch")

    st.divider()

    # --- 4) Scale check --------------------------------------------------------
    st.subheader("4 · Scale check: is normalization needed?")
    ranges = df[NUMERIC_FEATURES].agg(["min", "median", "max"]).T
    ranges["range (max - min)"] = ranges["max"] - ranges["min"]
    col_table, col_text = st.columns([3, 2])
    with col_table:
        st.dataframe(ranges.round(1).rename(index=LABELS), width="stretch")
    with col_text:
        st.markdown(
            f"""
**Observation:** the scales differ enormously - percentages lie between 0 and 100, while
cereal yield reaches {df['cereal_yield_kg_per_ha'].max():,.0f} kg/ha and fertilizer use
{df['fertilizer_kg_per_ha'].max():,.0f} kg/ha.

**Decision - no normalization:** the model in Tab 5 is a **Random Forest**. Each tree splits one
variable at a time on a threshold ("is employment in agriculture > 30%?"); rescaling a variable
moves the threshold but never changes the split, so the result is the same. Scaling would be
**required for kNN**, which uses distances - there, yields in thousands would drown out all
percentage variables.

**Outliers:** the extreme values (e.g. Faroe Islands, United Arab Emirates) are real reported
statistics, not errors, so they are kept; trees are robust to them.
"""
        )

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
