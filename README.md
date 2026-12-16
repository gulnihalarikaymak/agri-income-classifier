# Can Agriculture Tell a Country's Development Level?

**Classifying World Bank income groups from agricultural indicators** - Term project for *Programming for Data Science*.

| | |
|---|---|
| **Student** | Gül Nihal Arıkaymak |
| **Student number** | 0515230031 |
| **Live app** | https://agri-income-classifier.streamlit.app |
| **Repository** | https://github.com/gulnihalarikaymak/agri-income-classifier |

---

## 1. Problem

As countries develop, people move out of farming and the farms that remain become far more productive. This project asks whether the **structure of a country's agriculture alone** - how many people work in it, how much of the economy it makes up, how much fertilizer is used, how high the yields are - is enough to predict which **World Bank income group** the country belongs to.

**Why it matters today:** agriculture is central to the UN Sustainable Development Goals (SDG 2 - *Zero Hunger*), to food security after recent food-price shocks, and to adaptation to climate change. Agricultural statistics are often available earlier and for more places than reliable income data.

**Who could benefit:** development agencies and NGOs that want a quick, transparent view of where a country's agricultural sector stands compared with income peers; policy makers tracking structural transformation; students and researchers studying the link between farming and development.

## 2. Dataset

| | |
|---|---|
| **File** | `data/agri_income.csv` - 4,437 rows, 207 countries, years 2000-2021 |
| **One row** | one country in one year (e.g. *Turkiye, 2015*) |
| **Target** | `income_group` - World Bank income group: *Low*, *Lower-middle*, *Upper-middle*, *High* |
| **Identifiers (not predictors)** | `country`, `iso3`, `year` |

**Predictors**

| Column | Description | Type | WDI code |
|---|---|---|---|
| `agri_value_added_pct_gdp` | Agriculture, forestry and fishing, value added (% of GDP) | numeric | NV.AGR.TOTL.ZS |
| `agri_employment_pct` | Employment in agriculture (% of total employment) | numeric | SL.AGR.EMPL.ZS |
| `cereal_yield_kg_per_ha` | Cereal yield (kg per hectare) | numeric | AG.YLD.CREL.KG |
| `fertilizer_kg_per_ha` | Fertilizer consumption (kg per hectare of arable land) | numeric | AG.CON.FERT.ZS |
| `arable_land_pct` | Arable land (% of land area) | numeric | AG.LND.ARBL.ZS |
| `agri_land_pct` | Agricultural land (% of land area) | numeric | AG.LND.AGRI.ZS |
| `rural_population_pct` | Rural population (% of total population) | numeric | SP.RUR.TOTL.ZS |
| `food_production_index` | Food production index (2014-2016 = 100) | numeric | AG.PRD.FOOD.XD |
| `region` | World Bank region | categorical | country metadata |

The income group is defined by GNI per capita, so **no income or GDP-per-capita variable is used as a predictor** (that would leak the answer).

**Sources** (World Bank, license [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)):

- World Bank. *World Development Indicators*. Retrieved via the World Bank API v2, December 2026. https://databank.worldbank.org/source/world-development-indicators
- World Bank. *Historical classification by income (OGHIST.xlsx)*, FY23 edition (classifications up to calendar year 2021). https://datahelpdesk.worldbank.org/knowledgebase/articles/906519

The raw downloads are kept in `data/raw/`. `prepare_data.py` merges them into `data/agri_income.csv`: it keeps countries only (no regional aggregates), joins indicators and income groups by country and year, and keeps rows that have the target and at least half of the predictors. Missing predictor values are left in the file on purpose - they are imputed inside the model pipeline.

## 3. What the app does

The interface is available in **English** (default) and **Turkish** - use the *Language / Dil* switch at the top of the sidebar. It has a light and a dark theme: it follows the system setting and can be changed in the ⋮ menu (top right).

| Tab | Content |
|---|---|
| **1 · Data** (Data Overview) | Problem and relevance, sources, rows / target / predictors, preview, data types, `describe()`, class distribution |
| **2 · Charts** (Visualization) | Scatter plot, histogram and box plot (variables selectable), each with an explanation |
| **3 · Preparation** (Pre-processing) | Missing-value detection and median imputation, correlation heatmap, one-hot encoding of `region`, scale check |
| **4 · Key factors** (Feature Importance) | Random Forest importance and Spearman correlation with the target (training set only), interpretation, top-k feature selection experiment |
| **5 · Model** (Classification Model) | Grouped train/test split, leakage-free pipeline, choice of Random Forest, accuracy and error rate, confusion matrix |
| **6 · Try it** (Prediction) | Input form for all predictors, predicted income group with class probabilities |

**Model:** `Pipeline(ColumnTransformer[SimpleImputer(median) for numeric, OneHotEncoder for region] → RandomForestClassifier(n_estimators=200, random_state=42))`.

**Avoiding data leakage:** the data are split with `GroupShuffleSplit(test_size=0.2, random_state=42)` grouped by country, so all years of a country are either in the training set or in the test set. All pre-processing steps are fitted on the training set only, inside the pipeline. No scaler is used because Random Forest is not sensitive to the scale of the variables.

**Result (test set, 42 countries not seen in training):** accuracy **67.0%**, error rate **33.0%**. 97% of the errors are between neighbouring income groups.

## 4. Run the app locally

Requires Python 3.11 or newer.

```bash
git clone https://github.com/gulnihalarikaymak/agri-income-classifier.git
cd agri-income-classifier
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501.

To rebuild `data/agri_income.csv` from the raw files (optional, needs `openpyxl`):

```bash
pip install openpyxl
python prepare_data.py
```

## 5. Repository structure

```
app.py               Streamlit application
prepare_data.py      Builds data/agri_income.csv from the raw World Bank files
requirements.txt     Python packages needed by the app
data/agri_income.csv Dataset used by the app
data/raw/            Raw World Bank downloads (WDI indicators, country metadata, OGHIST.xlsx)
```

## 6. References

**Data**
- World Bank (2026). *World Development Indicators*. https://databank.worldbank.org/source/world-development-indicators - CC BY 4.0
- World Bank. *World Bank Country and Lending Groups - Historical classification by income*. https://datahelpdesk.worldbank.org/knowledgebase/articles/906519 - CC BY 4.0
- World Bank. *API v2 documentation*. https://datahelpdesk.worldbank.org/knowledgebase/articles/889392

**Software and documentation**
- Streamlit documentation: https://docs.streamlit.io
- scikit-learn documentation - `Pipeline`, `ColumnTransformer`, `SimpleImputer`, `OneHotEncoder`, `RandomForestClassifier`, `GroupShuffleSplit`: https://scikit-learn.org/stable/
- pandas documentation: https://pandas.pydata.org/docs/
- Matplotlib documentation: https://matplotlib.org/stable/
- seaborn documentation: https://seaborn.pydata.org

**Background**
- United Nations. *Sustainable Development Goal 2: Zero Hunger*. https://sdgs.un.org/goals/goal2

## 7. AI Use Statement

I used **Claude (Anthropic)** as an AI assistant in this project, in the following parts:

- **Topic and dataset:** discussing possible topics; I chose the topic (agriculture and development level) and the World Bank as the data source.
- **Data preparation:** downloading the World Bank data and writing `prepare_data.py`, which merges the indicators and the income groups.
- **Application code:** writing the skeleton of `app.py`, the train/test split and model pipeline, and the content of all six tabs (charts, tables and the explanation texts).
- **Turkish version:** adding the English / Turkish language switch and translating the interface texts.
- **README:** drafting this README.

**How I checked the output:**
- I checked the merged dataset: class distribution, missing values per column, and the income groups of countries I know (e.g. Turkiye = Upper-middle).
- I verified that no country appears in both the training and the test set, and that all pre-processing steps are fitted on the training set only.
- I compared the explanation texts in the app with the actual numbers shown in the tables and charts; several statements were corrected during this check.
- I ran the app locally and on Streamlit Community Cloud and tested every tab, including the prediction form with different inputs.
- I went through the code of each tab to understand what it does.

The accuracy and error rate reported above are the real results of the model; the data and the test set were not changed to improve them.
