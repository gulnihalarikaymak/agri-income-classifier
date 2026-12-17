# =============================================================================
#  Can farming tell how rich a country is?
#  Classifying World Bank income groups from agricultural indicators
#
#  Run locally:  streamlit run app.py
#  The interface is available in English (default) and Turkish - see t() below.
#  Colours and fonts are set in .streamlit/config.toml.
# =============================================================================

import matplotlib.colors as mpl_colors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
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

# Human-readable names for charts and the prediction form (English / Turkish)
LABELS_EN = {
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
LABELS_TR = {
    "agri_value_added_pct_gdp": "Tarımın katma değeri (GSYİH'nin %'si)",
    "agri_employment_pct": "Tarımdaki istihdam (toplamın %'si)",
    "cereal_yield_kg_per_ha": "Tahıl verimi (kg/hektar)",
    "fertilizer_kg_per_ha": "Gübre kullanımı (kg/ha ekilebilir arazi)",
    "arable_land_pct": "Ekilebilir arazi (arazinin %'si)",
    "agri_land_pct": "Tarım arazisi (arazinin %'si)",
    "rural_population_pct": "Kırsal nüfus (toplamın %'si)",
    "food_production_index": "Gıda üretim endeksi (2014-2016 = 100)",
    "region": "Dünya Bankası bölgesi",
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
# Class names stay in the official World Bank English terms (they are the values in the data);
# the Turkish names are only shown as an explanation.
CLASS_TR = {"Low": "Düşük", "Lower-middle": "Alt-orta", "Upper-middle": "Üst-orta", "High": "Yüksek"}

st.set_page_config(page_title="Farming & Development", layout="wide")

# --- Colours: from soil (poor) to ripe crop (rich) - same values as .streamlit/config.toml ---
# The page has a light and a dark theme. Charts are images, so they are drawn in the colours of
# the theme the visitor currently sees (st.context.theme; "light" until the browser has reported it).
THEMES = {
    "light": {
        "text": "#2B2419", "muted": "#6B6455", "bg": "#F7F8F3", "border": "#D5DACB",
        "classes": ["#7A4E2D", "#C9A66B", "#93B86E", "#2F5D3A"],
        "on_classes": ["#FFFFFF", "#2B2419", "#2B2419", "#FFFFFF"],
    },
    "dark": {
        "text": "#E8E4D6", "muted": "#A9A493", "bg": "#191D16", "border": "#3A4234",
        "classes": ["#B07A4F", "#D9B77E", "#A5C97F", "#5E9A5F"],
        "on_classes": ["#191D16"] * 4,
    },
}
THEME = THEMES["dark" if st.context.theme.type == "dark" else "light"]

SOIL_TEXT = THEME["text"]
MUTED_TEXT = THEME["muted"]
FIELD_BG = THEME["bg"]
BORDER = THEME["border"]
BARK, _, CROP, FOREST = THEME["classes"]   # brown = low income ... green = high income
PALETTE = dict(zip(CLASS_ORDER, THEME["classes"]))
# Text colour that stays readable on each class colour
ON_CLASS = dict(zip(CLASS_ORDER, THEME["on_classes"]))
# Soft green background for the author box in the sidebar
AUTHOR_TINT = "rgba({}, {}, {}, 0.14)".format(*(int(v * 255) for v in mpl_colors.to_rgb(FOREST)))
GREENS = sns.blend_palette([FIELD_BG, FOREST], as_cmap=True)              # confusion matrix
BROWN_GREEN = sns.blend_palette([BARK, FIELD_BG, FOREST], as_cmap=True)  # correlation (-1 ... +1)

# One quiet style for every Matplotlib chart, matching the page
plt.rcParams.update({
    "figure.facecolor": FIELD_BG,
    "axes.facecolor": FIELD_BG,
    "savefig.facecolor": FIELD_BG,
    "axes.edgecolor": BORDER,
    "axes.labelcolor": SOIL_TEXT,
    "axes.titlecolor": SOIL_TEXT,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": MUTED_TEXT,
    "ytick.color": MUTED_TEXT,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.frameon": False,
    "legend.fontsize": 8,
    "text.color": SOIL_TEXT,
    "font.family": "sans-serif",
})

# Small CSS additions: only for the introduction strip
st.markdown(
    """
<style>
.fields {display: grid; grid-template-columns: repeat(4, 1fr); gap: 4px; margin: 0.4rem 0 0.6rem 0;}
@media (max-width: 900px) {.fields {grid-template-columns: repeat(2, 1fr);}}
.field {padding: 0.9rem 1rem 0.8rem 1rem; border-radius: 0.4rem;}
.field .share {font-family: "Bitter", serif; font-size: 2.1rem; font-weight: 700; line-height: 1.1;}
.field .group {font-size: 0.9rem; margin-top: 0.2rem;}
.fields-note {opacity: 0.75; font-size: 0.85rem; margin-bottom: 1.2rem;}

/* Sidebar */
.sb-title {font-family: "Bitter", serif; font-size: 1.35rem; font-weight: 700; line-height: 1.2;}
.sb-sub {font-size: 0.85rem; opacity: 0.75; margin: 0.25rem 0 0.4rem 0;}
.sb-label {font-size: 0.85rem; opacity: 0.75;}
.sb-acc {font-family: "Bitter", serif; font-size: 2.6rem; font-weight: 700; line-height: 1.05;}
.sb-err {font-size: 0.95rem; margin: 0.2rem 0 0.5rem 0;}
.sb-key {display: grid; grid-template-columns: repeat(4, 1fr); gap: 3px; margin-top: 0.35rem;}
.sb-key div {height: 0.7rem; border-radius: 0.2rem;}
.sb-key-labels {display: flex; justify-content: space-between; font-size: 0.8rem;
                opacity: 0.8; margin-top: 0.25rem;}
.sb-author {font-size: 0.95rem; line-height: 1.5; margin-top: 0.8rem; padding: 0.7rem 0.85rem;
             border-radius: 0.4rem; border-left: 4px solid var(--sb-accent); background: var(--sb-tint);}
.sb-author .name {font-family: "Bitter", serif; font-size: 1.1rem; font-weight: 700; display: block;}
</style>
""",
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Language: the selector is the first element of the sidebar
# -----------------------------------------------------------------------------
with st.sidebar:
    # The title comes before the selector, so it reads the language chosen in the previous run
    _tr = st.session_state.get("lang") == "TR"
    st.markdown(
        "<div class='sb-title'>" + ("Tarım ve Kalkınma" if _tr else "Farming & Development") + "</div>"
        "<div class='sb-sub'>" + ("Tarım göstergelerinden Dünya Bankası gelir grubu tahmini" if _tr
                                  else "Predicting World Bank income groups from agriculture") + "</div>"
        f"<div class='sb-author' style='--sb-accent:{FOREST};--sb-tint:{AUTHOR_TINT}'>"
        + ("Hazırlayan" if _tr else "Prepared by")
        + "<span class='name'>Gül Nihal Arıkaymak</span>"
        + ("Öğrenci numarası" if _tr else "Student number") + " 0515230031<br>"
        "<span style='opacity:0.75'>" + ("Dönem projesi" if _tr else "Term project")
        + ", Programming for Data Science</span></div>",
        unsafe_allow_html=True,
    )
    st.divider()
    lang = st.radio("Language / Dil", ["EN", "TR"], horizontal=True, key="lang")


def t(en: str, tr: str) -> str:
    """Return the text in the selected language."""
    return tr if lang == "TR" else en


def lab(col: str) -> str:
    """Readable name of a column in the selected language."""
    return (LABELS_TR if lang == "TR" else LABELS_EN)[col]


def lab_short(col: str) -> str:
    """Readable name without the unit in brackets (for compact charts)."""
    return lab(col).split(" (")[0]


def fmt_pct(x: float, digits: int = 1) -> str:
    """Percentage in the local style: 67.0% (EN) / %67,0 (TR)."""
    if lang == "TR":
        return "%" + f"{x * 100:.{digits}f}".replace(".", ",")
    return f"{x:.{digits}%}"


def num(x: float, digits: int = 1) -> str:
    """Number in the local style: 1,234.5 (EN) / 1.234,5 (TR)."""
    s = f"{x:,.{digits}f}"
    return s.replace(",", "§").replace(".", ",").replace("§", ".") if lang == "TR" else s


def class_name(c: str) -> str:
    """Income group as shown to the reader."""
    return t(f"{c} income", f"{c} ({CLASS_TR[c]})")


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
n_test_countries = df.loc[X_test.index, "iso3"].nunique()


# -----------------------------------------------------------------------------
# Sidebar - model performance stays visible on every tab
# -----------------------------------------------------------------------------
with st.sidebar:
    st.divider()
    st.subheader(t("How reliable is the model?", "Model ne kadar güvenilir?"))
    st.markdown(
        f"<div class='sb-label'>{t('Accuracy', 'Doğruluk')}</div>"
        f"<div class='sb-acc'>{fmt_pct(accuracy)}</div>"
        f"<div class='sb-err'>{t('Error rate', 'Hata oranı')}: <b>{fmt_pct(error_rate)}</b></div>",
        unsafe_allow_html=True,
    )
    st.caption(t(
        f"Share of correct guesses for {n_test_countries} countries the model never saw during training "
        "(Random Forest, test set).",
        f"Modelin eğitimde hiç görmediği {n_test_countries} ülke için doğru tahmin oranı "
        "(Random Forest, test seti).",
    ))

    # Colour key: every chart uses the same four colours
    st.divider()
    st.markdown(
        f"<div class='sb-label'>{t('Colours in the charts', 'Grafiklerdeki renkler')}</div>"
        "<div class='sb-key'>" + "".join(f"<div style='background:{PALETTE[c]}'></div>" for c in CLASS_ORDER) + "</div>"
        f"<div class='sb-key-labels'><span>{t('Low income', 'Düşük gelir')}</span>"
        f"<span>{t('High income', 'Yüksek gelir')}</span></div>",
        unsafe_allow_html=True,
    )



# -----------------------------------------------------------------------------
# Introduction - the one thing a first-time visitor should see
# -----------------------------------------------------------------------------
st.title(t("Can farming tell how rich a country is?", "Tarım, bir ülkenin ne kadar zengin olduğunu söyleyebilir mi?"))
st.markdown(t(
    f"A model trained on World Bank data from {df['iso3'].nunique()} countries ({df['year'].min()}-{df['year'].max()}) "
    "looks only at agriculture - how many people farm, how much fertilizer they use, how much grain they "
    "harvest - and guesses the country's income group.",
    f"{df['iso3'].nunique()} ülkenin Dünya Bankası verileriyle ({df['year'].min()}-{df['year'].max()}) eğitilen bir model "
    "yalnızca tarıma bakıyor - kaç kişinin tarımla geçindiğine, ne kadar gübre kullanıldığına, ne kadar tahıl "
    "hasat edildiğine - ve ülkenin gelir grubunu tahmin ediyor.",
))

farm_share = df.groupby(TARGET)["agri_employment_pct"].median().reindex(CLASS_ORDER) / 100
fields_html = "".join(
    f"<div class='field' style='background:{PALETTE[c]};color:{ON_CLASS[c]}'>"
    f"<div class='share'>{fmt_pct(farm_share[c], 0)}</div><div class='group'>{class_name(c)}</div></div>"
    for c in CLASS_ORDER
)
st.markdown(f"<div class='fields'>{fields_html}</div>", unsafe_allow_html=True)
st.markdown(
    "<div class='fields-note'>" + t(
        "Share of workers employed in agriculture, median per income group. The richer the country, the fewer people farm.",
        "Tarımda çalışanların payı, gelir grubu başına medyan. Ülke zenginleştikçe tarımla geçinen insan sayısı azalıyor.",
    ) + "</div>",
    unsafe_allow_html=True,
)
st.markdown(t(
    "The tabs follow the analysis step by step. To try the model yourself, open **6. Try it**.",
    "Sekmeler analizi adım adım izliyor. Modeli kendiniz denemek için **6. Dene** sekmesini açın.",
))

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    t("1. Data", "1. Veri"),
    t("2. Charts", "2. Grafikler"),
    t("3. Preparation", "3. Hazırlık"),
    t("4. Key factors", "4. Önemli etkenler"),
    t("5. Model", "5. Model"),
    t("6. Try it", "6. Dene"),
])

# =============================================================================
# TAB 1 - Data Overview
# =============================================================================
with tab1:
    st.header(t("The data", "Veri"))

    col_text, col_src = st.columns([3, 2], gap="large")
    with col_text:
        st.markdown(t(
            """
**The question.** As countries develop, people leave farming and the remaining farms become far more
productive. Is this structure of agriculture alone enough to tell a country's World Bank income group?

**Why it matters.** Agriculture is central to the UN goal *Zero Hunger* (SDG 2), to food security after
recent food-price shocks and to climate adaptation. Farm statistics are often available earlier and
for more countries than reliable income data.

**Who could use it.** Development agencies and NGOs comparing a country's farm sector with its income
peers, policy makers tracking structural change, and students of development.
""",
            """
**Soru.** Ülkeler geliştikçe insanlar tarımdan ayrılır, kalan tarım işletmeleri ise çok daha verimli
hâle gelir. Tarımın bu yapısı tek başına bir ülkenin Dünya Bankası gelir grubunu söylemeye yeter mi?

**Neden önemli.** Tarım; BM'nin *Açlığa Son* hedefinin (SKA 2), son gıda fiyatı şoklarından sonra
gıda güvenliğinin ve iklime uyumun merkezinde. Tarım istatistikleri çoğu zaman güvenilir gelir
verilerinden daha erken ve daha fazla ülke için elde edilebiliyor.

**Kimin işine yarar.** Bir ülkenin tarım sektörünü benzer gelirli ülkelerle karşılaştıran kalkınma
kuruluşları ve sivil toplum kuruluşları, yapısal dönüşümü izleyen politika yapıcılar ve kalkınma
konusunu çalışan öğrenciler.
""",
        ))
    with col_src:
        st.markdown(t(
            """
**Dataset.** *Agriculture and income groups, 2000-2021* (`data/agri_income.csv`), built for this project

**Source.** World Bank, licensed CC BY 4.0
-[World Development Indicators](https://databank.worldbank.org/source/world-development-indicators) - the predictors
- [Historical income classification](https://datahelpdesk.worldbank.org/knowledgebase/articles/906519) - the target

Both were merged with `prepare_data.py` (see the GitHub repository).
""",
            """
**Veri seti.** *Tarım ve gelir grupları, 2000-2021* (`data/agri_income.csv`), bu proje için oluşturuldu

**Kaynak.** Dünya Bankası, CC BY 4.0 lisanslı
-[World Development Indicators](https://databank.worldbank.org/source/world-development-indicators) - tahmin değişkenleri
- [Gelire göre tarihsel sınıflandırma](https://datahelpdesk.worldbank.org/knowledgebase/articles/906519) - hedef

İkisi `prepare_data.py` ile birleştirildi (GitHub reposuna bakınız).
""",
        ))

    st.subheader(t("What is in a row", "Bir satırda ne var"))
    st.markdown(t(
        """
Each row is **one country in one year**, for example Türkiye in 2015. The **target** is `income_group`,
the World Bank income group of that year: *Low*, *Lower-middle*, *Upper-middle* or *High*. Because the
groups are defined by income per person, no income variable is used as a predictor - that would give
the answer away. `country`, `iso3` and `year` only identify the row. The nine **predictors** are:
""",
        """
Her satır **bir ülkenin bir yılıdır**, örneğin 2015'teki Türkiye. **Hedef** `income_group`, yani o
yılın Dünya Bankası gelir grubu. Sınıflar veride resmî İngilizce adlarıyla geçer: *Low* (düşük),
*Lower-middle* (alt-orta), *Upper-middle* (üst-orta), *High* (yüksek). Gruplar kişi başına gelire göre
belirlendiği için hiçbir gelir değişkeni tahmin değişkeni olarak kullanılmaz - bu cevabı ele verirdi.
`country`, `iso3` ve `year` yalnızca satırı tanımlar. Dokuz **tahmin değişkeni** şunlar:
""",
    ))
    predictors_table = pd.DataFrame({
        t("column", "sütun"): FEATURES,
        t("meaning", "anlamı"): [lab(c) for c in FEATURES],
        t("type", "tür"): [t("numeric", "sayısal")] * len(NUMERIC_FEATURES)
                          + [t("categorical", "kategorik")] * len(CATEGORICAL_FEATURES),
        t("WDI code", "WDI kodu"): [WDI_CODES.get(c, t("country metadata", "ülke bilgisi")) for c in FEATURES],
    })
    st.dataframe(predictors_table, hide_index=True, width="stretch")

    st.subheader(t("A first look", "İlk bakış"))
    c1, c2, c3 = st.columns(3)
    c1.metric(t("Rows", "Satır"), num(df.shape[0], 0))
    c2.metric(t("Columns", "Sütun"), df.shape[1])
    c3.metric(t("Countries", "Ülke"), df["iso3"].nunique())
    # A fixed random sample: the file is sorted by country, so head() would show only Afghanistan
    st.dataframe(df.sample(20, random_state=RANDOM_STATE).sort_values(["country", "year"]), width="stretch")
    st.caption(t("20 random rows from the dataset. Empty cells (None) are missing values; they are filled in step 3.",
                 "Veri setinden rastgele 20 satır. Boş hücreler (None) eksik değerlerdir; 3. adımda doldurulurlar."))

    col_types, col_desc = st.columns([1, 3])
    with col_types:
        st.markdown(t("**Data types**", "**Veri tipleri**"))
        st.dataframe(df.dtypes.astype(str).rename("dtype"), width="stretch")
    with col_desc:
        st.markdown(t("**Summary statistics** (`describe()`)", "**Özet istatistikler** (`describe()`)"))
        st.dataframe(df[NUMERIC_FEATURES].describe().T.round(2), width="stretch")

    st.subheader(t("How many rows per income group", "Gelir grubu başına satır sayısı"))
    counts = df[TARGET].value_counts().reindex(CLASS_ORDER)
    col_chart, col_text = st.columns([2, 1], gap="large")
    with col_chart:
        fig, ax = plt.subplots(figsize=(6, 3.2))
        ax.bar(counts.index, counts.values, color=[PALETTE[c] for c in counts.index], width=0.65)
        for i, v in enumerate(counts.values):
            ax.text(i, v + 15, num(v, 0), ha="center", fontsize=9)
        ax.set_title(t("Country-years per income group", "Gelir grubuna göre ülke-yıl sayısı"))
        ax.set_ylabel(t("Rows", "Satır"))
        st.pyplot(fig)
        plt.close(fig)
    with col_text:
        st.dataframe(
            pd.DataFrame({t("rows", "satır"): counts,
                          t("share", "pay"): (counts / counts.sum()).map(fmt_pct)}),
            width="stretch",
        )
        st.markdown(t(
            f"The groups are fairly balanced (21% to 30% each), so accuracy is a fair measure. Always "
            f"guessing the largest group would be right only {fmt_pct(counts.max() / counts.sum(), 0)} of the time.",
            f"Gruplar oldukça dengeli (her biri %21 ile %30 arasında), bu yüzden doğruluk adil bir ölçü. "
            f"Her zaman en büyük grubu tahmin etmek yalnızca {fmt_pct(counts.max() / counts.sum(), 0)} oranında doğru olurdu.",
        ))

# =============================================================================
# TAB 2 - Visualization (at least 2 chart types, explanation beside EVERY chart)
# =============================================================================
with tab2:
    st.header(t("Charts", "Grafikler"))
    st.markdown(t(
        "Brown means low income, green means high income. Pick other indicators from the menus; "
        "the text next to each chart updates with your choice.",
        "Kahverengi düşük geliri, yeşil yüksek geliri gösterir. Menülerden başka göstergeler seçebilirsiniz; "
        "her grafiğin yanındaki metin seçiminize göre güncellenir.",
    ))

    # One sentence on what each indicator tells us - used in the explanations below
    VAR_NOTES_EN = {
        "agri_value_added_pct_gdp": "In poorer economies farming is a large part of output; as other sectors grow, its share shrinks.",
        "agri_employment_pct": "Workers leave farming as a country gets richer - the classic sign of structural change.",
        "cereal_yield_kg_per_ha": "Higher yields come from better seeds, machinery, irrigation and fertilizer, which richer countries can afford.",
        "fertilizer_kg_per_ha": "Fertilizer costs money, so its use rises with income; a few tiny economies (Faroe Islands, Singapore) report extreme values.",
        "arable_land_pct": "This mostly reflects geography rather than development.",
        "agri_land_pct": "This includes pasture and depends mostly on geography.",
        "rural_population_pct": "Richer countries are more urban, so fewer people live in rural areas.",
        "food_production_index": "This index measures growth since 2014-2016 within a country, not its level of development.",
    }
    VAR_NOTES_TR = {
        "agri_value_added_pct_gdp": "Yoksul ekonomilerde tarım üretimin büyük kısmıdır; diğer sektörler büyüdükçe payı küçülür.",
        "agri_employment_pct": "Ülke zenginleştikçe çalışanlar tarımdan ayrılır - yapısal dönüşümün klasik işareti.",
        "cereal_yield_kg_per_ha": "Yüksek verim; iyi tohum, makine, sulama ve gübreden gelir, bunlara zengin ülkeler daha kolay ulaşır.",
        "fertilizer_kg_per_ha": "Gübre parayla alınır, bu yüzden kullanımı gelirle artar; birkaç çok küçük ekonomi (Faroe Adaları, Singapur) aşırı değerler bildirir.",
        "arable_land_pct": "Bu değişken gelişmişlikten çok coğrafyayı yansıtır.",
        "agri_land_pct": "Meraları da kapsar ve büyük ölçüde coğrafyaya bağlıdır.",
        "rural_population_pct": "Zengin ülkeler daha kentlidir, bu yüzden kırsalda daha az insan yaşar.",
        "food_production_index": "Bu endeks gelişmişlik düzeyini değil, ülkenin 2014-2016'dan bu yana büyümesini ölçer.",
    }
    VAR_NOTES = VAR_NOTES_TR if lang == "TR" else VAR_NOTES_EN

    def class_medians(col: str) -> pd.Series:
        return df.groupby(TARGET)[col].median().reindex(CLASS_ORDER)

    # --- Scatter plot ----------------------------------------------------------
    st.subheader(t("Two indicators at once (scatter plot)", "İki gösterge birlikte (saçılım grafiği)"))
    s1, s2, s3 = st.columns([2, 2, 1])
    x_var = s1.selectbox(t("Horizontal axis", "Yatay eksen"), NUMERIC_FEATURES,
                         index=NUMERIC_FEATURES.index("agri_employment_pct"), format_func=lab, key=f"scatter_x_{lang}")
    y_var = s2.selectbox(t("Vertical axis", "Dikey eksen"), NUMERIC_FEATURES,
                         index=NUMERIC_FEATURES.index("cereal_yield_kg_per_ha"), format_func=lab, key=f"scatter_y_{lang}")
    log_y = s3.checkbox(t("Log scale", "Log ölçek"), value=True, key="scatter_log",
                        help=t("Spreads out values that range over several orders of magnitude.",
                               "Çok geniş aralıkta değişen değerleri okunur hâle getirir."))

    col_chart, col_text = st.columns([2, 1], gap="large")
    with col_chart:
        fig, ax = plt.subplots(figsize=(7, 4.3))
        sns.scatterplot(data=df, x=x_var, y=y_var, hue=TARGET, hue_order=CLASS_ORDER,
                        palette=PALETTE, s=13, alpha=0.65, edgecolor=None, ax=ax)
        if log_y:
            ax.set_yscale("log")
        ax.set_title(f"{lab_short(y_var)} / {lab_short(x_var)}")
        ax.set_xlabel(lab(x_var))
        ax.set_ylabel(lab(y_var) + (t(", log scale", ", log ölçek") if log_y else ""))
        ax.legend(title=t("Income group", "Gelir grubu"), title_fontsize=8)
        st.pyplot(fig)
        plt.close(fig)
    with col_text:
        rho = df[[x_var, y_var]].corr(method="spearman").iloc[0, 1]
        st.markdown(t(
            f"""
Each dot is one country in one year; the Spearman correlation of the two indicators is **{rho:.2f}**.
{VAR_NOTES[x_var]} {VAR_NOTES[y_var]}

Where the colours form separate bands, these two indicators already split the income groups; where
they mix - usually the two middle groups - the model will find it hardest.
""",
            f"""
Her nokta bir ülkenin bir yılıdır; iki gösterge arasındaki Spearman korelasyonu **{num(rho, 2)}**.
{VAR_NOTES[x_var]} {VAR_NOTES[y_var]}

Renklerin ayrı bantlar oluşturduğu yerde bu iki gösterge gelir gruplarını zaten ayırıyor; karıştıkları
yerde - genellikle iki orta grupta - model en çok zorlanacak.
""",
        ))

    st.divider()

    # --- Histogram -------------------------------------------------------------
    st.subheader(t("How one indicator is spread (histogram)", "Bir göstergenin dağılımı (histogram)"))
    h1, h2 = st.columns([3, 1])
    hist_var = h1.selectbox(t("Indicator", "Gösterge"), NUMERIC_FEATURES,
                            index=NUMERIC_FEATURES.index("fertilizer_kg_per_ha"), format_func=lab, key=f"hist_var_{lang}")
    clip = h2.checkbox(t("Hide top 1%", "En üst %1'i gizle"), value=True, key="hist_clip",
                       help=t("Zooms in by leaving out the most extreme values.", "En uç değerleri dışarıda bırakarak yakınlaştırır."))

    col_chart, col_text = st.columns([2, 1], gap="large")
    values = df[hist_var].dropna()
    shown = values[values <= values.quantile(0.99)] if clip else values
    with col_chart:
        fig, ax = plt.subplots(figsize=(7, 3.8))
        ax.hist(shown, bins=40, color=CROP, edgecolor=FIELD_BG)
        ax.axvline(values.median(), color=FOREST, linestyle="-", linewidth=1.5,
                   label=f"{t('median', 'medyan')} {num(values.median())}")
        ax.axvline(values.mean(), color=BARK, linestyle="--", linewidth=1.5,
                   label=f"{t('mean', 'ortalama')} {num(values.mean())}")
        ax.set_title(lab_short(hist_var))
        ax.set_xlabel(lab(hist_var))
        ax.set_ylabel(t("Country-years", "Ülke-yıl"))
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)
    with col_text:
        skew = values.skew()
        if skew > 1:
            shape = t("strongly right-skewed", "güçlü biçimde sağa çarpık")
        elif skew > 0.5:
            shape = t("moderately right-skewed", "orta düzeyde sağa çarpık")
        elif skew > -0.5:
            shape = t("roughly symmetric", "yaklaşık simetrik")
        else:
            shape = t("left-skewed", "sola çarpık")
        far_above = values.mean() > 1.2 * values.median()
        st.markdown(t(
            f"""
The bars show how often each value occurs; the distribution is **{shape}** (skewness {skew:.2f}), with
the mean ({num(values.mean())}) {'well above' if far_above else 'close to'} the median ({num(values.median())})
and a largest value of {num(values.max())}. {VAR_NOTES[hist_var]}

Skew and extreme values are why gaps are filled with the **median** (step 3); Random Forest is not
disturbed by them, because it only compares values with thresholds.
""",
            f"""
Çubuklar her değerin ne sıklıkla görüldüğünü gösterir; dağılım **{shape}** (çarpıklık {num(skew, 2)}),
ortalama ({num(values.mean())}) medyanın ({num(values.median())}) {'oldukça üstünde' if far_above else 'yakınında'}
ve en büyük değer {num(values.max())}. {VAR_NOTES[hist_var]}

Çarpıklık ve uç değerler, boşlukların **medyanla** doldurulmasının nedeni (3. adım); Random Forest bunlardan
etkilenmez, çünkü değerleri yalnızca eşiklerle karşılaştırır.
""",
        ))

    st.divider()

    # --- Box plot --------------------------------------------------------------
    st.subheader(t("One indicator across income groups (box plot)", "Bir göstergenin gelir gruplarına göre karşılaştırması (kutu grafiği)"))
    b1, b2 = st.columns([3, 1])
    box_var = b1.selectbox(t("Indicator", "Gösterge"), NUMERIC_FEATURES,
                           index=NUMERIC_FEATURES.index("agri_employment_pct"), format_func=lab, key=f"box_var_{lang}")
    box_log = b2.checkbox(t("Log scale", "Log ölçek"), value=False, key="box_log")

    col_chart, col_text = st.columns([2, 1], gap="large")
    with col_chart:
        fig, ax = plt.subplots(figsize=(7, 3.8))
        sns.boxplot(data=df, x=TARGET, y=box_var, hue=TARGET, order=CLASS_ORDER, hue_order=CLASS_ORDER,
                    palette=PALETTE, fliersize=2, linewidth=1, legend=False, ax=ax,
                    flierprops={"markerfacecolor": MUTED_TEXT, "markeredgecolor": MUTED_TEXT, "alpha": 0.5})
        if box_log:
            ax.set_yscale("log")
        ax.set_title(t(f"{lab_short(box_var)} by income group", f"Gelir grubuna göre {lab_short(box_var).lower()}"))
        ax.set_xlabel(t("Income group", "Gelir grubu"))
        ax.set_ylabel(lab(box_var) + (t(", log scale", ", log ölçek") if box_log else ""))
        st.pyplot(fig)
        plt.close(fig)
    with col_text:
        med = class_medians(box_var)
        monotonic = med.is_monotonic_increasing or med.is_monotonic_decreasing
        ratio = med.max() / max(med.min(), 1e-9)  # how far apart the extreme groups are
        if monotonic and ratio >= 3:
            verdict = t("The medians change steadily and strongly from low to high income and the extreme groups "
                        "barely overlap: a **strong predictor**, though overlapping neighbouring boxes mean some mistakes.",
                        "Medyanlar düşükten yüksek gelire doğru düzenli ve güçlü biçimde değişiyor, uç gruplar "
                        "neredeyse hiç örtüşmüyor: **güçlü bir tahmin değişkeni**; yine de komşu kutuların örtüşmesi "
                        "bazı hatalar demek.")
        elif monotonic and ratio >= 1.5:
            verdict = t("The medians change steadily but moderately and the boxes overlap a lot: a **moderate "
                        "predictor** that helps mainly together with others.",
                        "Medyanlar düzenli ama orta düzeyde değişiyor ve kutular çok örtüşüyor: esas olarak "
                        "diğerleriyle birlikte işe yarayan **orta düzeyde bir tahmin değişkeni**.")
        else:
            verdict = t("The differences between the groups are small and the boxes overlap heavily: on its own a "
                        "**weak predictor**.",
                        "Gruplar arasındaki farklar küçük ve kutular büyük ölçüde örtüşüyor: tek başına "
                        "**zayıf bir tahmin değişkeni**.")
        medians_text = ", ".join(f"{c} {num(v)}" for c, v in med.items())
        st.markdown(t(
            f"""
Each box holds the middle half of a group (line = median, dots = outliers); medians: {medians_text}.
{VAR_NOTES[box_var]}

{verdict}
""",
            f"""
Her kutu bir grubun ortadaki yarısını içerir (çizgi = medyan, noktalar = aykırı değerler); medyanlar: {medians_text}.
{VAR_NOTES[box_var]}

{verdict}
""",
        ))

# =============================================================================
# TAB 3 - Pre-processing (demonstration on the whole data is allowed here)
# =============================================================================
with tab3:
    st.header(t("Preparing the data", "Verinin hazırlanması"))
    st.markdown(t(
        "Three steps make the data ready for the model, and one check decides whether a fourth is needed. "
        "They are shown here on the whole dataset; in the model they run inside a pipeline that learns only "
        "from the training data (see step 5), so no information from the test countries leaks in.",
        "Üç adım veriyi model için hazırlıyor, bir kontrol de dördüncü bir adımın gerekip gerekmediğine karar "
        "veriyor. Burada veri setinin tamamı üzerinde gösteriliyorlar; modelde ise yalnızca eğitim verisinden "
        "öğrenen bir pipeline içinde çalışıyorlar (5. adıma bakınız), böylece test ülkelerinden bilgi sızmıyor.",
    ))

    # --- Missing values --------------------------------------------------------
    st.subheader(t("Filling missing values with the median", "Eksik değerleri medyanla doldurma"))
    missing = pd.DataFrame({
        t("missing", "eksik"): df[FEATURES].isna().sum(),
        t("share", "pay"): df[FEATURES].isna().mean().map(fmt_pct),
    })
    rows_with_gaps = int(df[FEATURES].isna().any(axis=1).sum())
    share_with_gaps = int(df[FEATURES].isna().any(axis=1).mean() * 100)
    col_before, col_text = st.columns([1, 1], gap="large")
    with col_before:
        st.dataframe(missing, width="stretch")
    with col_text:
        st.markdown(t(
            f"""
{num(rows_with_gaps, 0)} of {num(len(df), 0)} rows miss at least one value, because not every country
reports every indicator every year. Dropping them would lose {share_with_gaps}% of the data.

The gaps are filled with the **median** of each column. Several indicators are strongly skewed
(see the histogram in step 2), and the median, unlike the mean, is not pulled up by a few extreme
countries. `region` has no gaps. The same filling is applied to empty fields in step 6.
""",
            f"""
{num(len(df), 0)} satırın {num(rows_with_gaps, 0)} tanesinde en az bir değer eksik, çünkü her ülke her
göstergeyi her yıl bildirmiyor. Bu satırları silmek verinin %{share_with_gaps} kadarını kaybetmek olurdu.

Boşluklar her sütunun **medyanıyla** dolduruluyor. Birçok gösterge güçlü biçimde çarpık (2. adımdaki
histograma bakınız) ve medyan, ortalamanın aksine, birkaç uç ülke tarafından yukarı çekilmiyor.
`region` sütununda boşluk yok. Aynı doldurma 6. adımdaki boş alanlara da uygulanıyor.
""",
        ))

    demo_imputer = SimpleImputer(strategy="median")
    imputed = pd.DataFrame(demo_imputer.fit_transform(df[NUMERIC_FEATURES]), columns=NUMERIC_FEATURES)
    example_rows = df.index[df[NUMERIC_FEATURES].isna().any(axis=1)][:5]
    col_b, col_a = st.columns(2)
    with col_b:
        st.markdown(t("**Before**", "**Önce**"))
        st.dataframe(df.loc[example_rows, ["country", "year"] + NUMERIC_FEATURES[:4]], width="stretch")
    with col_a:
        st.markdown(t("**After**", "**Sonra**"))
        st.dataframe(
            pd.concat([df.loc[example_rows, ["country", "year"]], imputed.loc[example_rows, NUMERIC_FEATURES[:4]].round(1)], axis=1),
            width="stretch",
        )
    std_changes = ", ".join(f"{lab_short(c)} {num(df[c].std())} → {num(imputed[c].std())}"
                            for c in ["cereal_yield_kg_per_ha", "agri_employment_pct"])
    st.caption(t(
        f"The medians stay the same; standard deviations shrink a little because the filled values sit in the centre: {std_changes}.",
        f"Medyanlar aynı kalıyor; doldurulan değerler merkezde yer aldığı için standart sapmalar biraz küçülüyor: {std_changes}.",
    ))

    st.divider()

    # --- Correlation analysis ----------------------------------------------
    st.subheader(t("Which indicators move together (correlation)", "Hangi göstergeler birlikte hareket ediyor (korelasyon)"))
    corr = df[NUMERIC_FEATURES].corr()
    col_chart, col_text = st.columns([3, 2], gap="large")
    with col_chart:
        fig, ax = plt.subplots(figsize=(7, 5.3))
        short = [lab_short(c) for c in NUMERIC_FEATURES]
        sns.heatmap(corr, annot=True, fmt=".2f", cmap=BROWN_GREEN, vmin=-1, vmax=1, linewidths=1, linecolor=FIELD_BG,
                    xticklabels=short, yticklabels=short, ax=ax, annot_kws={"size": 8},
                    cbar_kws={"shrink": 0.7})
        ax.set_title(t("Pearson correlation between the numeric indicators",
                       "Sayısal göstergeler arasındaki Pearson korelasyonu"))
        plt.setp(ax.get_xticklabels(), rotation=40, ha="right")
        st.pyplot(fig)
        plt.close(fig)
    with col_text:
        pairs = (corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack()
                 .sort_values(key=abs, ascending=False).head(4))
        st.dataframe(
            pd.DataFrame({t("strongest pairs", "en güçlü çiftler"): [f"{lab_short(a)} ↔ {lab_short(b)}" for a, b in pairs.index],
                          "r": pairs.values.round(2)}),
            hide_index=True, width="stretch",
        )
        st.markdown(t(
            """
Agriculture's share of GDP, employment in agriculture and rural population form a closely related
group (r 0.67 to 0.80): all three measure how agrarian an economy is. Fertilizer use and cereal yield
are moderately related, while the land-use indicators hardly relate to anything.

No pair is so close (|r| > 0.9) that one indicator just copies another, so all are kept. Random Forest
handles related inputs well, but they share importance in step 4.
""",
            """
Tarımın GSYİH payı, tarımdaki istihdam ve kırsal nüfus yakından ilişkili bir grup oluşturuyor
(r 0,67 ile 0,80 arası): üçü de bir ekonominin ne kadar tarıma dayalı olduğunu ölçüyor. Gübre kullanımı
ile tahıl verimi orta düzeyde ilişkili; arazi kullanımı göstergeleri ise neredeyse hiçbir şeyle ilişkili değil.

Hiçbir çift, birinin diğerini kopyaladığı kadar yakın değil (|r| > 0,9), bu yüzden hepsi tutuluyor.
Random Forest ilişkili girdilerle iyi çalışır, ama bunlar 4. adımda önemi aralarında paylaşır.
""",
        ))

    st.divider()

    # --- Encoding --------------------------------------------------------------
    st.subheader(t("Turning regions into numbers (one-hot encoding)", "Bölgeleri sayıya çevirme (one-hot encoding)"))
    col_text, col_demo = st.columns([1, 2], gap="large")
    with col_text:
        st.markdown(t(
            f"""
`region` is text with {df['region'].nunique()} categories, but the model needs numbers. Regions have no
natural order, so numbering them 1, 2, 3 would invent one. Instead each region gets its own 0/1 column.
In the model this is `OneHotEncoder(handle_unknown="ignore")`, fitted on the training data.
""",
            f"""
`region`, {df['region'].nunique()} kategorili bir metin sütunu; ama model sayı ister. Bölgelerin doğal bir
sırası yoktur, bu yüzden onları 1, 2, 3 diye numaralandırmak olmayan bir sıra uydururdu. Bunun yerine her
bölge kendi 0/1 sütununu alıyor. Modelde bu adım, eğitim verisine fit edilen
`OneHotEncoder(handle_unknown="ignore")` ile yapılıyor.
""",
        ))
    with col_demo:
        demo = df.drop_duplicates("region").head(4)[["country", "region"]]
        encoded = pd.get_dummies(demo["region"], prefix="region", dtype=int)
        st.markdown(t("**Before**", "**Önce**"))
        st.dataframe(demo, hide_index=True, width="stretch")
        st.markdown(t("**After**", "**Sonra**"))
        st.dataframe(pd.concat([demo[["country"]], encoded], axis=1), hide_index=True, width="stretch")

    st.divider()

    # --- Scale check --------------------------------------------------------
    st.subheader(t("Do the scales need to match? (scale check)", "Ölçeklerin eşitlenmesi gerekiyor mu? (ölçek kontrolü)"))
    ranges = df[NUMERIC_FEATURES].agg(["min", "median", "max"]).T
    ranges[t("range", "aralık")] = ranges["max"] - ranges["min"]
    col_table, col_text = st.columns([3, 2], gap="large")
    with col_table:
        st.dataframe(ranges.round(1).rename(index=lab), width="stretch")
    with col_text:
        st.markdown(t(
            f"""
The scales differ enormously: percentages stay between 0 and 100, while cereal yield reaches
{num(df['cereal_yield_kg_per_ha'].max(), 0)} kg/ha and fertilizer use {num(df['fertilizer_kg_per_ha'].max(), 0)} kg/ha.

**Decision: no normalization.** Random Forest splits one indicator at a time at a threshold, such as
"is farm employment above 30%?". Rescaling moves the threshold but not the split, so the result is the
same. kNN, which measures distances, would need scaling. The extreme values (Faroe Islands, United Arab
Emirates) are real statistics, not errors, so they are kept.
""",
            f"""
Ölçekler çok farklı: yüzdeler 0 ile 100 arasında kalırken tahıl verimi {num(df['cereal_yield_kg_per_ha'].max(), 0)} kg/ha'ya,
gübre kullanımı {num(df['fertilizer_kg_per_ha'].max(), 0)} kg/ha'ya kadar çıkıyor.

**Karar: normalizasyon yok.** Random Forest göstergeleri teker teker bir eşikte böler, örneğin "tarımdaki
istihdam %30'un üstünde mi?". Yeniden ölçekleme eşiği kaydırır ama bölmeyi değiştirmez, sonuç aynı kalır.
Uzaklık ölçen kNN ise ölçekleme gerektirirdi. Uç değerler (Faroe Adaları, Birleşik Arap Emirlikleri) hata
değil, gerçek istatistiklerdir; bu yüzden tutuluyor.
""",
        ))

# =============================================================================
# TAB 4 - Feature Importance (on the TRAINING set only)
# =============================================================================
with tab4:
    st.header(t("Which indicators matter most?", "Hangi göstergeler en önemli?"))
    st.markdown(t(
        "Two methods rank the indicators, both on the training data only: the **feature importance** of the "
        "trained Random Forest, and the **Spearman correlation** of each indicator with the income group "
        "(Low = 0 to High = 3). Spearman suits an ordered target and skewed indicators.",
        "İki yöntem göstergeleri sıralıyor, ikisi de yalnızca eğitim verisi üzerinde: eğitilmiş Random Forest'ın "
        "**özellik önemi** ve her göstergenin gelir grubuyla (Low = 0'dan High = 3'e) **Spearman korelasyonu**. "
        "Spearman, sıralı bir hedefe ve çarpık göstergelere uygundur.",
    ))

    rf = model.named_steps["classifier"]
    raw_names = model.named_steps["preprocessor"].get_feature_names_out()
    importances = pd.Series(rf.feature_importances_, index=raw_names)
    # The one-hot columns of region are summed into one value, so every original variable gets one score
    grouped = importances.groupby(lambda n: "region" if n.startswith("cat__") else n.replace("num__", "")).sum()
    grouped = grouped.sort_values(ascending=False)

    train_target_code = y_train.map({c: i for i, c in enumerate(CLASS_ORDER)})
    spearman = X_train[NUMERIC_FEATURES].corrwith(train_target_code, method="spearman")
    spearman = spearman.reindex(spearman.abs().sort_values(ascending=False).index)

    col_rf, col_sp = st.columns(2, gap="large")
    with col_rf:
        st.subheader(t("Random Forest importance", "Random Forest önemi"))
        fig, ax = plt.subplots(figsize=(6, 4))
        colors = [FOREST if i < 3 else CROP for i in range(len(grouped))][::-1]
        ax.barh([lab_short(c) for c in grouped.index][::-1], grouped.values[::-1], color=colors)
        ax.set_title(t("Share of the model's decisions", "Modelin kararlarındaki payı"))
        ax.set_xlabel(t("Mean decrease in impurity (sums to 1)", "Ortalama safsızlık azalması (toplamı 1)"))
        st.pyplot(fig)
        plt.close(fig)
        imp_table = pd.DataFrame({t("indicator", "gösterge"): [lab(c) for c in grouped.index],
                                  t("importance", "önem"): grouped.values.round(3)})
        imp_table.index = range(1, len(imp_table) + 1)
        st.dataframe(imp_table, width="stretch")
    with col_sp:
        st.subheader(t("Correlation with income group", "Gelir grubuyla korelasyon"))
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.barh([lab_short(c) for c in spearman.index][::-1], spearman.values[::-1],
                color=[FOREST if v > 0 else BARK for v in spearman.values[::-1]])
        ax.axvline(0, color=MUTED_TEXT, linewidth=0.8)
        ax.set_xlim(-1, 1)
        ax.set_title(t("Spearman ρ, training data", "Spearman ρ, eğitim verisi"))
        ax.set_xlabel(t("brown: lower in richer countries, green: higher", "kahve: zengin ülkelerde daha düşük, yeşil: daha yüksek"))
        st.pyplot(fig)
        plt.close(fig)
        corr_table = pd.DataFrame({t("indicator", "gösterge"): [lab(c) for c in spearman.index],
                                   "Spearman ρ": spearman.values.round(2)})
        corr_table.index = range(1, len(corr_table) + 1)
        st.dataframe(corr_table, width="stretch")

    with st.expander(t("Importance of each region", "Her bölgenin önemi")):
        st.dataframe(
            importances[importances.index.str.startswith("cat__")]
            .rename(lambda n: n.replace("cat__region_", "")).sort_values(ascending=False).round(3)
            .rename(t("importance", "önem")),
            width="stretch",
        )

    st.subheader(t("What the ranking says", "Sıralama ne söylüyor"))
    top3 = [lab_short(c) for c in grouped.index[:3]]
    top3_share = fmt_pct(grouped.iloc[:3].sum(), 0)
    region_rank = list(grouped.index).index("region") + 1
    st.markdown(t(
        f"""
- **{top3[0]}, {top3[1]} and {top3[2]}** lead both rankings and together make up {top3_share} of the
  forest's importance. They fall sharply from low to high income (box plots in step 2): how much of a
  country's work and output is farming is the classic measure of development.
- **Region** comes {region_rank}th, mostly through Sub-Saharan Africa, where most low-income country-years are.
- **Fertilizer use and cereal yield** follow. They rise with income (ρ about 0.65) but are noisier
  because of a few extreme small economies.
- **Land use and the food production index** matter least: they reflect geography and growth over time
  rather than the level of development.
- The two methods agree at the top and the bottom. In the middle they differ because the three leading
  indicators are closely related (step 3), so the forest splits importance between them.
""",
        f"""
- **{top3[0]}, {top3[1]} ve {top3[2]}** iki sıralamada da başta ve birlikte ormanın öneminin {top3_share}
  kadarını oluşturuyor. Düşükten yüksek gelire doğru keskin biçimde düşüyorlar (2. adımdaki kutu grafikleri):
  bir ülkenin işinin ve üretiminin ne kadarının tarım olduğu, gelişmişliğin klasik ölçüsüdür.
- **Bölge** {region_rank}. sırada; bunun nedeni esas olarak düşük gelirli ülke-yılların çoğunun bulunduğu
  Sahra Altı Afrika (Sub-Saharan Africa).
- **Gübre kullanımı ve tahıl verimi** ardından geliyor. Gelirle artıyorlar (ρ yaklaşık 0,65), ama birkaç
  küçük uç ekonomi nedeniyle daha gürültülüler.
- **Arazi kullanımı ve gıda üretim endeksi** en az önemli: gelişmişlik düzeyinden çok coğrafyayı ve zaman
  içindeki büyümeyi yansıtıyorlar.
- İki yöntem en üstte ve en altta aynı fikirde. Ortada farklılaşmalarının nedeni, öndeki üç göstergenin
  yakından ilişkili olması (3. adım); orman önemi aralarında paylaştırıyor.
""",
    ))

    # --- Optional: feature selection -------------------------------------------
    st.subheader(t("Do we need all nine indicators?", "Dokuz göstergenin hepsine gerek var mı?"))

    @st.cache_data
    def top_k_accuracies(ranking: tuple, _X_train, _y_train, _X_test, _y_test) -> pd.DataFrame:
        rows = []
        for k in range(1, len(ranking) + 1):
            cols = list(ranking[:k])
            num_cols = [c for c in cols if c in NUMERIC_FEATURES]
            cat_cols = [c for c in cols if c in CATEGORICAL_FEATURES]
            steps = []
            if num_cols:
                steps.append(("num", SimpleImputer(strategy="median"), num_cols))
            if cat_cols:
                steps.append(("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols))
            pipe = Pipeline([
                ("preprocessor", ColumnTransformer(steps)),
                ("classifier", RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE)),
            ])
            pipe.fit(_X_train[cols], _y_train)
            # store the column name (not its label) so the cached result works in both languages
            rows.append({"k": k, "feature": cols[-1],
                         "accuracy": accuracy_score(_y_test, pipe.predict(_X_test[cols]))})
        return pd.DataFrame(rows)

    topk = top_k_accuracies(tuple(grouped.index), X_train, y_train, X_test, y_test)
    col_chart, col_text = st.columns([2, 1], gap="large")
    with col_chart:
        fig, ax = plt.subplots(figsize=(7, 3.2))
        ax.plot(topk["k"], topk["accuracy"], marker="o", color=FOREST)
        ax.axhline(accuracy, color=BARK, linestyle="--", linewidth=1,
                   label=t(f"all indicators: {fmt_pct(accuracy)}", f"tüm göstergeler: {fmt_pct(accuracy)}"))
        ax.set_title(t("Accuracy using only the top k indicators", "Yalnızca en önemli k göstergeyle doğruluk"))
        ax.set_xlabel(t("Number of top-ranked indicators", "En önemli gösterge sayısı"))
        ax.set_ylabel(t("Test accuracy", "Test doğruluğu"))
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)
        with st.expander(t("Show the numbers", "Sayıları göster")):
            st.dataframe(
                pd.DataFrame({
                    "k": topk["k"],
                    t("added indicator", "eklenen gösterge"): topk["feature"].map(lab),
                    t("test accuracy", "test doğruluğu"): topk["accuracy"].map(fmt_pct),
                }),
                hide_index=True, width="stretch",
            )
    with col_text:
        best = topk.loc[topk["accuracy"].idxmax()]
        last = topk.iloc[-1]
        st.markdown(t(
            f"""
The top 3 indicators alone reach {fmt_pct(topk.loc[2, 'accuracy'])}, close to the {fmt_pct(accuracy)} of the
full model; the best value is {fmt_pct(best['accuracy'])} with {int(best['k'])}.

These differences are mostly noise: with all {int(last['k'])} indicators in another column order the
model gets {fmt_pct(last['accuracy'])} instead of {fmt_pct(accuracy)}. The final model **keeps all
indicators** - choosing *k* by looking at the test result would itself leak test information.
""",
            f"""
Yalnızca en önemli 3 gösterge {fmt_pct(topk.loc[2, 'accuracy'])} doğruluğa ulaşıyor; bu, tam modelin
{fmt_pct(accuracy)} değerine yakın. En iyi değer {int(best['k'])} göstergeyle {fmt_pct(best['accuracy'])}.

Bu farklar büyük ölçüde gürültü: {int(last['k'])} göstergenin hepsi farklı bir sütun sırasıyla
kullanıldığında model {fmt_pct(accuracy)} yerine {fmt_pct(last['accuracy'])} buluyor. Nihai model **tüm
göstergeleri koruyor** - *k*'yi test sonucuna bakarak seçmek test bilgisini sızdırmak olurdu.
""",
        ))

# =============================================================================
# TAB 5 - Classification Model
# =============================================================================
with tab5:
    st.header(t("The model", "Model"))
    col_main, col_perf = st.columns([3, 1], gap="large")

    # Model performance beside the model area (also in the sidebar)
    with col_perf:
        st.metric(t("Accuracy", "Doğruluk"), fmt_pct(accuracy))
        st.metric(t("Error rate", "Hata oranı"), fmt_pct(error_rate))
        st.caption(t(f"On {len(y_test)} rows from {n_test_countries} countries the model never saw.",
                     f"Modelin hiç görmediği {n_test_countries} ülkeden {len(y_test)} satırda."))

    with col_main:
        st.subheader(t("Testing on countries the model has never seen", "Modelin hiç görmediği ülkelerle test"))
        set_names = [t("training", "eğitim"), t("test", "test")]
        split_info = pd.DataFrame({
            t("rows", "satır"): [len(X_train), len(X_test)],
            t("countries", "ülke"): [df.loc[X_train.index, "iso3"].nunique(), n_test_countries],
        }, index=set_names)
        dist = pd.concat([y_train.value_counts(normalize=True), y_test.value_counts(normalize=True)], axis=1)
        dist.columns = set_names
        dist = dist.reindex(CLASS_ORDER).T.map(lambda v: fmt_pct(v, 0))
        st.dataframe(pd.concat([split_info, dist], axis=1), width="stretch")
        st.markdown(t(
            """
The countries are split 80/20 with `GroupShuffleSplit(test_size=0.2, random_state=42)`: a country goes
to the test set with all its years. A plain random split could put Türkiye 2015 in training and
Türkiye 2016 in testing; the two rows are almost identical, so the model would just recognise the
country and look better than it is (**data leakage**). This way the test answers the honest question:
how well does the model judge a country it has never seen? Because whole countries move at once, the
group shares differ a little between the two sets.
""",
            """
Ülkeler `GroupShuffleSplit(test_size=0.2, random_state=42)` ile 80/20 ayrılıyor: bir ülke tüm yıllarıyla
birlikte test setine gidiyor. Basit rastgele bir ayrım Türkiye 2015'i eğitime, Türkiye 2016'yı teste
koyabilirdi; bu iki satır neredeyse aynı olduğu için model ülkeyi tanır ve olduğundan iyi görünürdü
(**veri sızıntısı**). Böylece test dürüst bir soruya cevap veriyor: model hiç görmediği bir ülkeyi ne kadar
iyi değerlendiriyor? Ülkeler bütün olarak taşındığı için grup payları iki sette biraz farklı.
""",
        ))
        with st.expander(t("Countries in the test set", "Test setindeki ülkeler")):
            st.write(", ".join(sorted(df.loc[X_test.index, "country"].unique())))

        st.subheader(t("Why Random Forest", "Neden Random Forest"))
        st.markdown(t(
            """
Random Forest combines 200 decision trees. It was chosen over kNN because it is not affected by the very
different scales and the extreme values in this data, it works with numbers and encoded regions
together, and it shows which indicators it relies on (step 4). `random_state=42` makes the results
repeatable; the other settings are left at their defaults so nothing is tuned on the test set.

There is no scaler, following the scale check in step 3: Random Forest does not need one. All steps that
learn from the data - the medians for filling gaps and the list of regions - sit in one pipeline that is
fitted on the training data only. The test set and your input in step 6 go through the
same pipeline.
""",
            """
Random Forest 200 karar ağacını birleştirir. kNN yerine seçilmesinin nedenleri: bu verideki çok farklı
ölçeklerden ve uç değerlerden etkilenmemesi, sayıları ve kodlanmış bölgeleri birlikte kullanabilmesi ve
hangi göstergelere dayandığını göstermesi (4. adım). `random_state=42` sonuçları tekrarlanabilir kılıyor;
test setine göre ayar yapılmasın diye diğer ayarlar varsayılan değerlerinde bırakıldı.

3. adımdaki ölçek kontrolüne göre ölçekleyici kullanılmıyor: Random Forest'ın buna ihtiyacı yok. Veriden
öğrenen tüm adımlar - boşlukları doldurmak için medyanlar ve bölge listesi - yalnızca eğitim verisine fit
edilen tek bir pipeline içinde. Test seti ve 6. adımdaki girdiniz de aynı pipeline'dan geçiyor.
""",
        ))
        with st.expander(t("Show the pipeline code", "Pipeline kodunu göster")):
            st.code(
                """Pipeline([
    ("preprocessor", ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), NUMERIC_FEATURES),   # 8 indicators
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["region"]),
    ])),
    ("classifier", RandomForestClassifier(n_estimators=200, random_state=42)),
])
model.fit(X_train, y_train)   # medians and region list are learned from the training set only""",
                language="python",
            )

        st.subheader(t("Where the model goes wrong", "Model nerede yanılıyor"))
        cm = confusion_matrix(y_test, y_pred, labels=CLASS_ORDER)
        col_cm, col_text = st.columns([3, 2], gap="large")
        with col_cm:
            fig, ax = plt.subplots(figsize=(5.2, 4.2))
            sns.heatmap(cm, annot=True, fmt="d", cmap=GREENS, xticklabels=CLASS_ORDER, yticklabels=CLASS_ORDER,
                        cbar=False, linewidths=1, linecolor=FIELD_BG, ax=ax)
            ax.set_title(t("Confusion matrix, test set", "Karışıklık matrisi, test seti"))
            ax.set_xlabel(t("Predicted", "Tahmin"))
            ax.set_ylabel(t("Actual", "Gerçek"))
            st.pyplot(fig)
            plt.close(fig)
        with col_text:
            errors = cm.sum() - np.trace(cm)
            adjacent = sum(cm[i, j] for i in range(4) for j in range(4) if abs(i - j) == 1)
            st.markdown(t(
                f"""
The diagonal holds the correct predictions. Of the {errors} mistakes, {adjacent}
({fmt_pct(adjacent / errors, 0)}) are between **neighbouring groups**, such as Lower-middle taken for
Upper-middle; Low and High are almost never confused.

That is expected: the income groups are cut-offs on a continuous scale, and countries near a cut-off
farm in very similar ways. Compare the {fmt_pct(accuracy)} with about 25% for random guessing.
""",
                f"""
Köşegen doğru tahminleri gösteriyor. {errors} hatanın {adjacent} tanesi ({fmt_pct(adjacent / errors, 0)})
**komşu gruplar arasında**, örneğin Lower-middle'ın Upper-middle sanılması; Low ve High neredeyse hiç
karıştırılmıyor.

Bu beklenen bir durum: gelir grupları sürekli bir ölçek üzerindeki eşikler ve bir eşiğe yakın ülkeler
çok benzer biçimde tarım yapıyor. {fmt_pct(accuracy)} değerini rastgele tahminin yaklaşık %25'iyle karşılaştırın.
""",
            ))
        report = pd.DataFrame(classification_report(y_test, y_pred, labels=CLASS_ORDER, output_dict=True)).T
        st.dataframe(report.loc[CLASS_ORDER, ["precision", "recall", "f1-score", "support"]].round(2), width="stretch")
        st.caption(t(
            "Per group: the middle groups are hardest (lowest recall) because they overlap with groups on both sides.",
            "Grup bazında: orta gruplar en zoru (en düşük recall), çünkü her iki taraftaki gruplarla örtüşüyorlar.",
        ))

# =============================================================================
# TAB 6 - Make a Prediction
# =============================================================================
with tab6:
    st.header(t("Try the model", "Modeli deneyin"))
    st.markdown(t(
        "Pick a real country to load its latest values, or start from typical values and change them. "
        "Leave a field empty if you don't know it; the model fills it with the training median.",
        "Son değerlerini yüklemek için gerçek bir ülke seçin ya da tipik değerlerden başlayıp onları değiştirin. "
        "Bilmediğiniz alanı boş bırakın; model onu eğitim medyanıyla doldurur.",
    ))

    # Starting point for the form. The option values are language-independent ids,
    # only their display text is translated.
    MEDIAN_OPTION = "__median__"
    latest = df.sort_values("year").groupby("country").tail(1).sort_values("country")
    options = [MEDIAN_OPTION] + [f"{r.country} ({r.year})" for r in latest.itertuples()]
    start = st.selectbox(
        t("Start from", "Başlangıç"), options, key=f"pred_start_{lang}",
        format_func=lambda o: t("Typical values (training medians)", "Tipik değerler (eğitim medyanları)")
        if o == MEDIAN_OPTION else o,
    )
    if start == MEDIAN_OPTION:
        start_row = None
        defaults = X_train[NUMERIC_FEATURES].median().to_dict()
        default_region = X_train["region"].mode()[0]
    else:
        start_row = latest.iloc[options.index(start) - 1]
        defaults = {c: (None if pd.isna(start_row[c]) else float(start_row[c])) for c in NUMERIC_FEATURES}
        default_region = start_row["region"]

    col_form, col_result = st.columns([3, 2], gap="large")
    with col_form:
        with st.form("prediction_form"):
            regions = sorted(df["region"].unique())
            region = st.selectbox(lab("region"), regions, index=regions.index(default_region),
                                  key=f"in_region_{start}")
            inputs = {"region": region}
            c1, c2 = st.columns(2)
            for i, col in enumerate(NUMERIC_FEATURES):
                upper = 100.0 if col.endswith("_pct") or col.endswith("_pct_gdp") else float(np.ceil(df[col].max() * 1.5))
                with (c1 if i % 2 == 0 else c2):
                    inputs[col] = st.number_input(
                        lab(col), min_value=0.0, max_value=upper,
                        value=None if defaults[col] is None else round(min(defaults[col], upper), 2),
                        placeholder=t("unknown", "bilinmiyor"),
                        key=f"in_{col}_{start}",
                    )
            submitted = st.form_submit_button(t("Predict income group", "Gelir grubunu tahmin et"), type="primary")

    with col_result:
        if submitted:
            # One-row DataFrame with exactly the training columns -> same Pipeline, same pre-processing
            user_X = pd.DataFrame([inputs])[FEATURES].astype({c: float for c in NUMERIC_FEATURES})
            prediction = model.predict(user_X)[0]
            proba = pd.Series(model.predict_proba(user_X)[0], index=model.classes_).reindex(CLASS_ORDER)

            st.markdown(
                f"<div style='padding:1rem 1.2rem;border-radius:0.4rem;background:{PALETTE[prediction]};"
                f"color:{ON_CLASS[prediction]}'>"
                f"<div style='font-size:0.9rem'>{t('Predicted income group', 'Tahmin edilen gelir grubu')}</div>"
                f"<div style='font-family:Bitter,serif;font-size:1.8rem;font-weight:700'>{class_name(prediction)}</div>"
                f"<div style='font-size:0.9rem'>{t('Model confidence', 'Modelin eminliği')}: {fmt_pct(proba.max(), 0)}</div>"
                "</div>",
                unsafe_allow_html=True,
            )
            st.write("")

            fig, ax = plt.subplots(figsize=(5, 2.5))
            ax.barh(proba.index[::-1], proba.values[::-1], color=[PALETTE[c] for c in proba.index[::-1]])
            for i, v in enumerate(proba.values[::-1]):
                ax.text(v + 0.01, i, fmt_pct(v, 0), va="center", fontsize=8)
            ax.set_xlim(0, 1.1)
            ax.set_title(t("Probability of each group", "Her grubun olasılığı"))
            ax.set_xticks([])
            ax.spines["bottom"].set_visible(False)
            st.pyplot(fig)
            plt.close(fig)
            st.caption(t("The probability is the share of the 200 trees that voted for each group.",
                         "Olasılık, 200 ağacın her gruba oy verenlerinin payıdır."))

            unknown = [lab(c) for c in NUMERIC_FEATURES if inputs[c] is None]
            if unknown:
                st.caption(t("Filled with the training median: ", "Eğitim medyanıyla dolduruldu: ") + "; ".join(unknown))
            if proba.max() < 0.5:
                st.warning(t("No group gets more than 50%: this country is probably close to an income threshold.",
                             "Hiçbir grup %50'yi geçmiyor: bu ülke muhtemelen bir gelir eşiğine yakın."))

            if start_row is not None:
                in_training = start_row["iso3"] in set(df.loc[X_train.index, "iso3"])
                actual = start_row[TARGET]
                note = (t("This country was in the training data, so this is not an independent test.",
                          "Bu ülke eğitim verisindeydi, yani bu bağımsız bir test değil.") if in_training else
                        t("This country is in the test set: the model never saw it during training.",
                          "Bu ülke test setinde: model onu eğitim sırasında hiç görmedi."))
                st.markdown(t(f"Actual group of {start}: **{class_name(actual)}**",
                              f"{start} için gerçek grup: **{class_name(actual)}**"))
                st.caption(note + " " + t("(If you changed values, the prediction is for your values.)",
                                          "(Değerleri değiştirdiyseniz tahmin sizin değerleriniz içindir.)"))
        else:
            st.info(t("Fill in the form and press **Predict income group**. The result appears here.",
                      "Formu doldurun ve **Gelir grubunu tahmin et** butonuna basın. Sonuç burada görünecek."))

        st.caption(t(
            f"Reliability: the model is right {fmt_pct(accuracy)} of the time on unseen countries "
            f"(error rate {fmt_pct(error_rate)}). Its mistakes are almost always a neighbouring group.",
            f"Güvenilirlik: model hiç görmediği ülkelerde {fmt_pct(accuracy)} oranında doğru "
            f"(hata oranı {fmt_pct(error_rate)}). Hataları neredeyse her zaman komşu bir grup.",
        ))
