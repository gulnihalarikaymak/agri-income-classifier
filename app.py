# =============================================================================
#  Can Agriculture Tell a Country's Development Level?
#  Classifying World Bank income groups from agricultural indicators
#
#  Run locally:  streamlit run app.py
#  The interface is available in English (default) and Turkish - see t() below.
# =============================================================================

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

# One fixed colour per class (poor -> rich), reused in every chart
PALETTE = dict(zip(CLASS_ORDER, ["#d7301f", "#fc8d59", "#91bfdb", "#4575b4"]))

st.set_page_config(page_title="Agriculture & Development", layout="wide")

# -----------------------------------------------------------------------------
# Language: the selector is the first element of the sidebar
# -----------------------------------------------------------------------------
with st.sidebar:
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
    st.header(t("Model performance", "Model performansı"))
    st.metric(t("Test accuracy", "Test doğruluğu"), fmt_pct(accuracy))
    st.metric(t("Error rate", "Hata oranı"), fmt_pct(error_rate))
    st.caption(t("Random Forest · test set = 20% of countries, unseen during training",
                 "Random Forest · test seti = ülkelerin %20'si, eğitimde hiç görülmedi"))


# -----------------------------------------------------------------------------
# Header
# -----------------------------------------------------------------------------
st.title(t("Can Agriculture Tell a Country's Development Level?",
           "Tarım, Bir Ülkenin Gelişmişlik Seviyesini Gösterebilir mi?"))
st.caption(t("Classifying World Bank income groups from agricultural indicators",
             "Tarım göstergelerinden Dünya Bankası gelir gruplarının sınıflandırılması"))

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    t("1 · Data Overview", "1 · Veriye Genel Bakış"),
    t("2 · Visualization", "2 · Görselleştirme"),
    t("3 · Pre-processing", "3 · Ön İşleme"),
    t("4 · Feature Importance", "4 · Özellik Önemi"),
    t("5 · Model", "5 · Model"),
    t("6 · Prediction", "6 · Tahmin"),
])

# =============================================================================
# TAB 1 - Data Overview
# =============================================================================
with tab1:
    st.header(t("Data overview", "Veriye genel bakış"))

    # --- Problem and relevance -------------------------------------------------
    st.subheader(t("The problem", "Problem"))
    st.markdown(t(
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
""",
        """
Ülkeler geliştikçe insanlar tarımdan uzaklaşır, geriye kalan tarım işletmeleri ise çok daha
verimli hâle gelir. Bu uygulama, **yalnızca tarımın yapısının** (tarımda kaç kişinin çalıştığı,
ekonominin ne kadarını oluşturduğu, ne kadar gübre kullanıldığı, verimin ne kadar yüksek olduğu)
bir ülkenin hangi **Dünya Bankası gelir grubunda** olduğunu söylemeye yetip yetmediğini soruyor.

**Bugün neden önemli:** tarım; BM Sürdürülebilir Kalkınma Amaçlarının (SKA 2, *Açlığa Son*),
son yıllardaki gıda fiyatı şoklarından sonra gıda güvenliğinin ve iklim değişikliğine uyumun
merkezinde yer alıyor. Tarım istatistikleri çoğu zaman güvenilir gelir verilerinden daha erken
ve daha fazla ülke için elde edilebiliyor.

**Kimler faydalanabilir:** bir ülkenin tarım sektörünün benzer gelirli ülkelere göre nerede
durduğunu hızlı ve şeffaf biçimde görmek isteyen kalkınma kuruluşları ve sivil toplum
kuruluşları; yapısal dönüşümü izleyen politika yapıcılar; tarım ile kalkınma arasındaki ilişkiyi
inceleyen öğrenciler ve araştırmacılar.
""",
    ))

    # --- Data source -----------------------------------------------------------
    st.subheader(t("Dataset and source", "Veri seti ve kaynak"))
    st.markdown(t(
        """
- **Predictors:** World Bank, *World Development Indicators (WDI)*, downloaded via the World Bank API -
  [databank.worldbank.org/source/world-development-indicators](https://databank.worldbank.org/source/world-development-indicators)
- **Target:** World Bank, *Historical classification by income (OGHIST)* -
  [datahelpdesk.worldbank.org/knowledgebase/articles/906519](https://datahelpdesk.worldbank.org/knowledgebase/articles/906519)
- **License:** Creative Commons Attribution 4.0 (CC BY 4.0). The two sources were merged with
  `prepare_data.py` (see the GitHub repository).
""",
        """
- **Tahmin değişkenleri:** Dünya Bankası, *World Development Indicators (WDI)*, Dünya Bankası API'si ile indirildi -
  [databank.worldbank.org/source/world-development-indicators](https://databank.worldbank.org/source/world-development-indicators)
- **Hedef değişken:** Dünya Bankası, *Gelire göre tarihsel sınıflandırma (OGHIST)* -
  [datahelpdesk.worldbank.org/knowledgebase/articles/906519](https://datahelpdesk.worldbank.org/knowledgebase/articles/906519)
- **Lisans:** Creative Commons Attribution 4.0 (CC BY 4.0). İki kaynak `prepare_data.py` ile
  birleştirildi (GitHub reposuna bakınız).
""",
    ))

    # --- Rows, target, predictors ---------------------------------------------
    st.subheader(t("Rows, target and predictors", "Satırlar, hedef ve tahmin değişkenleri"))
    st.markdown(t(
        f"""
- **One row = one country in one year** (e.g. *Türkiye, 2015*), years {df['year'].min()}-{df['year'].max()}.
- **Target:** `income_group` - the World Bank income group of that country in that year
  (*Low*, *Lower-middle*, *Upper-middle*, *High*). It is defined by GNI per capita, therefore
  **no income or GDP-per-capita variable is used as a predictor** (that would leak the answer).
- **Identifiers (not used as predictors):** `country`, `iso3`, `year`.
""",
        f"""
- **Bir satır = bir ülkenin bir yılı** (örn. *Türkiye, 2015*), yıllar {df['year'].min()}-{df['year'].max()}.
- **Hedef:** `income_group` - ülkenin o yılki Dünya Bankası gelir grubu. Sınıflar veride Dünya
  Bankası'nın resmî İngilizce adlarıyla yer alır: *Low* (düşük), *Lower-middle* (alt-orta),
  *Upper-middle* (üst-orta), *High* (yüksek gelir). Gelir grubu kişi başına GNI'ye göre
  belirlendiği için **hiçbir gelir veya kişi başına GSYİH değişkeni tahmin değişkeni olarak
  kullanılmaz** (bu, cevabı modele sızdırırdı).
- **Kimlik sütunları (tahmin değişkeni değil):** `country`, `iso3`, `year`.
""",
    ))
    predictors_table = pd.DataFrame({
        t("column", "sütun"): FEATURES,
        t("description", "açıklama"): [lab(c) for c in FEATURES],
        t("type", "tür"): [t("numeric", "sayısal")] * len(NUMERIC_FEATURES)
                          + [t("categorical", "kategorik")] * len(CATEGORICAL_FEATURES),
        t("WDI code", "WDI kodu"): [WDI_CODES.get(c, t("country metadata", "ülke bilgisi")) for c in FEATURES],
    })
    st.dataframe(predictors_table, hide_index=True, width="stretch")

    # --- Preview, shape, types, summary ---------------------------------------
    st.subheader(t("Data preview", "Veri önizlemesi"))
    st.dataframe(df.head(20), width="stretch")
    st.caption(t("Empty cells (None) are missing values - they are handled in Tab 3 and inside the model pipeline.",
                 "Boş hücreler (None) eksik değerlerdir - Sekme 3'te ve model pipeline'ı içinde ele alınır."))

    c1, c2, c3 = st.columns(3)
    c1.metric(t("Rows", "Satır"), num(df.shape[0], 0))
    c2.metric(t("Columns", "Sütun"), df.shape[1])
    c3.metric(t("Countries", "Ülke"), df["iso3"].nunique())

    col_types, col_desc = st.columns([1, 3])
    with col_types:
        st.markdown(t("**Data types**", "**Veri tipleri**"))
        st.dataframe(df.dtypes.astype(str).rename("dtype"), width="stretch")
    with col_desc:
        st.markdown(t("**Summary statistics (`describe()`)**", "**Özet istatistikler (`describe()`)**"))
        st.dataframe(df[NUMERIC_FEATURES].describe().T.round(2), width="stretch")

    # --- Class distribution ----------------------------------------------------
    st.subheader(t("Class distribution of the target", "Hedef değişkenin sınıf dağılımı"))
    counts = df[TARGET].value_counts().reindex(CLASS_ORDER)
    col_chart, col_text = st.columns([2, 1])
    with col_chart:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.bar(counts.index, counts.values, color=[PALETTE[c] for c in counts.index])
        for i, v in enumerate(counts.values):
            ax.text(i, v + 15, str(v), ha="center")
        ax.set_title(t("Number of country-years per income group", "Gelir grubuna göre ülke-yıl sayısı"))
        ax.set_xlabel(t("Income group", "Gelir grubu"))
        ax.set_ylabel(t("Number of rows", "Satır sayısı"))
        st.pyplot(fig)
        plt.close(fig)
    with col_text:
        st.dataframe(
            pd.DataFrame({t("rows", "satır"): counts,
                          t("share", "pay"): (counts / counts.sum()).map(fmt_pct)}),
            width="stretch",
        )
        st.markdown(t(
            "The four classes are **reasonably balanced** (21%-30% each), so accuracy is a fair "
            "metric and no resampling is needed. A model that always guessed the largest class "
            f"(*High*) would reach only about {fmt_pct(counts.max() / counts.sum(), 0)}.",
            "Dört sınıf **makul ölçüde dengeli** (her biri %21-%30), bu yüzden doğruluk (accuracy) "
            "adil bir ölçüttür ve yeniden örnekleme gerekmez. Her zaman en büyük sınıfı (*High*) "
            f"tahmin eden bir model yalnızca yaklaşık {fmt_pct(counts.max() / counts.sum(), 0)} doğruluğa ulaşırdı.",
        ))

# =============================================================================
# TAB 2 - Visualization (at least 2 chart types, explanation beside EVERY chart)
# =============================================================================
with tab2:
    st.header(t("Data visualization", "Veri görselleştirme"))
    st.markdown(t(
        "All charts use the whole dataset (exploration only - nothing here changes the data the "
        "model uses). Colours always go from **red = Low** to **blue = High** income. "
        "Use the drop-down menus to explore other variables; the explanations update with them.",
        "Tüm grafikler veri setinin tamamını kullanır (yalnızca keşif amaçlı - buradaki hiçbir şey "
        "modelin kullandığı veriyi değiştirmez). Renkler her zaman **kırmızı = Low** (düşük) gelirden "
        "**mavi = High** (yüksek) gelire doğru gider. Açılır menülerle başka değişkenleri "
        "inceleyebilirsiniz; açıklamalar seçime göre güncellenir.",
    ))

    # What each variable tells us - used in the explanations below
    VAR_NOTES_EN = {
        "agri_value_added_pct_gdp": "In poorer economies farming is a large part of total output; as other sectors grow, its share shrinks.",
        "agri_employment_pct": "This is the classic sign of structural transformation: workers leave farming as a country gets richer.",
        "cereal_yield_kg_per_ha": "Higher yields reflect better seeds, machinery, irrigation and fertilizer - all easier to afford in richer countries.",
        "fertilizer_kg_per_ha": "Fertilizer is an input that costs money, so its use rises with income; a few tiny or desert economies (e.g. Faroe Islands, Singapore) report extreme values.",
        "arable_land_pct": "This mostly reflects geography (climate, terrain) rather than development, so it is not expected to separate the classes well.",
        "agri_land_pct": "Includes pasture; it depends a lot on geography, with only a weak link to income.",
        "rural_population_pct": "Urbanisation goes hand in hand with development, so richer countries have a smaller rural share.",
        "food_production_index": "An index relative to 2014-2016 (=100) that mainly captures growth over time within a country, not the level of development.",
    }
    VAR_NOTES_TR = {
        "agri_value_added_pct_gdp": "Yoksul ekonomilerde tarım toplam üretimin büyük bir kısmıdır; diğer sektörler büyüdükçe payı küçülür.",
        "agri_employment_pct": "Bu, yapısal dönüşümün klasik işaretidir: ülke zenginleştikçe çalışanlar tarımdan ayrılır.",
        "cereal_yield_kg_per_ha": "Yüksek verim daha iyi tohum, makine, sulama ve gübre demektir - bunlara zengin ülkelerde daha kolay ulaşılır.",
        "fertilizer_kg_per_ha": "Gübre parayla alınan bir girdidir, bu yüzden kullanımı gelirle artar; birkaç çok küçük veya çöl ekonomisi (örn. Faroe Adaları, Singapur) aşırı değerler bildirir.",
        "arable_land_pct": "Bu değişken gelişmişlikten çok coğrafyayı (iklim, arazi yapısı) yansıtır, bu yüzden sınıfları iyi ayırması beklenmez.",
        "agri_land_pct": "Meraları da kapsar; büyük ölçüde coğrafyaya bağlıdır ve gelirle ilişkisi zayıftır.",
        "rural_population_pct": "Kentleşme kalkınmayla birlikte ilerler, bu yüzden zengin ülkelerde kırsal nüfusun payı daha küçüktür.",
        "food_production_index": "2014-2016'ya (=100) göre hesaplanan bu endeks, gelişmişlik düzeyini değil, esas olarak bir ülkenin zaman içindeki büyümesini ölçer.",
    }
    VAR_NOTES = VAR_NOTES_TR if lang == "TR" else VAR_NOTES_EN

    def class_medians(col: str) -> pd.Series:
        return df.groupby(TARGET)[col].median().reindex(CLASS_ORDER)

    # --- 1) Scatter plot -------------------------------------------------------
    st.subheader(t("1 · Scatter plot: two indicators coloured by income group",
                   "1 · Saçılım grafiği: gelir grubuna göre renklendirilmiş iki gösterge"))
    s1, s2, s3 = st.columns([2, 2, 1])
    x_var = s1.selectbox(t("x-axis", "x ekseni"), NUMERIC_FEATURES, index=NUMERIC_FEATURES.index("agri_employment_pct"),
                         format_func=lab, key=f"scatter_x_{lang}")
    y_var = s2.selectbox(t("y-axis", "y ekseni"), NUMERIC_FEATURES, index=NUMERIC_FEATURES.index("cereal_yield_kg_per_ha"),
                         format_func=lab, key=f"scatter_y_{lang}")
    log_y = s3.checkbox(t("log scale (y)", "log ölçek (y)"), value=True, key="scatter_log")

    col_chart, col_text = st.columns([2, 1])
    with col_chart:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        sns.scatterplot(data=df, x=x_var, y=y_var, hue=TARGET, hue_order=CLASS_ORDER,
                        palette=PALETTE, s=14, alpha=0.6, edgecolor=None, ax=ax)
        if log_y:
            ax.set_yscale("log")
        ax.set_title(f"{lab(y_var)} vs {lab(x_var)}")
        ax.set_xlabel(lab(x_var))
        ax.set_ylabel(lab(y_var) + (t(" - log scale", " - log ölçek") if log_y else ""))
        ax.legend(title=t("Income group", "Gelir grubu"), fontsize=8)
        st.pyplot(fig)
        plt.close(fig)
    with col_text:
        rho = df[[x_var, y_var]].corr(method="spearman").iloc[0, 1]
        st.markdown(t(
            f"""
**What it shows:** each dot is one country-year; its colour is the income group.

**What we observe:** the two indicators have a Spearman correlation of **{rho:.2f}**.
{VAR_NOTES[x_var]} {VAR_NOTES[y_var]}

**Meaning for classification:** if the colours form separate bands, these two variables
together already separate the classes. With the default pair, *Low*-income countries sit at
high farm employment and low yields, *High*-income countries at the opposite corner, while the
two middle groups **overlap** - they will be the hardest to tell apart.
""",
            f"""
**Ne gösteriyor:** her nokta bir ülke-yıldır; rengi gelir grubunu gösterir.

**Ne görüyoruz:** iki gösterge arasındaki Spearman korelasyonu **{num(rho, 2)}**.
{VAR_NOTES[x_var]} {VAR_NOTES[y_var]}

**Sınıflandırma için anlamı:** renkler ayrı bantlar oluşturuyorsa bu iki değişken birlikte
sınıfları zaten ayırabiliyor demektir. Varsayılan çiftte *Low* gelirli ülkeler yüksek tarım
istihdamı ve düşük verim bölgesinde, *High* gelirli ülkeler ise karşı köşede yer alır; iki orta
grup ise **iç içe geçer** - bunlar birbirinden en zor ayrılan gruplar olacaktır.
""",
        ))
        if log_y:
            st.caption(t("The log scale is used because yields and fertilizer use are strongly right-skewed.",
                         "Verim ve gübre kullanımı güçlü biçimde sağa çarpık olduğu için log ölçek kullanılır."))

    st.divider()

    # --- 2) Histogram ----------------------------------------------------------
    st.subheader(t("2 · Histogram: distribution of one indicator", "2 · Histogram: bir göstergenin dağılımı"))
    h1, h2 = st.columns([3, 1])
    hist_var = h1.selectbox(t("Variable", "Değişken"), NUMERIC_FEATURES, index=NUMERIC_FEATURES.index("fertilizer_kg_per_ha"),
                            format_func=lab, key=f"hist_var_{lang}")
    clip = h2.checkbox(t("hide top 1% (zoom)", "en üst %1'i gizle (yakınlaştır)"), value=True, key="hist_clip")

    col_chart, col_text = st.columns([2, 1])
    values = df[hist_var].dropna()
    shown = values[values <= values.quantile(0.99)] if clip else values
    with col_chart:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(shown, bins=40, color="#4575b4", edgecolor="white")
        ax.axvline(values.mean(), color="#d7301f", linestyle="--", label=f"{t('mean', 'ortalama')} = {num(values.mean())}")
        ax.axvline(values.median(), color="black", linestyle=":", label=f"{t('median', 'medyan')} = {num(values.median())}")
        ax.set_title(t(f"Distribution of {lab(hist_var)}", f"{lab(hist_var)} dağılımı"))
        ax.set_xlabel(lab(hist_var))
        ax.set_ylabel(t("Number of country-years", "Ülke-yıl sayısı"))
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
**What it shows:** how often each value of the indicator occurs.

**What we observe:** the distribution is **{shape}** (skewness = {skew:.2f}); the mean
({num(values.mean())}) is {'well above' if far_above else 'close to'}
the median ({num(values.median())}). The maximum is {num(values.max())}.
{VAR_NOTES[hist_var]}

**Meaning for classification:** skewed variables with extreme values are one reason to fill
missing values with the **median** instead of the mean (Tab 3). Random Forest is not disturbed
by skewness or outliers, because it only uses thresholds.
""",
            f"""
**Ne gösteriyor:** göstergenin her değerinin ne sıklıkla görüldüğünü.

**Ne görüyoruz:** dağılım **{shape}** (çarpıklık = {num(skew, 2)}); ortalama
({num(values.mean())}), medyanın ({num(values.median())}) {'oldukça üstünde' if far_above else 'yakınında'}.
En büyük değer {num(values.max())}.
{VAR_NOTES[hist_var]}

**Sınıflandırma için anlamı:** aşırı değerler içeren çarpık değişkenler, eksik değerlerin
ortalama yerine **medyan** ile doldurulmasının nedenlerinden biridir (Sekme 3). Random Forest
çarpıklıktan veya aykırı değerlerden etkilenmez, çünkü yalnızca eşik değerler kullanır.
""",
        ))

    st.divider()

    # --- 3) Box plot -----------------------------------------------------------
    st.subheader(t("3 · Box plot: one indicator across income groups",
                   "3 · Kutu grafiği: bir göstergenin gelir gruplarına göre karşılaştırması"))
    b1, b2 = st.columns([3, 1])
    box_var = b1.selectbox(t("Variable", "Değişken"), NUMERIC_FEATURES, index=NUMERIC_FEATURES.index("agri_employment_pct"),
                           format_func=lab, key=f"box_var_{lang}")
    box_log = b2.checkbox(t("log scale", "log ölçek"), value=False, key="box_log")

    col_chart, col_text = st.columns([2, 1])
    with col_chart:
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.boxplot(data=df, x=TARGET, y=box_var, hue=TARGET, order=CLASS_ORDER, hue_order=CLASS_ORDER,
                    palette=PALETTE, fliersize=2, legend=False, ax=ax)
        if box_log:
            ax.set_yscale("log")
        ax.set_title(t(f"{lab(box_var)} by income group", f"Gelir grubuna göre {lab(box_var)}"))
        ax.set_xlabel(t("Income group", "Gelir grubu"))
        ax.set_ylabel(lab(box_var) + (t(" - log scale", " - log ölçek") if box_log else ""))
        st.pyplot(fig)
        plt.close(fig)
    with col_text:
        med = class_medians(box_var)
        monotonic = med.is_monotonic_increasing or med.is_monotonic_decreasing
        ratio = med.max() / max(med.min(), 1e-9)  # how far apart the extreme groups are
        if monotonic and ratio >= 3:
            trend = t("They change **steadily and strongly** from Low to High income.",
                      "Low'dan High gelire doğru **düzenli ve güçlü** biçimde değişiyorlar.")
            meaning = t("the boxes of the extreme groups barely overlap, so this is a **strong predictor**; "
                        "the overlap between neighbouring groups shows where the model will make mistakes.",
                        "uç grupların kutuları neredeyse hiç örtüşmüyor, yani bu **güçlü bir tahmin değişkeni**; "
                        "komşu gruplar arasındaki örtüşme modelin nerede hata yapacağını gösteriyor.")
        elif monotonic and ratio >= 1.5:
            trend = t("They change steadily but **moderately** from Low to High income.",
                      "Low'dan High gelire doğru düzenli ama **orta düzeyde** değişiyorlar.")
            meaning = t("the boxes overlap a lot, so this variable is a **moderate predictor** that helps mainly in combination with others.",
                        "kutular büyük ölçüde örtüşüyor, yani bu değişken esas olarak diğerleriyle birlikte işe yarayan **orta düzeyde bir tahmin değişkeni**.")
        else:
            trend = (t("The differences between the groups are **small**", "Gruplar arasındaki farklar **küçük**")
                     + ("." if monotonic else t(" and not steady.", " ve düzenli değil.")))
            meaning = t("the boxes overlap heavily, so this variable alone is a **weak predictor**.",
                        "kutular büyük ölçüde örtüşüyor, yani bu değişken tek başına **zayıf bir tahmin değişkeni**.")
        medians_text = ", ".join(f"*{c}* {num(v)}" for c, v in med.items())
        st.markdown(t(
            f"""
**What it shows:** the median (line), the middle 50% (box) and outliers (dots) of the
indicator in each income group.

**What we observe:** the medians are {medians_text}.
{trend}
{VAR_NOTES[box_var]}

**Meaning for classification:** {meaning}
""",
            f"""
**Ne gösteriyor:** her gelir grubunda göstergenin medyanını (çizgi), ortadaki %50'lik kısmını
(kutu) ve aykırı değerlerini (noktalar).

**Ne görüyoruz:** medyanlar şöyle: {medians_text}.
{trend}
{VAR_NOTES[box_var]}

**Sınıflandırma için anlamı:** {meaning}
""",
        ))

# =============================================================================
# TAB 3 - Pre-processing (demonstration on the whole data is allowed here)
# =============================================================================
with tab3:
    st.header(t("Data pre-processing", "Veri ön işleme"))
    st.info(t(
        "**Data leakage note:** the techniques below are *demonstrated* on the whole dataset to "
        "explain the data. For the model, imputation and encoding are steps of a scikit-learn "
        "`Pipeline` that is fitted on the **training set only** and then applied unchanged to the "
        "test set and to the input in Tab 6 (see Tab 5).",
        "**Veri sızıntısı (data leakage) notu:** aşağıdaki teknikler veriyi açıklamak için veri "
        "setinin tamamı üzerinde *gösterilmektedir*. Modelde ise doldurma (imputation) ve kodlama "
        "(encoding), **yalnızca eğitim setine** fit edilen bir scikit-learn `Pipeline`'ının "
        "adımlarıdır ve test setine ve Sekme 6'daki girdiye değiştirilmeden uygulanır (Sekme 5'e bakınız).",
    ))

    # --- 1) Missing values -----------------------------------------------------
    st.subheader(t("1 · Missing values: detection and median imputation",
                   "1 · Eksik değerler: tespit ve medyan ile doldurma"))
    missing = pd.DataFrame({
        t("missing values", "eksik değer"): df[FEATURES].isna().sum(),
        t("share", "pay"): df[FEATURES].isna().mean().map(fmt_pct),
    })
    rows_with_gaps = int(df[FEATURES].isna().any(axis=1).sum())
    share_with_gaps = int(df[FEATURES].isna().any(axis=1).mean() * 100)
    col_before, col_text = st.columns([1, 1])
    with col_before:
        st.markdown(t("**Before:** missing values per predictor", "**Önce:** değişken başına eksik değerler"))
        st.dataframe(missing, width="stretch")
    with col_text:
        st.markdown(t(
            f"""
**Why it is needed:** {rows_with_gaps:,} of {len(df):,} rows have at
least one missing value - not every country reports every indicator every year. Dropping these
rows would throw away {share_with_gaps}% of the data. Recent
scikit-learn versions can let Random Forest handle gaps internally, but explicit imputation keeps
the step transparent and fills gaps in the user's input in Tab 6 the same way.

**Method - median:** the histograms in Tab 2 show that several indicators (fertilizer use,
cereal yield, food production index) are **strongly right-skewed** with extreme values. The
median is robust to these, while the mean would be pulled up by a few extreme countries.
`region` has no missing values; any unseen category is ignored by the encoder.
""",
            f"""
**Neden gerekli:** {num(len(df), 0)} satırın {num(rows_with_gaps, 0)} tanesinde en az bir eksik değer var -
her ülke her göstergeyi her yıl bildirmiyor. Bu satırları silmek verinin %{share_with_gaps} kadarını
kaybetmek demek olurdu. scikit-learn'ün yeni sürümlerinde Random Forest eksik değerlerle
kendi içinde başa çıkabiliyor; ancak açık bir doldurma adımı süreci şeffaf tutuyor ve Sekme 6'daki
kullanıcı girdisindeki boşlukları da aynı şekilde dolduruyor.

**Yöntem - medyan:** Sekme 2'deki histogramlar, birçok göstergenin (gübre kullanımı, tahıl verimi,
gıda üretim endeksi) aşırı değerler içeren, **güçlü biçimde sağa çarpık** dağılımlara sahip olduğunu
gösteriyor. Medyan bu değerlerden etkilenmez; ortalama ise birkaç uç ülke tarafından yukarı çekilirdi.
`region` sütununda eksik değer yok; kodlayıcı (encoder) bilinmeyen bir kategoriyle karşılaşırsa onu yok sayar.
""",
        ))

    demo_imputer = SimpleImputer(strategy="median")
    imputed = pd.DataFrame(demo_imputer.fit_transform(df[NUMERIC_FEATURES]), columns=NUMERIC_FEATURES)
    example_rows = df.index[df[NUMERIC_FEATURES].isna().any(axis=1)][:5]
    col_b, col_a = st.columns(2)
    with col_b:
        st.markdown(t("**Before imputation** (rows with gaps)", "**Doldurmadan önce** (boşluklu satırlar)"))
        st.dataframe(df.loc[example_rows, ["country", "year"] + NUMERIC_FEATURES[:4]], width="stretch")
    with col_a:
        st.markdown(t("**After imputation** (gaps filled with the column median)",
                      "**Doldurmadan sonra** (boşluklar sütun medyanıyla dolduruldu)"))
        st.dataframe(
            pd.concat([df.loc[example_rows, ["country", "year"]], imputed.loc[example_rows, NUMERIC_FEATURES[:4]].round(1)], axis=1),
            width="stretch",
        )
    std_changes = ", ".join(f"{lab_short(c)}: std {num(df[c].std())} → {num(imputed[c].std())}"
                            for c in ["cereal_yield_kg_per_ha", "agri_employment_pct"])
    st.caption(t(
        "Effect on the summary statistics: the medians stay the same, the standard deviations shrink "
        f"slightly because filled values sit in the centre - {std_changes}.",
        "Özet istatistiklere etkisi: medyanlar aynı kalır, doldurulan değerler merkezde yer aldığı için "
        f"standart sapmalar biraz küçülür - {std_changes}.",
    ))

    st.divider()

    # --- 2) Correlation analysis ----------------------------------------------
    st.subheader(t("2 · Correlation analysis of the numeric predictors",
                   "2 · Sayısal tahmin değişkenlerinin korelasyon analizi"))
    corr = df[NUMERIC_FEATURES].corr()
    col_chart, col_text = st.columns([3, 2])
    with col_chart:
        fig, ax = plt.subplots(figsize=(7, 5.5))
        short = [lab_short(c) for c in NUMERIC_FEATURES]
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1,
                    xticklabels=short, yticklabels=short, ax=ax, annot_kws={"size": 8})
        ax.set_title(t("Pearson correlation between numeric predictors",
                       "Sayısal tahmin değişkenleri arasındaki Pearson korelasyonu"))
        plt.setp(ax.get_xticklabels(), rotation=40, ha="right")
        st.pyplot(fig)
        plt.close(fig)
    with col_text:
        pairs = (corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack()
                 .sort_values(key=abs, ascending=False).head(4))
        st.markdown(t("**Strongest pairs**", "**En güçlü çiftler**"))
        st.dataframe(
            pd.DataFrame({t("pair", "çift"): [f"{lab_short(a)} ↔ {lab_short(b)}" for a, b in pairs.index],
                          "r": pairs.values.round(2)}),
            hide_index=True, width="stretch",
        )
        st.markdown(t(
            """
**Interpretation:** *agriculture's share of GDP*, *employment in agriculture* and *rural
population* form a strongly related group (r ≈ 0.67-0.80): they all measure how agrarian an
economy is. *Fertilizer use* and *cereal yield* are moderately related (more inputs → higher
yields). Land-use variables are almost unrelated to the others.

**Decision:** no pair is so strongly correlated (|r| > 0.9) that one variable is a pure copy of
another, so all predictors are kept. Random Forest copes well with correlated inputs, but the
redundancy matters when reading importances in Tab 4 - correlated variables share importance.
""",
            """
**Yorum:** *tarımın GSYİH payı*, *tarımdaki istihdam* ve *kırsal nüfus* güçlü biçimde ilişkili
bir grup oluşturuyor (r ≈ 0,67-0,80): üçü de bir ekonominin ne kadar tarıma dayalı olduğunu ölçüyor.
*Gübre kullanımı* ile *tahıl verimi* orta düzeyde ilişkili (daha fazla girdi → daha yüksek verim).
Arazi kullanımı değişkenleri diğerleriyle neredeyse ilişkisiz.

**Karar:** hiçbir çift, bir değişkenin diğerinin birebir kopyası sayılacağı kadar güçlü korelasyonlu
değil (|r| > 0,9), bu yüzden tüm değişkenler tutuluyor. Random Forest korelasyonlu girdilerle iyi
başa çıkar; ancak bu tekrar eden bilgi Sekme 4'teki önem değerlerini okurken önemlidir -
korelasyonlu değişkenler önemi aralarında paylaşır.
""",
        ))

    st.divider()

    # --- 3) Encoding -----------------------------------------------------------
    st.subheader(t("3 · One-hot encoding of the categorical variable `region`",
                   "3 · Kategorik `region` değişkeninin one-hot kodlanması"))
    col_text, col_demo = st.columns([1, 2])
    with col_text:
        st.markdown(t(
            f"""
**Why it is needed:** `region` is text with {df['region'].nunique()} categories, but scikit-learn
models need numbers. The regions have **no natural order**, so instead of numbering them
(which would invent an order) each region becomes its own 0/1 column (**one-hot encoding**).

In the model this is `OneHotEncoder(handle_unknown="ignore")`, fitted on the training set.
""",
            f"""
**Neden gerekli:** `region`, {df['region'].nunique()} kategorili bir metin değişkeni; ancak
scikit-learn modelleri sayı ister. Bölgelerin **doğal bir sırası yoktur**, bu yüzden onları
numaralandırmak (bu, olmayan bir sıralama uydururdu) yerine her bölge kendi 0/1 sütununa
dönüştürülür (**one-hot encoding**).

Modelde bu adım, eğitim setine fit edilen `OneHotEncoder(handle_unknown="ignore")` ile yapılır.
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

    # --- 4) Scale check --------------------------------------------------------
    st.subheader(t("4 · Scale check: is normalization needed?", "4 · Ölçek kontrolü: normalizasyon gerekli mi?"))
    ranges = df[NUMERIC_FEATURES].agg(["min", "median", "max"]).T
    ranges[t("range (max - min)", "aralık (max - min)")] = ranges["max"] - ranges["min"]
    col_table, col_text = st.columns([3, 2])
    with col_table:
        st.dataframe(ranges.round(1).rename(index=lab), width="stretch")
    with col_text:
        st.markdown(t(
            f"""
**Observation:** the scales differ enormously - percentages lie between 0 and 100, while
cereal yield reaches {num(df['cereal_yield_kg_per_ha'].max(), 0)} kg/ha and fertilizer use
{num(df['fertilizer_kg_per_ha'].max(), 0)} kg/ha.

**Decision - no normalization:** the model in Tab 5 is a **Random Forest**. Each tree splits one
variable at a time on a threshold ("is employment in agriculture > 30%?"); rescaling a variable
moves the threshold but never changes the split, so the result is the same. Scaling would be
**required for kNN**, which uses distances - there, yields in thousands would drown out all
percentage variables.

**Outliers:** the extreme values (e.g. Faroe Islands, United Arab Emirates) are real reported
statistics, not errors, so they are kept; trees are robust to them.
""",
            f"""
**Gözlem:** ölçekler çok farklı - yüzdeler 0 ile 100 arasındayken tahıl verimi
{num(df['cereal_yield_kg_per_ha'].max(), 0)} kg/ha'ya, gübre kullanımı
{num(df['fertilizer_kg_per_ha'].max(), 0)} kg/ha'ya kadar çıkıyor.

**Karar - normalizasyon yok:** Sekme 5'teki model bir **Random Forest**. Her ağaç, değişkenleri
teker teker bir eşik değere göre böler ("tarımdaki istihdam > %30 mu?"); bir değişkeni yeniden
ölçeklemek eşiği kaydırır ama bölmeyi hiç değiştirmez, dolayısıyla sonuç aynı kalır. Ölçekleme,
uzaklık kullanan **kNN için gerekli olurdu** - orada binlerle ifade edilen verim değerleri tüm
yüzde değişkenlerini bastırırdı.

**Aykırı değerler:** uç değerler (örn. Faroe Adaları, Birleşik Arap Emirlikleri) hata değil,
gerçek bildirilmiş istatistiklerdir; bu yüzden tutuluyor. Ağaçlar bu değerlere karşı dayanıklıdır.
""",
        ))

# =============================================================================
# TAB 4 - Feature Importance (on the TRAINING set only)
# =============================================================================
with tab4:
    st.header(t("Feature importance & selection", "Özellik önemi ve seçimi"))
    st.markdown(t(
        """
Two techniques from class are used, both computed on the **training set only**:

1. **Random Forest feature importance** (`feature_importances_` of the trained model, `random_state=42`) -
   suitable because it handles our mix of numeric and one-hot encoded categorical variables and
   captures non-linear effects.
2. **Correlation coefficient analysis** - Spearman correlation of each numeric predictor with the
   income group coded as an ordered number (Low = 0 … High = 3). Spearman is used because the
   target is ordinal and several predictors are skewed.
""",
        """
Dersten iki teknik kullanılıyor; ikisi de **yalnızca eğitim seti** üzerinde hesaplanıyor:

1. **Random Forest özellik önemi** (eğitilmiş modelin `feature_importances_` değeri, `random_state=42`) -
   sayısal ve one-hot kodlanmış kategorik değişkenlerin karışımıyla çalışabildiği ve doğrusal
   olmayan etkileri yakalayabildiği için uygun.
2. **Korelasyon katsayısı analizi** - her sayısal değişkenin, sıralı bir sayı olarak kodlanmış
   gelir grubuyla (Low = 0 … High = 3) Spearman korelasyonu. Hedef sıralı (ordinal) olduğu ve
   birçok değişken çarpık dağıldığı için Spearman kullanılıyor.
""",
    ))

    # --- 1) Random Forest importance ------------------------------------------
    st.subheader(t("1 · Random Forest feature importance", "1 · Random Forest özellik önemi"))
    rf = model.named_steps["classifier"]
    raw_names = model.named_steps["preprocessor"].get_feature_names_out()
    importances = pd.Series(rf.feature_importances_, index=raw_names)
    # The one-hot columns of region are summed into one value, so every original variable gets one score
    grouped = importances.groupby(lambda n: "region" if n.startswith("cat__") else n.replace("num__", "")).sum()
    grouped = grouped.sort_values(ascending=False)

    col_chart, col_table = st.columns([2, 1])
    with col_chart:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.barh([lab(c) for c in grouped.index][::-1], grouped.values[::-1], color="#4575b4")
        ax.set_title(t("Random Forest importance (training set)", "Random Forest önemi (eğitim seti)"))
        ax.set_xlabel(t("Mean decrease in impurity (sums to 1)", "Ortalama safsızlık azalması (toplamı 1)"))
        st.pyplot(fig)
        plt.close(fig)
    with col_table:
        imp_table = pd.DataFrame({t("variable", "değişken"): [lab(c) for c in grouped.index],
                                  t("importance", "önem"): grouped.values.round(3)})
        imp_table.index = range(1, len(imp_table) + 1)
        st.dataframe(imp_table, width="stretch")
    with st.expander(t("Importance of each region column", "Her bölge sütununun önemi")):
        st.dataframe(
            importances[importances.index.str.startswith("cat__")]
            .rename(lambda n: n.replace("cat__region_", "")).sort_values(ascending=False).round(3)
            .rename(t("importance", "önem")),
            width="stretch",
        )

    # --- 2) Correlation with the target ---------------------------------------
    st.subheader(t("2 · Correlation of each numeric predictor with the income group",
                   "2 · Her sayısal değişkenin gelir grubuyla korelasyonu"))
    train_target_code = y_train.map({c: i for i, c in enumerate(CLASS_ORDER)})
    spearman = X_train[NUMERIC_FEATURES].corrwith(train_target_code, method="spearman")
    spearman = spearman.reindex(spearman.abs().sort_values(ascending=False).index)

    col_chart, col_table = st.columns([2, 1])
    with col_chart:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.barh([lab(c) for c in spearman.index][::-1], spearman.values[::-1],
                color=["#4575b4" if v > 0 else "#d7301f" for v in spearman.values[::-1]])
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlim(-1, 1)
        ax.set_title(t("Spearman correlation with income group (training set)",
                       "Gelir grubuyla Spearman korelasyonu (eğitim seti)"))
        ax.set_xlabel(t("ρ  (negative = lower in richer countries)", "ρ  (negatif = zengin ülkelerde daha düşük)"))
        st.pyplot(fig)
        plt.close(fig)
    with col_table:
        corr_table = pd.DataFrame({t("variable", "değişken"): [lab(c) for c in spearman.index],
                                   "Spearman ρ": spearman.values.round(2)})
        corr_table.index = range(1, len(corr_table) + 1)
        st.dataframe(corr_table, width="stretch")

    # --- Interpretation ---------------------------------------------------------
    st.subheader(t("Interpretation", "Yorum"))
    top3 = [lab(c) for c in grouped.index[:3]]
    top3_share = fmt_pct(grouped.iloc[:3].sum(), 0)
    region_rank = list(grouped.index).index("region") + 1
    st.markdown(t(
        f"""
- **Most important:** {top3[0]}, {top3[1]} and {top3[2]}. Together they account for
  {top3_share} of the total importance. This matches the box plots in Tab 2: these
  indicators drop sharply from *Low* to *High* income, and they also have the strongest (negative)
  correlations with the income group. It makes sense - the share of people and output in
  farming is the classic measure of how far a country's structural transformation has gone.
- **Region** ranks #{region_rank} (sum of its one-hot columns), mainly
  through *Sub-Saharan Africa*, where most low-income country-years are (Tab 1 data).
- **Inputs and productivity** (fertilizer use, cereal yield) follow: they rise with income
  (positive ρ ≈ 0.65), but are noisier because of a few extreme small economies.
- **Least important:** land-use variables and the food production index. Arable and agricultural
  land mostly reflect geography, and the food production index measures change relative to
  2014-2016 rather than the level of development - consistent with their weak correlations.
- **Comparing the two techniques:** both rank the same three "agrarian economy" variables at the
  top and the land-use variables at the bottom. Differences in the middle are expected: the three
  top variables are strongly correlated with each other (Tab 3), so the forest **shares** importance
  between them, while correlation looks at each variable alone.
""",
        f"""
- **En önemli:** {top3[0]}, {top3[1]} ve {top3[2]}. Üçü birlikte toplam önemin {top3_share} kadarını
  oluşturuyor. Bu, Sekme 2'deki kutu grafikleriyle uyumlu: bu göstergeler *Low*'dan *High* gelire
  doğru keskin biçimde düşüyor ve gelir grubuyla en güçlü (negatif) korelasyonlara da sahipler.
  Mantıklı bir sonuç - tarımdaki nüfusun ve üretimin payı, bir ülkenin yapısal dönüşümde ne kadar
  ilerlediğinin klasik ölçüsüdür.
- **Bölge** {region_rank}. sırada (one-hot sütunlarının toplamı); bunun nedeni esas olarak
  düşük gelirli ülke-yılların çoğunun bulunduğu *Sub-Saharan Africa* (Sahra Altı Afrika) bölgesi
  (Sekme 1 verisi).
- **Girdiler ve verimlilik** (gübre kullanımı, tahıl verimi) ardından geliyor: gelirle birlikte
  artıyorlar (pozitif ρ ≈ 0,65), ancak birkaç küçük uç ekonomi nedeniyle daha gürültülüler.
- **En az önemli:** arazi kullanımı değişkenleri ve gıda üretim endeksi. Ekilebilir arazi ve tarım
  arazisi büyük ölçüde coğrafyayı yansıtıyor; gıda üretim endeksi ise gelişmişlik düzeyini değil,
  2014-2016'ya göre değişimi ölçüyor - bu da zayıf korelasyonlarıyla tutarlı.
- **İki tekniğin karşılaştırması:** ikisi de aynı üç "tarıma dayalı ekonomi" değişkenini en üste,
  arazi kullanımı değişkenlerini en alta koyuyor. Ortadaki farklar beklenen bir durum: en üstteki
  üç değişken birbiriyle güçlü korelasyonlu (Sekme 3), bu yüzden orman önemi aralarında
  **paylaştırıyor**; korelasyon ise her değişkene tek başına bakıyor.
""",
    ))

    # --- Optional: feature selection -------------------------------------------
    st.subheader(t("Feature selection: do we need all predictors?",
                   "Özellik seçimi: tüm değişkenlere ihtiyacımız var mı?"))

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
    col_chart, col_text = st.columns([2, 1])
    with col_chart:
        fig, ax = plt.subplots(figsize=(7, 3.5))
        ax.plot(topk["k"], topk["accuracy"], marker="o", color="#4575b4")
        ax.axhline(accuracy, color="#d7301f", linestyle="--",
                   label=t(f"all features: {fmt_pct(accuracy)}", f"tüm değişkenler: {fmt_pct(accuracy)}"))
        ax.set_title(t("Test accuracy with the top-k features (ranking from Random Forest)",
                       "En önemli k değişkenle test doğruluğu (Random Forest sıralaması)"))
        ax.set_xlabel(t("Number of top-ranked features used", "Kullanılan en önemli değişken sayısı"))
        ax.set_ylabel(t("Test accuracy", "Test doğruluğu"))
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)
        st.dataframe(
            pd.DataFrame({
                t("k (top features)", "k (en önemli değişkenler)"): topk["k"],
                t("added feature", "eklenen değişken"): topk["feature"].map(lab),
                t("test accuracy", "test doğruluğu"): topk["accuracy"].map(fmt_pct),
            }),
            hide_index=True, width="stretch",
        )
    with col_text:
        best = topk.loc[topk["accuracy"].idxmax()]
        last = topk.iloc[-1]
        st.markdown(t(
            f"""
**Result:** one feature alone reaches {fmt_pct(topk.loc[0, 'accuracy'])}; with the top 3 it is
already {fmt_pct(topk.loc[2, 'accuracy'])}, close to the {fmt_pct(accuracy)} of the full model. The
highest value ({fmt_pct(best['accuracy'])}) is reached with k = {int(best['k'])};
after that the extra, weaker variables do not help.

**How big are these differences?** k = {int(last['k'])} uses exactly the same
features as the full model, only in another column order, yet gives {fmt_pct(last['accuracy'])}
instead of {fmt_pct(accuracy)}. Differences of 1-2 percentage points are therefore mostly **random
variation** in how the trees are built.

**Decision:** the final model **keeps all predictors**. Picking *k* by looking at the test
accuracy would itself use test information (a form of leakage), and the gain is within the noise.
The experiment mainly confirms the ranking: a few "agrarian economy" indicators carry most of
the signal.
""",
            f"""
**Sonuç:** tek bir değişken tek başına {fmt_pct(topk.loc[0, 'accuracy'])} doğruluğa ulaşıyor; en önemli
3 değişkenle doğruluk {fmt_pct(topk.loc[2, 'accuracy'])} oluyor; bu, tam modelin {fmt_pct(accuracy)}
değerine yakın. En yüksek değere ({fmt_pct(best['accuracy'])}) k = {int(best['k'])} ile
ulaşılıyor; sonrasında eklenen zayıf değişkenler katkı sağlamıyor.

**Bu farklar ne kadar büyük?** k = {int(last['k'])}, tam modelle tamamen aynı değişkenleri yalnızca
farklı bir sütun sırasıyla kullanıyor, buna rağmen {fmt_pct(accuracy)} yerine {fmt_pct(last['accuracy'])}
veriyor. Yani 1-2 puanlık farklar büyük ölçüde ağaçların kurulmasındaki **rastgele değişkenlikten**
kaynaklanıyor.

**Karar:** nihai model **tüm değişkenleri koruyor**. *k*'yi test doğruluğuna bakarak seçmek, test
bilgisini kullanmak anlamına gelir (bir tür sızıntı) ve elde edilen kazanç gürültü sınırları içinde.
Deney esas olarak sıralamayı doğruluyor: sinyalin çoğunu birkaç "tarıma dayalı ekonomi" göstergesi taşıyor.
""",
        ))

# =============================================================================
# TAB 5 - Classification Model
# =============================================================================
with tab5:
    st.header(t("Classification model", "Sınıflandırma modeli"))
    col_main, col_perf = st.columns([3, 1])
    n_test_countries = df.loc[X_test.index, "iso3"].nunique()

    # Model performance beside the model area (also in the sidebar)
    with col_perf:
        st.markdown(t("#### Test performance", "#### Test performansı"))
        st.metric(t("Accuracy", "Doğruluk"), fmt_pct(accuracy))
        st.metric(t("Error rate (1 - accuracy)", "Hata oranı (1 - doğruluk)"), fmt_pct(error_rate))
        st.caption(t(f"{len(y_test):,} test rows from {n_test_countries} countries never seen in training.",
                     f"Eğitimde hiç görülmemiş {n_test_countries} ülkeden {len(y_test)} test satırı."))

    with col_main:
        # --- Train / test split ------------------------------------------------
        st.subheader(t("1 · Train / test split (80 / 20, grouped by country)",
                       "1 · Eğitim / test ayrımı (80 / 20, ülkeye göre gruplu)"))
        set_names = [t("training set", "eğitim seti"), t("test set", "test seti")]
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
The data are split with `GroupShuffleSplit(test_size=0.2, random_state=42)` using the country
code as group: **20% of the countries** go to the test set with all their years. A normal random
row split would put, for example, *Türkiye 2015* in training and *Türkiye 2016* in testing. These
two rows are almost identical, so the model could simply "recognise" the country and the test
accuracy would look better than it really is (**data leakage**). With the grouped split, the
test answers the honest question: *how well does the model classify a country it has never seen?*

All four classes appear in both sets. Their proportions differ somewhat (the test set has more
*Lower-middle* and fewer *High* rows), because whole countries are moved at once and a grouped
split cannot stratify exactly. This is why the per-class results below are also shown.
""",
            """
Veri, ülke kodu grup olarak kullanılarak `GroupShuffleSplit(test_size=0.2, random_state=42)` ile
bölünüyor: **ülkelerin %20'si** tüm yıllarıyla birlikte test setine gidiyor. Normal, rastgele bir
satır ayrımı örneğin *Türkiye 2015*'i eğitime, *Türkiye 2016*'yı teste koyabilirdi. Bu iki satır
neredeyse aynı olduğu için model ülkeyi basitçe "tanıyabilir" ve test doğruluğu gerçekte olduğundan
daha iyi görünürdü (**veri sızıntısı**). Gruplu ayrımla test, dürüst bir soruya cevap veriyor:
*model daha önce hiç görmediği bir ülkeyi ne kadar iyi sınıflandırıyor?*

Dört sınıfın hepsi iki sette de var. Oranları biraz farklı (test setinde daha fazla *Lower-middle*
ve daha az *High* satır var), çünkü ülkeler bütün olarak taşınıyor ve gruplu bir ayrım tam olarak
tabakalandırma (stratify) yapamıyor. Bu yüzden aşağıda sınıf bazındaki sonuçlar da gösteriliyor.
""",
        ))
        with st.expander(t("Countries in the test set", "Test setindeki ülkeler")):
            st.write(", ".join(sorted(df.loc[X_test.index, "country"].unique())))

        # --- Pipeline ----------------------------------------------------------
        st.subheader(t("2 · Leakage-free pipeline", "2 · Sızıntısız pipeline"))
        st.code(
            """Pipeline([
    ("preprocessor", ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), NUMERIC_FEATURES),        # 8 indicators
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["region"]),
    ])),
    ("classifier", RandomForestClassifier(n_estimators=200, random_state=42)),
])
model.fit(X_train, y_train)     # medians and region list are learned from the training set only""",
            language="python",
        )
        st.markdown(t(
            """
Every step that learns something from the data (the **medians** for imputation and the **list of
regions** for encoding) is fitted inside `model.fit(X_train, y_train)`. The test set and the user's
input in Tab 6 are passed to the same `model.predict()`, so they are transformed with the
training statistics. **No scaler** is used - see the scale check in Tab 3.
""",
            """
Veriden bir şey öğrenen her adım (doldurma için **medyanlar** ve kodlama için **bölge listesi**)
`model.fit(X_train, y_train)` içinde fit ediliyor. Test seti ve Sekme 6'daki kullanıcı girdisi aynı
`model.predict()` fonksiyonuna veriliyor, böylece eğitim istatistikleriyle dönüştürülüyorlar.
**Ölçekleyici (scaler) kullanılmıyor** - Sekme 3'teki ölçek kontrolüne bakınız.
""",
        ))

        # --- Why Random Forest -------------------------------------------------
        st.subheader(t("3 · Why Random Forest instead of kNN?", "3 · Neden kNN yerine Random Forest?"))
        st.markdown(t(
            """
- **Scale:** our indicators range from percentages to tens of thousands of kg/ha. Random Forest
  is not affected by scale, while kNN would need careful normalization.
- **Skewness and outliers:** trees only use thresholds, so the extreme values of a few small
  economies do not distort the model; in kNN they would distort the distances.
- **Mixed data types:** numeric indicators and one-hot encoded regions work together naturally.
- **Interpretability:** Random Forest provides the feature importances used in Tab 4.
- **Settings:** 200 trees (enough for stable results) and `random_state=42` so the results are
  reproducible; other hyper-parameters are left at their defaults to avoid tuning on the test set.
""",
            """
- **Ölçek:** göstergelerimiz yüzdelerden on binlerce kg/ha'ya kadar uzanıyor. Random Forest
  ölçekten etkilenmez; kNN ise dikkatli bir normalizasyon gerektirirdi.
- **Çarpıklık ve aykırı değerler:** ağaçlar yalnızca eşik değerler kullandığı için birkaç küçük
  ekonominin uç değerleri modeli bozmaz; kNN'de bu değerler uzaklıkları bozardı.
- **Karışık veri tipleri:** sayısal göstergeler ve one-hot kodlanmış bölgeler doğal olarak birlikte çalışır.
- **Yorumlanabilirlik:** Random Forest, Sekme 4'te kullanılan özellik önemlerini sağlar.
- **Ayarlar:** 200 ağaç (kararlı sonuçlar için yeterli) ve sonuçların tekrarlanabilir olması için
  `random_state=42`; test seti üzerinde ayar yapmamak için diğer hiperparametreler varsayılan değerlerinde bırakıldı.
""",
        ))

        # --- Evaluation --------------------------------------------------------
        st.subheader(t("4 · Where does the model make mistakes?", "4 · Model nerede hata yapıyor?"))
        cm = confusion_matrix(y_test, y_pred, labels=CLASS_ORDER)
        col_cm, col_text = st.columns([3, 2])
        with col_cm:
            fig, ax = plt.subplots(figsize=(5.5, 4.5))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASS_ORDER,
                        yticklabels=CLASS_ORDER, cbar=False, ax=ax)
            ax.set_title(t("Confusion matrix (test set)", "Karışıklık matrisi (test seti)"))
            ax.set_xlabel(t("Predicted income group", "Tahmin edilen gelir grubu"))
            ax.set_ylabel(t("True income group", "Gerçek gelir grubu"))
            st.pyplot(fig)
            plt.close(fig)
        with col_text:
            errors = cm.sum() - np.trace(cm)
            adjacent = sum(cm[i, j] for i in range(4) for j in range(4) if abs(i - j) == 1)
            st.markdown(t(
                f"""
**Reading the matrix:** the diagonal shows correct predictions. Of the {errors} errors,
**{adjacent} ({fmt_pct(adjacent / errors, 0)}) are between neighbouring groups** (e.g. *Lower-middle*
predicted as *Upper-middle*); the model almost never confuses *Low* with *High*.

This is expected: the income groups are cut-offs on a continuous scale, and countries close to
a threshold have very similar agriculture. The accuracy of {fmt_pct(accuracy)} should be compared with
the about 25% of random guessing among four classes.
""",
                f"""
**Matrisin okunuşu:** köşegen doğru tahminleri gösterir. {errors} hatanın **{adjacent} tanesi
({fmt_pct(adjacent / errors, 0)}) komşu gruplar arasında** (örn. *Lower-middle*'ın *Upper-middle*
olarak tahmin edilmesi); model *Low* ile *High*'ı neredeyse hiç karıştırmıyor.

Bu beklenen bir durum: gelir grupları sürekli bir ölçek üzerindeki eşiklerdir ve bir eşiğe yakın
ülkelerin tarım yapıları birbirine çok benzer. {fmt_pct(accuracy)} doğruluk, dört sınıf arasında
rastgele tahminin verdiği yaklaşık %25 ile karşılaştırılmalıdır.
""",
            ))
        report = pd.DataFrame(classification_report(y_test, y_pred, labels=CLASS_ORDER, output_dict=True)).T
        st.markdown(t("**Precision, recall and F1-score per class (test set)**",
                      "**Sınıf bazında precision, recall ve F1-skoru (test seti)**"))
        st.dataframe(report.loc[CLASS_ORDER, ["precision", "recall", "f1-score", "support"]].round(2), width="stretch")
        st.caption(t(
            "The middle groups are the hardest (lowest recall), because they overlap with the groups "
            "on both sides - as already visible in the scatter and box plots of Tab 2.",
            "Orta gruplar en zor olanlar (en düşük recall), çünkü her iki taraftaki gruplarla da "
            "örtüşüyorlar - bu, Sekme 2'deki saçılım ve kutu grafiklerinde de görülüyordu.",
        ))

# =============================================================================
# TAB 6 - Make a Prediction
# =============================================================================
with tab6:
    st.header(t("Make a prediction", "Tahmin yap"))
    st.markdown(t(
        "Enter the agricultural indicators of a country (real or hypothetical) and the model predicts "
        "its income group. You can start from typical values or load a real country-year from the data. "
        "Leave a field **empty** if the value is unknown - the pipeline then fills it with the "
        "**training-set median**, exactly as during training.",
        "Bir ülkenin (gerçek veya varsayımsal) tarım göstergelerini girin, model gelir grubunu tahmin "
        "etsin. Tipik değerlerle başlayabilir ya da veriden gerçek bir ülke-yıl yükleyebilirsiniz. "
        "Değer bilinmiyorsa alanı **boş** bırakın - pipeline onu, eğitimde olduğu gibi, "
        "**eğitim seti medyanıyla** doldurur.",
    ))

    # Starting point for the form. The option values are language-independent ids,
    # only their display text is translated (so switching language keeps the selection).
    MEDIAN_OPTION = "__median__"
    latest = df.sort_values("year").groupby("country").tail(1).sort_values("country")
    options = [MEDIAN_OPTION] + [f"{r.country} ({r.year})" for r in latest.itertuples()]
    start = st.selectbox(
        t("Start from", "Başlangıç değerleri"), options, key=f"pred_start_{lang}",
        format_func=lambda o: t("Typical values (training-set medians)", "Tipik değerler (eğitim seti medyanları)")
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

    col_form, col_result = st.columns([3, 2])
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
                        placeholder=t("unknown → training median", "bilinmiyor → eğitim medyanı"),
                        key=f"in_{col}_{start}",
                    )
            submitted = st.form_submit_button(t("Predict income group", "Gelir grubunu tahmin et"), type="primary")

    with col_result:
        st.markdown(t("#### Model reliability", "#### Modelin güvenilirliği"))
        m1, m2 = st.columns(2)
        m1.metric(t("Test accuracy", "Test doğruluğu"), fmt_pct(accuracy))
        m2.metric(t("Error rate", "Hata oranı"), fmt_pct(error_rate))
        st.caption(t("Errors are almost always between neighbouring income groups (see Tab 5).",
                     "Hatalar neredeyse her zaman komşu gelir grupları arasında (Sekme 5'e bakınız)."))

        if submitted:
            # One-row DataFrame with exactly the training columns -> same Pipeline, same pre-processing
            user_X = pd.DataFrame([inputs])[FEATURES].astype({c: float for c in NUMERIC_FEATURES})
            prediction = model.predict(user_X)[0]
            proba = pd.Series(model.predict_proba(user_X)[0], index=model.classes_).reindex(CLASS_ORDER)

            st.markdown(t("#### Prediction", "#### Tahmin"))
            result_text = t(f"{prediction} income", f"{prediction} ({CLASS_TR[prediction]} gelir)")
            st.markdown(
                f"<div style='padding:0.8rem 1rem;border-radius:0.5rem;background:{PALETTE[prediction]};"
                f"color:{'#1a1a1a' if prediction in ('Lower-middle', 'Upper-middle') else 'white'};"
                f"font-size:1.4rem;font-weight:600;text-align:center'>{result_text}</div>",
                unsafe_allow_html=True,
            )
            st.write("")

            fig, ax = plt.subplots(figsize=(5, 2.8))
            ax.barh(proba.index[::-1], proba.values[::-1], color=[PALETTE[c] for c in proba.index[::-1]])
            for i, v in enumerate(proba.values[::-1]):
                ax.text(v + 0.01, i, fmt_pct(v, 0), va="center")
            ax.set_xlim(0, 1.1)
            ax.set_title(t("Class probabilities (share of trees voting)", "Sınıf olasılıkları (oy veren ağaçların payı)"))
            ax.set_xlabel(t("Probability", "Olasılık"))
            st.pyplot(fig)
            plt.close(fig)

            unknown = [lab(c) for c in NUMERIC_FEATURES if inputs[c] is None]
            if unknown:
                st.caption(t("Filled with the training median: ", "Eğitim medyanıyla dolduruldu: ") + "; ".join(unknown))
            if proba.max() < 0.5:
                st.warning(t("The model is uncertain (no class above 50%) - the country is probably close to an income threshold.",
                             "Model kararsız (hiçbir sınıf %50'nin üstünde değil) - ülke muhtemelen bir gelir eşiğine yakın."))

            if start_row is not None:
                in_training = start_row["iso3"] in set(df.loc[X_train.index, "iso3"])
                actual = start_row[TARGET]
                st.markdown(t(f"**Actual income group of {start}:** {actual}",
                              f"**{start} için gerçek gelir grubu:** {actual} ({CLASS_TR[actual]})"))
                st.caption(t("(refers to the original values of this country - if you changed inputs, the prediction is for your edited values)",
                             "(bu ülkenin orijinal değerlerine aittir - girdileri değiştirdiyseniz tahmin sizin girdiğiniz değerler içindir)"))
                if in_training:
                    st.caption(t("Note: this country was in the training set, so this is not an independent test.",
                                 "Not: bu ülke eğitim setindeydi, yani bu bağımsız bir test değil."))
                else:
                    st.caption(t("This country is in the test set - the model never saw it during training.",
                                 "Bu ülke test setinde - model onu eğitim sırasında hiç görmedi."))
        else:
            st.info(t("Fill in the form and click **Predict income group**.",
                      "Formu doldurun ve **Gelir grubunu tahmin et** butonuna tıklayın."))
