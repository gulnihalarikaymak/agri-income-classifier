"""
Build data/agri_income.csv from the raw World Bank files in data/raw/.

Sources (World Bank, CC BY 4.0):
  - World Development Indicators, via API v2 (https://api.worldbank.org/v2)
  - Historical income classifications, OGHIST.xlsx
    (https://datahelpdesk.worldbank.org/knowledgebase/articles/906519)

Each output row = one country in one year (2000-2021).
Target = World Bank income group for that year's GNI (Low / Lower-middle / Upper-middle / High).
Missing predictor values are KEPT on purpose: they are handled in the app (imputation inside the Pipeline).
"""
import json
from pathlib import Path

import openpyxl
import pandas as pd

RAW = Path("data/raw")
OUT = Path("data/agri_income.csv")
YEARS = range(2000, 2022)

INDICATORS = {
    "NV.AGR.TOTL.ZS": "agri_value_added_pct_gdp",
    "SL.AGR.EMPL.ZS": "agri_employment_pct",
    "AG.YLD.CREL.KG": "cereal_yield_kg_per_ha",
    "AG.CON.FERT.ZS": "fertilizer_kg_per_ha",
    "AG.LND.ARBL.ZS": "arable_land_pct",
    "AG.LND.AGRI.ZS": "agri_land_pct",
    "SP.RUR.TOTL.ZS": "rural_population_pct",
    "AG.PRD.FOOD.XD": "food_production_index",
}
INCOME_LABELS = {"L": "Low", "LM": "Lower-middle", "UM": "Upper-middle", "H": "High"}

# 1) Country metadata: keep real countries only (aggregates such as "World" have region "Aggregates")
countries = pd.DataFrame(
    [
        {"iso3": c["id"], "country": c["name"], "region": c["region"]["value"]}
        for c in json.loads((RAW / "countries.json").read_text(encoding="utf-8"))
        if c["region"]["value"] != "Aggregates"
    ]
)

# 2) Indicators: long format -> one column per indicator
frames = []
for code, name in INDICATORS.items():
    rows = json.loads((RAW / f"{code}.json").read_text(encoding="utf-8"))
    df = pd.DataFrame(
        [{"iso3": r["countryiso3code"], "year": int(r["date"]), name: r["value"]} for r in rows]
    )
    frames.append(df.set_index(["iso3", "year"]))
indicators = pd.concat(frames, axis=1).reset_index()

# 3) Income groups from OGHIST. Calendar-year columns start at column C (index 2) = 1987
#    and run without gaps (some header cells are formulas, so we use the position).
ws = openpyxl.load_workbook(RAW / "OGHIST.xlsx", read_only=True)["Country Analytical History"]
labels = []
for row in ws.iter_rows(min_row=7, values_only=True):
    iso3 = row[0]
    if not iso3 or not isinstance(iso3, str) or len(iso3) != 3:
        continue
    for idx in range(2, len(row)):
        year = 1985 + idx
        if year in YEARS and row[idx] in INCOME_LABELS:
            labels.append({"iso3": iso3, "year": year, "income_group": INCOME_LABELS[row[idx]]})
labels = pd.DataFrame(labels)

# 4) Merge and keep rows that have a target and at least half of the predictors
data = labels.merge(countries, on="iso3").merge(indicators, on=["iso3", "year"], how="left")
predictors = list(INDICATORS.values())
data = data[data[predictors].notna().sum(axis=1) >= len(predictors) / 2]

data = data[["country", "iso3", "year", "region"] + predictors + ["income_group"]]
data = data.sort_values(["country", "year"]).reset_index(drop=True)
OUT.parent.mkdir(exist_ok=True)
data.to_csv(OUT, index=False)
print(f"Saved {OUT}: {data.shape[0]} rows, {data['iso3'].nunique()} countries")
