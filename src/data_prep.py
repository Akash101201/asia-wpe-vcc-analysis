"""Data preparation and standardized World Bank / UN metadata for 43 Asian countries (1995-2024)."""

from pathlib import Path
import pandas as pd
import numpy as np

DATA_PATH = Path(__file__).resolve().parent.parent / "Asian_Countries_Standardized_Master_1995_2024.csv"

RENAME_MAP = {
    "Entity": "country",
    "Code": "iso3",
    "Year": "year",
    "Women's political empowerment overall": "WPE",
    "Women's civil liberties": "WCL",
    "Women's civil society participation": "WPCS",
    "Women's political participation": "WPP",
    "Social": "soc",
    "Economic": "eco",
    "Governance": "gov",
    "Readiness": "adg",
    "Vulnerability": "VCC",
}

# Verified 43-country classification table (World Bank FY2024 Income & FCS, UN Sub-region & LDC)
# Columns: iso3 -> (subregion, core_asia, income_group, fragile_fcs, ldc, small_state, island)
COUNTRY_META = {
    # South Asia (8)
    "AFG": ("South Asia", 1, "Low", 1, 1, 0, 0),
    "BGD": ("South Asia", 1, "Lower-Middle", 0, 1, 0, 0),
    "BTN": ("South Asia", 1, "Lower-Middle", 0, 0, 1, 0),  # Graduated UN LDC Dec 2023
    "IND": ("South Asia", 1, "Lower-Middle", 0, 0, 0, 0),
    "MDV": ("South Asia", 1, "Upper-Middle", 0, 0, 1, 1),
    "NPL": ("South Asia", 1, "Lower-Middle", 0, 1, 0, 0),
    "PAK": ("South Asia", 1, "Lower-Middle", 0, 0, 0, 0),
    "LKA": ("South Asia", 1, "Lower-Middle", 0, 0, 0, 1),
    # East Asia (5)
    "CHN": ("East Asia", 1, "Upper-Middle", 0, 0, 0, 0),
    "JPN": ("East Asia", 1, "High", 0, 0, 0, 1),
    "PRK": ("East Asia", 1, "Low", 0, 0, 0, 0),  # Missing Economic for all 30 years
    "KOR": ("East Asia", 1, "High", 0, 0, 0, 0),
    "MNG": ("East Asia", 1, "Upper-Middle", 0, 0, 1, 0),
    # Southeast Asia (10)
    "KHM": ("Southeast Asia", 1, "Lower-Middle", 0, 1, 0, 0),
    "TLS": ("Southeast Asia", 1, "Lower-Middle", 1, 1, 1, 1),
    "IDN": ("Southeast Asia", 1, "Upper-Middle", 0, 0, 0, 1),
    "LAO": ("Southeast Asia", 1, "Lower-Middle", 0, 1, 0, 0),
    "MYS": ("Southeast Asia", 1, "Upper-Middle", 0, 0, 0, 0),
    "MMR": ("Southeast Asia", 1, "Lower-Middle", 1, 1, 0, 0),
    "PHL": ("Southeast Asia", 1, "Lower-Middle", 0, 0, 0, 1),
    "SGP": ("Southeast Asia", 1, "High", 0, 0, 1, 1),
    "THA": ("Southeast Asia", 1, "Upper-Middle", 0, 0, 0, 0),
    "VNM": ("Southeast Asia", 1, "Lower-Middle", 0, 0, 0, 0),
    # Central Asia (4)
    "KAZ": ("Central Asia", 1, "Upper-Middle", 0, 0, 0, 0),
    "KGZ": ("Central Asia", 1, "Lower-Middle", 0, 0, 0, 0),
    "TJK": ("Central Asia", 1, "Lower-Middle", 0, 0, 0, 0),
    "UZB": ("Central Asia", 1, "Lower-Middle", 0, 0, 0, 0),
    # West Asia / MENA & Caucasus / Transcontinental (16)
    "ARM": ("West Asia & Caucasus", 0, "Upper-Middle", 0, 0, 1, 0),
    "AZE": ("West Asia & Caucasus", 0, "Upper-Middle", 0, 0, 0, 0),
    "BHR": ("West Asia & Caucasus", 0, "High", 0, 0, 1, 1),
    "CYP": ("West Asia & Caucasus", 0, "High", 0, 0, 1, 1),
    "GEO": ("West Asia & Caucasus", 0, "Upper-Middle", 0, 0, 1, 0),
    "IRN": ("West Asia & Caucasus", 0, "Upper-Middle", 0, 0, 0, 0),
    "IRQ": ("West Asia & Caucasus", 0, "Upper-Middle", 1, 0, 0, 0),
    "ISR": ("West Asia & Caucasus", 0, "High", 0, 0, 0, 0),
    "JOR": ("West Asia & Caucasus", 0, "Lower-Middle", 0, 0, 0, 0),
    "KWT": ("West Asia & Caucasus", 0, "High", 0, 0, 1, 0),
    "LBN": ("West Asia & Caucasus", 0, "Lower-Middle", 1, 0, 0, 0),
    "RUS": ("West Asia & Caucasus", 0, "High", 0, 0, 0, 0),
    "SYR": ("West Asia & Caucasus", 0, "Low", 1, 0, 0, 0),
    "TUR": ("West Asia & Caucasus", 0, "Upper-Middle", 0, 0, 0, 0),
    "ARE": ("West Asia & Caucasus", 0, "High", 0, 0, 0, 0),
    "YEM": ("West Asia & Caucasus", 0, "Low", 1, 1, 0, 0),
}


def load_master_data(path: Path = DATA_PATH) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load master CSV, attach metadata, and return (df_43, df_42, df_5yr)."""
    df = pd.read_csv(path, encoding="utf-8-sig").rename(columns=RENAME_MAP)
    df["iso3"] = df["iso3"].str.strip()
    df["country"] = df["country"].str.strip()
    df["year"] = df["year"].astype(int)

    # Verify complete metadata coverage
    missing_meta = set(df["iso3"].unique()) - set(COUNTRY_META.keys())
    if missing_meta:
        raise ValueError(f"Unmapped ISO3 codes: {missing_meta}")

    meta_df = pd.DataFrame.from_dict(
        COUNTRY_META,
        orient="index",
        columns=["subregion", "core_asia", "income_group", "fragile_fcs", "ldc", "small_state", "island"],
    ).reset_index().rename(columns={"index": "iso3"})

    df = df.merge(meta_df, on="iso3", how="left")
    df["small_or_island"] = ((df["small_state"] == 1) | (df["island"] == 1)).astype(int)
    df["income_3grp"] = df["income_group"].replace({"Low": "Low & Lower-Middle", "Lower-Middle": "Low & Lower-Middle"})
    df["period_5yr"] = ((df["year"] - 1995) // 5) + 1  # 1..6 for 1995-99 .. 2020-24
    df = df.sort_values(["iso3", "year"]).reset_index(drop=True)

    # Balanced 42-country panel (drops PRK which lacks Economic for all years)
    df_42 = df.dropna(subset=["eco"]).copy().reset_index(drop=True)

    # 5-year non-overlapping averages on balanced 42-country panel (N=42, T=6)
    num_cols = ["VCC", "WPE", "WCL", "WPCS", "WPP", "soc", "eco", "gov", "adg"]
    static_cols = ["country", "subregion", "core_asia", "income_group", "income_3grp",
                   "fragile_fcs", "ldc", "small_state", "island", "small_or_island"]
    agg_dict = {c: "mean" for c in num_cols}
    for c in static_cols:
        agg_dict[c] = "first"
    df_5yr = (
        df_42.groupby(["iso3", "period_5yr"], as_index=False)
        .agg(agg_dict)
        .sort_values(["iso3", "period_5yr"])
        .reset_index(drop=True)
    )

    return df, df_42, df_5yr
