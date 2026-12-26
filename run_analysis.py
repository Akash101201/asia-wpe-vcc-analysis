"""Master reproducible runner for Asian WPE & Climate Change Vulnerability Analysis (1995-2024)."""

from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd

from src.data_prep import load_master_data
from src.panel_models import (
    run_diagnostics,
    run_table1_baseline_and_upgraded,
    run_table2_components,
    run_table3_dynamics_nonlinearity_quantiles,
)
from src.channels_and_robustness import (
    run_table4_channels,
    run_table5_subgroups_and_time,
    run_table6_robustness_and_jackknife,
    run_table7_system_gmm,
)
from src.plots import (
    plot_fig1_trends,
    plot_fig2_estimators,
    plot_fig3_components_and_lags,
    plot_fig4_subgroups,
    plot_fig5_marginal_effects,
    plot_fig6_jackknife_and_quantiles,
)

BASE_DIR = Path(__file__).resolve().parent
TABLES_DIR = BASE_DIR / "outputs" / "tables"
FIGURES_DIR = BASE_DIR / "outputs" / "figures"


def _assert_clean_df(name: str, df: pd.DataFrame, allow_nan_cols: set[str] | None = None):
    allow = allow_nan_cols or set()
    num_df = df.select_dtypes(include=[np.number])
    for col in num_df.columns:
        vals = num_df[col].values
        if np.any(np.isinf(vals)):
            raise AssertionError(f"[{name}] Infinite value found in column '{col}'")
        if col not in allow and np.any(np.isnan(vals)):
            raise AssertionError(f"[{name}] Unexpected NaN found in column '{col}'")


def main():
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("1. Loading master dataset and country classifications...")
    df_43, df_42, df_5yr = load_master_data()
    assert len(df_43) == 1290 and df_43["iso3"].nunique() == 43
    assert len(df_42) == 1260 and df_42["iso3"].nunique() == 42
    assert len(df_5yr) == 252 and df_5yr["iso3"].nunique() == 42
    print(f"   Loaded df_43={df_43.shape}, df_42={df_42.shape}, df_5yr={df_5yr.shape}")

    print("2. Running diagnostic battery...")
    diag = run_diagnostics(df_43, df_42)
    diag["desc"].to_csv(TABLES_DIR / "diag_descriptive_stats.csv", index=False)
    diag["corr"].to_csv(TABLES_DIR / "diag_correlation_matrix.csv")
    diag["vif"].to_csv(TABLES_DIR / "diag_vif.csv", index=False)
    diag["tests"].to_csv(TABLES_DIR / "diag_specification_tests.csv", index=False)
    diag["unit_roots"].to_csv(TABLES_DIR / "diag_unit_roots.csv", index=False)

    print("3. Estimating Table 1 (Baseline vs. Upgraded 2-Way FE)...")
    t1 = run_table1_baseline_and_upgraded(df_43, df_42)
    _assert_clean_df("Table 1", t1, allow_nan_cols={"soc_coef", "soc_se", "soc_p", "gov_coef", "gov_se", "gov_p", "eco_coef", "eco_se", "eco_p", "adg_coef", "adg_se", "adg_p", "r2_within", "r2_overall"})
    t1.to_csv(TABLES_DIR / "table1_baseline_and_upgraded.csv", index=False)

    print("4. Estimating Table 2 (WPE Components & Horserace)...")
    t2 = run_table2_components(df_42)
    _assert_clean_df("Table 2", t2)
    t2.to_csv(TABLES_DIR / "table2_components.csv", index=False)

    print("5. Estimating Table 3 (Distributed Lags, Asymmetry, Nonlinearity, Quantiles)...")
    t3 = run_table3_dynamics_nonlinearity_quantiles(df_42)
    for k, df_sub in t3.items():
        _assert_clean_df(f"Table 3 ({k})", df_sub)
        df_sub.to_csv(TABLES_DIR / f"table3_{k}.csv", index=False)

    print("6. Estimating Table 4 (Moderation + Formal Mediation with 400-draw cluster bootstrap)...")
    t4 = run_table4_channels(df_42, n_boot=400, seed=42)
    _assert_clean_df("Table 4 Moderation", t4["moderation"])
    _assert_clean_df("Table 4 Mediation", t4["mediation"])
    t4["moderation"].to_csv(TABLES_DIR / "table4_moderation.csv", index=False)
    t4["mediation"].to_csv(TABLES_DIR / "table4_mediation.csv", index=False)

    print("7. Estimating Table 5 (Subgroup & Temporal Heterogeneity)...")
    t5 = run_table5_subgroups_and_time(df_43, df_42)
    _assert_clean_df("Table 5", t5)
    t5.to_csv(TABLES_DIR / "table5_subgroups_and_time.csv", index=False)

    print("8. Estimating Table 6 (Fractional Logit, Tobit, DFE/ECM, Shocks & 42-Country Jackknife)...")
    t6 = run_table6_robustness_and_jackknife(df_42)
    for k, df_sub in t6.items():
        _assert_clean_df(f"Table 6 ({k})", df_sub)
        df_sub.to_csv(TABLES_DIR / f"table6_{k}.csv", index=False)

    print("9. Estimating Table 7 (Two-Step System GMM — 5-Yr Avg & Annual Collapsed)...")
    t7 = run_table7_system_gmm(df_42, df_5yr)
    _assert_clean_df("Table 7", t7, allow_nan_cols={"lr_wpe", "lr_wpe_se"})
    assert bool(t7["inst_lt_countries"].all()), "Instrument proliferation detected in System GMM!"
    t7.to_csv(TABLES_DIR / "table7_system_gmm.csv", index=False)

    print("10. Generating 6 publication-grade figures...")
    figs = [
        plot_fig1_trends(df_43, FIGURES_DIR),
        plot_fig2_estimators(t1, t6, t7, FIGURES_DIR),
        plot_fig3_components_and_lags(t2, t3, FIGURES_DIR),
        plot_fig4_subgroups(t5, FIGURES_DIR),
        plot_fig5_marginal_effects(t4, FIGURES_DIR),
        plot_fig6_jackknife_and_quantiles(t1, t3, t6, FIGURES_DIR),
    ]
    for f in figs:
        assert f.exists() and f.stat().st_size > 10_000, f"Figure missing or empty: {f}"

    # Print comprehensive console digest for verification
    print("\n================ DIAGNOSTICS ================")
    print(diag["tests"].to_string(index=False))
    print("\n--- VIF ---")
    print(diag["vif"].to_string(index=False))
    print("\n--- Unit Roots (Maddala-Wu Fisher) ---")
    print(diag["unit_roots"].to_string(index=False))

    print("\n================ TABLE 1: BASELINE vs UPGRADED ================")
    print(t1[["spec", "WPE_fmt", "soc_fmt", "gov_fmt", "eco_fmt", "adg_fmt", "r2_within", "obs", "countries"]].to_string(index=False))

    print("\n================ TABLE 2: COMPONENTS ================")
    print(t2[["component", "model", "fmt", "r2_within"]].to_string(index=False))

    print("\n================ TABLE 3: LAGS / ASYMMETRY / QUADRATIC / QUANTILES ================")
    print("--- Lags ---")
    print(t3["lags"].to_string(index=False))
    print("--- Asymmetry ---")
    print(t3["asymmetry"].to_string(index=False))
    print("--- Quadratic ---")
    print(t3["quadratic"].to_string(index=False))
    print("--- Quantiles ---")
    print(t3["quantiles"].to_string(index=False))

    print("\n================ TABLE 4: CHANNELS ================")
    print("--- Moderation ---")
    print(t4["moderation"][["channel", "twfe_wpe", "twfe_inter", "twfe_inter_p", "me_at_p10", "me_at_median", "me_at_p90", "owfe_inter", "owfe_inter_p"]].to_string(index=False))
    print("--- Formal Mediation ---")
    print(t4["mediation"][["mediator", "a_path_WPE_to_M", "a_p", "b_path_M_to_VCC", "b_p", "indirect_ab", "sobel_p", "boot_ci_low", "boot_ci_high", "pct_mediated"]].to_string(index=False))

    print("\n================ TABLE 5: SUBGROUPS & TIME WINDOWS ================")
    print(t5[["category", "subgroup", "countries", "owfe_coef", "owfe_p", "twfe_coef", "twfe_se_clust", "twfe_p_clust", "twfe_p_dk"]].to_string(index=False))

    print("\n================ TABLE 6: BOUNDED, DFE/ECM & SHOCKS ================")
    print("--- Bounded Models ---")
    print(t6["bounded"].to_string(index=False))
    print("--- DFE / ECM ---")
    print(t6["dfe"].to_string(index=False))
    print("--- Shock Exclusions ---")
    print(t6["shocks"].to_string(index=False))
    jk = t6["jackknife"]
    print(f"--- Jackknife 2-Way FE Range: min={jk['twfe_coef'].min():.4f} (drop {jk.loc[jk['twfe_coef'].idxmin(), 'dropped_iso3']}), max={jk['twfe_coef'].max():.4f} (drop {jk.loc[jk['twfe_coef'].idxmax(), 'dropped_iso3']}) ---")
    print(f"--- Jackknife 1-Way FE Range: min={jk['owfe_coef'].min():.4f} (drop {jk.loc[jk['owfe_coef'].idxmin(), 'dropped_iso3']}), max={jk['owfe_coef'].max():.4f} (drop {jk.loc[jk['owfe_coef'].idxmax(), 'dropped_iso3']}) ---")

    print("\n================ TABLE 7: SYSTEM GMM ================")
    print(t7[["spec", "L_VCC_coef", "L_VCC_p", "WPE_coef", "WPE_se", "WPE_p", "lr_wpe", "countries", "instruments", "ar1_p", "ar2_p", "hansen_p"]].to_string(index=False))

    print("\nALL ASSERTIONS PASSED AND OUTPUTS SAVED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
