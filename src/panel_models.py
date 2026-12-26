"""Core panel econometrics, diagnostic battery, component models, dynamics, nonlinearity, and quantiles."""

from __future__ import annotations
import warnings
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tsa.stattools import adfuller
from linearmodels.panel import PanelOLS, RandomEffects, PooledOLS

warnings.filterwarnings("ignore")

CONTROLS = ["soc", "gov", "eco"]


def _stars(p: float) -> str:
    if p < 0.01:
        return "***"
    if p < 0.05:
        return "**"
    if p < 0.10:
        return "*"
    return ""


def _panel_index(df: pd.DataFrame) -> pd.DataFrame:
    return df.set_index(["iso3", "year"]).sort_index()


def run_diagnostics(df_43: pd.DataFrame, df_42: pd.DataFrame) -> dict:
    """Run descriptive stats, correlation matrices, VIF, Hausman, Pesaran CD, Wooldridge, Wald, and ADF."""
    vars_all = ["VCC", "WPE", "WCL", "WPCS", "WPP", "soc", "gov", "eco", "adg"]

    # 1. Descriptive stats across windows
    desc_rows = []
    for label, sub in [
        ("Full (1995-2024)", df_43),
        ("Paper Window (1995-2017)", df_43[df_43["year"] <= 2017]),
        ("Recent Era (2018-2024)", df_43[df_43["year"] >= 2018]),
    ]:
        for v in vars_all:
            s = sub[v].dropna()
            desc_rows.append({
                "window": label,
                "variable": v,
                "obs": int(len(s)),
                "mean": float(s.mean()),
                "sd": float(s.std()),
                "min": float(s.min()),
                "p25": float(s.quantile(0.25)),
                "median": float(s.median()),
                "p75": float(s.quantile(0.75)),
                "max": float(s.max()),
            })
    desc_df = pd.DataFrame(desc_rows)

    # 2. Correlation matrix (42 balanced)
    corr_df = df_42[vars_all].corr()

    # 3. VIFs (main model + horserace model)
    X_main = sm.add_constant(df_42[["WPE"] + CONTROLS])
    vif_main = pd.DataFrame({
        "model": "Main (WPE + controls)",
        "variable": ["WPE"] + CONTROLS,
        "VIF": [variance_inflation_factor(X_main.values, i + 1) for i in range(1 + len(CONTROLS))],
    })
    X_comp = sm.add_constant(df_42[["WCL", "WPCS", "WPP"] + CONTROLS])
    vif_comp = pd.DataFrame({
        "model": "Joint Components",
        "variable": ["WCL", "WPCS", "WPP"] + CONTROLS,
        "VIF": [variance_inflation_factor(X_comp.values, i + 1) for i in range(3 + len(CONTROLS))],
    })
    vif_df = pd.concat([vif_main, vif_comp], ignore_index=True)

    # 4. Hausman test (RE vs One-Way FE on df_42)
    p42 = _panel_index(df_42)
    exog = sm.add_constant(p42[["WPE"] + CONTROLS])
    fe_res = PanelOLS(p42["VCC"], exog, entity_effects=True).fit(cov_type="unadjusted")
    re_res = RandomEffects(p42["VCC"], exog).fit(cov_type="unadjusted")
    common_cols = ["WPE"] + CONTROLS
    b_diff = fe_res.params[common_cols].values - re_res.params[common_cols].values
    v_diff = fe_res.cov.loc[common_cols, common_cols].values - re_res.cov.loc[common_cols, common_cols].values
    hausman_chi2 = float(b_diff.T @ np.linalg.pinv(v_diff) @ b_diff)
    hausman_df = len(common_cols)
    hausman_p = float(1.0 - stats.chi2.cdf(abs(hausman_chi2), df=hausman_df))

    # 5. Two-Way FE residuals for Pesaran CD, Wooldridge AR(1), and Modified Wald Heteroskedasticity
    twfe_res = PanelOLS(p42["VCC"], p42[["WPE"] + CONTROLS], entity_effects=True, time_effects=True).fit(
        cov_type="clustered", cluster_entity=True
    )
    resid_df = twfe_res.resids.reset_index()
    resid_df.columns = ["iso3", "year", "resid"]
    piv = resid_df.pivot(index="year", columns="iso3", values="resid")

    # Pesaran (2004) CD test
    corr_mat = piv.corr().values
    N_cd = corr_mat.shape[0]
    T_cd = piv.shape[0]
    upper_corrs = corr_mat[np.triu_indices(N_cd, k=1)]
    pesaran_cd = float(np.sqrt(2.0 * T_cd / (N_cd * (N_cd - 1))) * np.sum(upper_corrs))
    pesaran_p = float(2.0 * (1.0 - stats.norm.cdf(abs(pesaran_cd))))

    # Wooldridge (2002) serial correlation test in FE models:
    # First-difference model: Delta y_it = Delta x_it * beta + Delta e_it, then test corr(Delta e_it, Delta e_{i,t-1}) = -0.5
    d42 = df_42.sort_values(["iso3", "year"]).copy()
    for c in ["VCC", "WPE"] + CONTROLS:
        d42[f"d_{c}"] = d42.groupby("iso3")[c].diff()
    d42 = d42.dropna(subset=["d_VCC", "d_WPE", "d_soc", "d_gov", "d_eco"]).copy()
    fd_mod = sm.OLS(d42["d_VCC"], d42[["d_WPE", "d_soc", "d_gov", "d_eco"]]).fit()
    d42["fd_resid"] = fd_mod.resid
    d42["fd_resid_l1"] = d42.groupby("iso3")["fd_resid"].shift(1)
    d42_w = d42.dropna(subset=["fd_resid_l1"])
    w_reg = sm.OLS(d42_w["fd_resid"], d42_w[["fd_resid_l1"]]).fit(
        cov_type="cluster", cov_kwds={"groups": d42_w["iso3"]}
    )
    rho_hat = float(w_reg.params["fd_resid_l1"])
    rho_se = float(w_reg.bse["fd_resid_l1"])
    wooldridge_f = float(((rho_hat + 0.5) / rho_se) ** 2)
    wooldridge_p = float(1.0 - stats.f.cdf(wooldridge_f, dfn=1, dfd=d42_w["iso3"].nunique() - 1))

    # Modified Wald test for groupwise heteroskedasticity (Greene)
    sigma2_i = resid_df.groupby("iso3")["resid"].apply(lambda s: np.mean(s**2))
    sigma2_all = float(np.mean(resid_df["resid"] ** 2))
    T_i = resid_df.groupby("iso3")["resid"].count()
    V_i = resid_df.groupby("iso3")["resid"].apply(lambda s: np.mean((s**2 - np.mean(s**2)) ** 2) / len(s))
    wald_het = float(np.sum(((sigma2_i - sigma2_all) ** 2) / np.maximum(V_i, 1e-18)))
    wald_het_p = float(1.0 - stats.chi2.cdf(wald_het, df=len(sigma2_i)))

    # 6. Country-level ADF panel unit root summary (Fisher-type Maddala-Wu chi2)
    ur_rows = []
    for v in ["VCC", "WPE", "soc", "gov", "eco"]:
        p_lev, p_diff = [], []
        for iso, grp in df_42.groupby("iso3"):
            s = grp.sort_values("year")[v].values
            try:
                p_lev.append(max(adfuller(s, maxlag=2, autolag="AIC")[1], 1e-12))
            except Exception:
                pass
            try:
                p_diff.append(max(adfuller(np.diff(s), maxlag=2, autolag="AIC")[1], 1e-12))
            except Exception:
                pass
        # Maddala-Wu Fisher test: -2 * sum(ln(p_i)) ~ chi2(2N)
        mw_lev = float(-2.0 * np.sum(np.log(p_lev)))
        mw_lev_p = float(1.0 - stats.chi2.cdf(mw_lev, df=2 * len(p_lev)))
        mw_diff = float(-2.0 * np.sum(np.log(p_diff)))
        mw_diff_p = float(1.0 - stats.chi2.cdf(mw_diff, df=2 * len(p_diff)))
        ur_rows.append({
            "variable": v,
            "n_countries": len(p_lev),
            "pct_stationary_levels_5pct": float(100.0 * np.mean([p < 0.05 for p in p_lev])),
            "fisher_mw_levels_chi2": mw_lev,
            "fisher_mw_levels_p": mw_lev_p,
            "pct_stationary_diff_5pct": float(100.0 * np.mean([p < 0.05 for p in p_diff])),
            "fisher_mw_diff_chi2": mw_diff,
            "fisher_mw_diff_p": mw_diff_p,
        })
    ur_df = pd.DataFrame(ur_rows)

    tests_df = pd.DataFrame([
        {"test": "Hausman Test (RE vs FE)", "statistic": hausman_chi2, "df": f"chi2({hausman_df})", "p_value": hausman_p, "conclusion": "Reject RE -> Use FE" if hausman_p < 0.05 else "Fail to reject RE"},
        {"test": "Pesaran CD Test (Cross-Sectional Dependence)", "statistic": pesaran_cd, "df": "N(0,1)", "p_value": pesaran_p, "conclusion": "Strong CSD -> Use Driscoll-Kraay SEs" if pesaran_p < 0.05 else "No CSD"},
        {"test": "Wooldridge Test (Panel AR(1) Serial Corr.)", "statistic": wooldridge_f, "df": f"F(1,{d42_w['iso3'].nunique()-1})", "p_value": wooldridge_p, "conclusion": "Strong AR(1) -> Cluster SEs at Country" if wooldridge_p < 0.05 else "No AR(1)"},
        {"test": "Modified Wald Test (Groupwise Heterosked.)", "statistic": wald_het, "df": f"chi2({len(sigma2_i)})", "p_value": wald_het_p, "conclusion": "Heteroskedasticity Present -> Robust/Cluster SEs" if wald_het_p < 0.05 else "Homoskedastic"},
    ])

    return {
        "desc": desc_df,
        "corr": corr_df,
        "vif": vif_df,
        "tests": tests_df,
        "unit_roots": ur_df,
        "hausman_p": hausman_p,
        "pesaran_cd": pesaran_cd,
        "pesaran_p": pesaran_p,
    }


def _extract_panel_col(res, label: str, vars_order: list[str], extra: dict) -> dict:
    row = {"spec": label}
    for v in vars_order:
        if v in res.params.index:
            row[f"{v}_coef"] = float(res.params[v])
            row[f"{v}_se"] = float(res.std_errors[v])
            row[f"{v}_p"] = float(res.pvalues[v])
            row[f"{v}_fmt"] = f"{res.params[v]:.4f}{_stars(res.pvalues[v])} ({res.std_errors[v]:.4f})"
        else:
            row[f"{v}_coef"] = np.nan
            row[f"{v}_se"] = np.nan
            row[f"{v}_p"] = np.nan
            row[f"{v}_fmt"] = ""
    row["obs"] = int(res.nobs)
    row["countries"] = int(res.entity_info.total)
    row["r2_within"] = float(getattr(res, "rsquared_within", np.nan))
    row["r2_overall"] = float(getattr(res, "rsquared_overall", np.nan))
    row["r2_inclusive"] = float(getattr(res, "rsquared_inclusive", getattr(res, "rsquared", np.nan)))
    row.update(extra)
    return row


def run_table1_baseline_and_upgraded(df_43: pd.DataFrame, df_42: pd.DataFrame) -> pd.DataFrame:
    """Table 1: Side-by-side Paper Baseline (OLS, RE, 1-Way FE) vs. Upgraded Two-Way FE specs."""
    p43 = _panel_index(df_43)
    p42 = _panel_index(df_42)
    vars_order = ["WPE", "soc", "gov", "eco", "adg"]

    # Subregion dummies for OLS (matching paper's Region FE in OLS)
    sub_dum_43 = pd.get_dummies(p43["subregion"], drop_first=True, dtype=float)
    sub_dum_42 = pd.get_dummies(p42["subregion"], drop_first=True, dtype=float)

    # Col 1: Pooled OLS (no controls, Subregion FEs, robust SEs, N=43)
    X1 = sm.add_constant(pd.concat([p43[["WPE"]], sub_dum_43], axis=1))
    m1 = PooledOLS(p43["VCC"], X1).fit(cov_type="robust")

    # Col 2: Pooled OLS (with controls, Subregion FEs, robust SEs, N=42)
    X2 = sm.add_constant(pd.concat([p42[["WPE"] + CONTROLS], sub_dum_42], axis=1))
    m2 = PooledOLS(p42["VCC"], X2).fit(cov_type="robust")

    # Col 3: Random Effects (with controls, robust SEs, N=42)
    X3 = sm.add_constant(p42[["WPE"] + CONTROLS])
    m3 = RandomEffects(p42["VCC"], X3).fit(cov_type="robust")

    # Col 4: One-Way Country FE (Paper Baseline, robust SEs, N=42)
    m4 = PanelOLS(p42["VCC"], p42[["WPE"] + CONTROLS], entity_effects=True).fit(cov_type="robust")

    # Col 5: Two-Way FE (Country + Year FEs, Country-Clustered SEs, N=42) [PRIMARY]
    m5 = PanelOLS(p42["VCC"], p42[["WPE"] + CONTROLS], entity_effects=True, time_effects=True).fit(
        cov_type="clustered", cluster_entity=True
    )

    # Col 6: Two-Way FE (Country + Year FEs, Driscoll-Kraay SEs, N=42)
    m6 = PanelOLS(p42["VCC"], p42[["WPE"] + CONTROLS], entity_effects=True, time_effects=True).fit(
        cov_type="kernel", kernel="bartlett"
    )

    # Col 7: Two-Way FE on All 43 Countries (using composite Readiness `adg` so PRK is retained)
    m7 = PanelOLS(p43["VCC"], p43[["WPE", "adg"]], entity_effects=True, time_effects=True).fit(
        cov_type="clustered", cluster_entity=True
    )

    rows = [
        _extract_panel_col(m1, "(1) OLS (Sub-reg FE, No Ctrl)", vars_order, {"country_fe": "No", "year_fe": "No", "se_type": "Robust"}),
        _extract_panel_col(m2, "(2) OLS (Sub-reg FE, Controls)", vars_order, {"country_fe": "No", "year_fe": "No", "se_type": "Robust"}),
        _extract_panel_col(m3, "(3) Random Effects", vars_order, {"country_fe": "RE", "year_fe": "No", "se_type": "Robust"}),
        _extract_panel_col(m4, "(4) 1-Way FE (Paper Spec)", vars_order, {"country_fe": "Yes", "year_fe": "No", "se_type": "Robust"}),
        _extract_panel_col(m5, "(5) 2-Way FE (Clustered SE) [Main]", vars_order, {"country_fe": "Yes", "year_fe": "Yes", "se_type": "Country-Clustered"}),
        _extract_panel_col(m6, "(6) 2-Way FE (Driscoll-Kraay SE)", vars_order, {"country_fe": "Yes", "year_fe": "Yes", "se_type": "Driscoll-Kraay"}),
        _extract_panel_col(m7, "(7) 2-Way FE (All 43, Readiness)", vars_order, {"country_fe": "Yes", "year_fe": "Yes", "se_type": "Country-Clustered"}),
    ]
    return pd.DataFrame(rows)


def run_table2_components(df_42: pd.DataFrame) -> pd.DataFrame:
    """Table 2: WPE and its three components (WCL, WPCS, WPP) under 1-Way FE, 2-Way FE, and Joint Horserace."""
    p42 = _panel_index(df_42)
    rows = []
    for comp in ["WPE", "WCL", "WPCS", "WPP"]:
        # 1-Way FE (Paper Style)
        r1 = PanelOLS(p42["VCC"], p42[[comp] + CONTROLS], entity_effects=True).fit(cov_type="robust")
        rows.append({
            "component": comp,
            "model": "1-Way FE (Paper Spec)",
            "coef": float(r1.params[comp]),
            "se": float(r1.std_errors[comp]),
            "p_value": float(r1.pvalues[comp]),
            "fmt": f"{r1.params[comp]:.4f}{_stars(r1.pvalues[comp])} ({r1.std_errors[comp]:.4f})",
            "soc_coef": float(r1.params["soc"]),
            "gov_coef": float(r1.params["gov"]),
            "eco_coef": float(r1.params["eco"]),
            "r2_within": float(r1.rsquared_within),
            "obs": int(r1.nobs),
            "countries": int(r1.entity_info.total),
        })
        # 2-Way FE (Country + Year FEs, Country-Clustered SEs)
        r2 = PanelOLS(p42["VCC"], p42[[comp] + CONTROLS], entity_effects=True, time_effects=True).fit(
            cov_type="clustered", cluster_entity=True
        )
        rows.append({
            "component": comp,
            "model": "2-Way FE (Clustered SE)",
            "coef": float(r2.params[comp]),
            "se": float(r2.std_errors[comp]),
            "p_value": float(r2.pvalues[comp]),
            "fmt": f"{r2.params[comp]:.4f}{_stars(r2.pvalues[comp])} ({r2.std_errors[comp]:.4f})",
            "soc_coef": float(r2.params["soc"]),
            "gov_coef": float(r2.params["gov"]),
            "eco_coef": float(r2.params["eco"]),
            "r2_within": float(r2.rsquared_within),
            "obs": int(r2.nobs),
            "countries": int(r2.entity_info.total),
        })
        # 2-Way FE (Driscoll-Kraay SE)
        r3 = PanelOLS(p42["VCC"], p42[[comp] + CONTROLS], entity_effects=True, time_effects=True).fit(
            cov_type="kernel", kernel="bartlett"
        )
        rows.append({
            "component": comp,
            "model": "2-Way FE (Driscoll-Kraay SE)",
            "coef": float(r3.params[comp]),
            "se": float(r3.std_errors[comp]),
            "p_value": float(r3.pvalues[comp]),
            "fmt": f"{r3.params[comp]:.4f}{_stars(r3.pvalues[comp])} ({r3.std_errors[comp]:.4f})",
            "soc_coef": float(r3.params["soc"]),
            "gov_coef": float(r3.params["gov"]),
            "eco_coef": float(r3.params["eco"]),
            "r2_within": float(r3.rsquared_within),
            "obs": int(r3.nobs),
            "countries": int(r3.entity_info.total),
        })

    # Joint Horserace (all 3 components together in 2-Way FE)
    rj = PanelOLS(p42["VCC"], p42[["WCL", "WPCS", "WPP"] + CONTROLS], entity_effects=True, time_effects=True).fit(
        cov_type="clustered", cluster_entity=True
    )
    for comp in ["WCL", "WPCS", "WPP"]:
        rows.append({
            "component": comp,
            "model": "Joint Horserace 2-Way FE (Clustered SE)",
            "coef": float(rj.params[comp]),
            "se": float(rj.std_errors[comp]),
            "p_value": float(rj.pvalues[comp]),
            "fmt": f"{rj.params[comp]:.4f}{_stars(rj.pvalues[comp])} ({rj.std_errors[comp]:.4f})",
            "soc_coef": float(rj.params["soc"]),
            "gov_coef": float(rj.params["gov"]),
            "eco_coef": float(rj.params["eco"]),
            "r2_within": float(rj.rsquared_within),
            "obs": int(rj.nobs),
            "countries": int(rj.entity_info.total),
        })

    return pd.DataFrame(rows)


def run_table3_dynamics_nonlinearity_quantiles(df_42: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Table 3: Distributed lags (t-1..t-5), Asymmetric Gains vs Drops, Quadratic Nonlinearity, and Canay FE Quantiles."""
    d = df_42.sort_values(["iso3", "year"]).copy()
    for lag in [1, 2, 3, 5]:
        d[f"WPE_L{lag}"] = d.groupby("iso3")["WPE"].shift(lag)

    # A. Distributed Lags (2-Way FE, Clustered SEs + Driscoll-Kraay SEs)
    lag_rows = []
    for label, col in [
        ("Contemporaneous (t)", "WPE"),
        ("1-Year Lag (t-1)", "WPE_L1"),
        ("2-Year Lag (t-2)", "WPE_L2"),
        ("3-Year Lag (t-3)", "WPE_L3"),
        ("5-Year Lag (t-5)", "WPE_L5"),
    ]:
        sub = d.dropna(subset=[col]).set_index(["iso3", "year"])
        rc = PanelOLS(sub["VCC"], sub[[col] + CONTROLS], entity_effects=True, time_effects=True).fit(
            cov_type="clustered", cluster_entity=True
        )
        rdk = PanelOLS(sub["VCC"], sub[[col] + CONTROLS], entity_effects=True, time_effects=True).fit(
            cov_type="kernel", kernel="bartlett"
        )
        r1w = PanelOLS(sub["VCC"], sub[[col] + CONTROLS], entity_effects=True).fit(cov_type="clustered", cluster_entity=True)
        lag_rows.append({
            "spec": label,
            "twfe_coef": float(rc.params[col]),
            "twfe_se_clust": float(rc.std_errors[col]),
            "twfe_p_clust": float(rc.pvalues[col]),
            "twfe_se_dk": float(rdk.std_errors[col]),
            "twfe_p_dk": float(rdk.pvalues[col]),
            "owfe_coef": float(r1w.params[col]),
            "owfe_se_clust": float(r1w.std_errors[col]),
            "owfe_p_clust": float(r1w.pvalues[col]),
            "obs": int(rc.nobs),
            "countries": int(rc.entity_info.total),
        })
    lags_df = pd.DataFrame(lag_rows)

    # B. Asymmetric Decomposition (Shin et al., 2014): cumulative positive vs negative WPE changes
    d["dWPE"] = d.groupby("iso3")["WPE"].diff().fillna(0.0)
    d["dWPE_pos"] = np.maximum(d["dWPE"], 0.0)
    d["dWPE_neg"] = np.minimum(d["dWPE"], 0.0)
    d["WPE_pos"] = d.groupby("iso3")["dWPE_pos"].cumsum()
    d["WPE_neg"] = d.groupby("iso3")["dWPE_neg"].cumsum()

    p_asym = d.set_index(["iso3", "year"])
    rasym_2w = PanelOLS(p_asym["VCC"], p_asym[["WPE_pos", "WPE_neg"] + CONTROLS], entity_effects=True, time_effects=True).fit(
        cov_type="clustered", cluster_entity=True
    )
    rasym_1w = PanelOLS(p_asym["VCC"], p_asym[["WPE_pos", "WPE_neg"] + CONTROLS], entity_effects=True).fit(
        cov_type="clustered", cluster_entity=True
    )
    # Symmetry Wald test: H0: beta_pos = beta_neg
    asym_rows = []
    for mod_name, res in [("2-Way FE (Clustered SE)", rasym_2w), ("1-Way FE (Clustered SE)", rasym_1w)]:
        b_pos, b_neg = float(res.params["WPE_pos"]), float(res.params["WPE_neg"])
        cov = res.cov.loc[["WPE_pos", "WPE_neg"], ["WPE_pos", "WPE_neg"]].values
        diff = b_pos - b_neg
        se_diff = float(np.sqrt(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]))
        wald_z = diff / se_diff
        wald_p = float(2.0 * (1.0 - stats.norm.cdf(abs(wald_z))))
        asym_rows.append({
            "model": mod_name,
            "beta_pos_gains": b_pos,
            "se_pos": float(res.std_errors["WPE_pos"]),
            "p_pos": float(res.pvalues["WPE_pos"]),
            "beta_neg_drops": b_neg,
            "se_neg": float(res.std_errors["WPE_neg"]),
            "p_neg": float(res.pvalues["WPE_neg"]),
            "symmetry_diff": diff,
            "symmetry_p": wald_p,
            "obs": int(res.nobs),
        })
    asym_df = pd.DataFrame(asym_rows)

    # C. Quadratic Nonlinearity: WPE + WPE^2
    d["WPE_sq"] = d["WPE"] ** 2
    p_quad = d.set_index(["iso3", "year"])
    quad_rows = []
    for mod_name, t_eff in [("2-Way FE (Clustered SE)", True), ("1-Way FE (Clustered SE)", False)]:
        rq = PanelOLS(p_quad["VCC"], p_quad[["WPE", "WPE_sq"] + CONTROLS], entity_effects=True, time_effects=t_eff).fit(
            cov_type="clustered", cluster_entity=True
        )
        b1, b2 = float(rq.params["WPE"]), float(rq.params["WPE_sq"])
        tp = -b1 / (2.0 * b2) if abs(b2) > 1e-8 else np.nan
        quad_rows.append({
            "model": mod_name,
            "WPE_coef": b1,
            "WPE_se": float(rq.std_errors["WPE"]),
            "WPE_p": float(rq.pvalues["WPE"]),
            "WPE_sq_coef": b2,
            "WPE_sq_se": float(rq.std_errors["WPE_sq"]),
            "WPE_sq_p": float(rq.pvalues["WPE_sq"]),
            "turning_point_WPE": float(tp),
            "r2_within": float(rq.rsquared_within),
            "obs": int(rq.nobs),
        })
    quad_df = pd.DataFrame(quad_rows)

    # D. Canay (2011) Two-Step Fixed-Effects Quantile Regression (q = 0.10..0.90)
    # Step 1: Estimate country fixed effects alpha_hat_i from Two-Way FE
    p42 = _panel_index(df_42)
    base_tw = PanelOLS(p42["VCC"], p42[["WPE"] + CONTROLS], entity_effects=True, time_effects=True).fit()
    # Country-level mean residual (entity fixed effect)
    d_q = df_42.copy()
    pred_xb = (
        d_q["WPE"] * base_tw.params["WPE"]
        + d_q["soc"] * base_tw.params["soc"]
        + d_q["gov"] * base_tw.params["gov"]
        + d_q["eco"] * base_tw.params["eco"]
    )
    d_q["raw_resid"] = d_q["VCC"] - pred_xb
    alpha_i = d_q.groupby("iso3")["raw_resid"].transform("mean")
    d_q["VCC_canay"] = d_q["VCC"] - alpha_i

    yr_dummies = pd.get_dummies(d_q["year"], prefix="yr", drop_first=True, dtype=float)
    X_q = sm.add_constant(pd.concat([d_q[["WPE"] + CONTROLS].reset_index(drop=True), yr_dummies.reset_index(drop=True)], axis=1))
    y_q = d_q["VCC_canay"].reset_index(drop=True)

    # Also compute Pooled Quantile Regression with Sub-region + Year FEs (shows cross-country distributional effect)
    sub_dummies = pd.get_dummies(d_q["subregion"], prefix="sub", drop_first=True, dtype=float)
    X_qp = sm.add_constant(
        pd.concat([d_q[["WPE"] + CONTROLS].reset_index(drop=True), sub_dummies.reset_index(drop=True), yr_dummies.reset_index(drop=True)], axis=1)
    )
    y_qp = d_q["VCC"].reset_index(drop=True)

    q_rows = []
    for q in [0.10, 0.25, 0.50, 0.75, 0.90]:
        rq_fe = sm.QuantReg(y_q, X_q).fit(q=q, max_iter=2000)
        rq_pool = sm.QuantReg(y_qp, X_qp).fit(q=q, max_iter=2000)
        q_rows.append({
            "quantile": q,
            "canay_fe_coef": float(rq_fe.params["WPE"]),
            "canay_fe_se": float(rq_fe.bse["WPE"]),
            "canay_fe_p": float(rq_fe.pvalues["WPE"]),
            "pooled_qreg_coef": float(rq_pool.params["WPE"]),
            "pooled_qreg_se": float(rq_pool.bse["WPE"]),
            "pooled_qreg_p": float(rq_pool.pvalues["WPE"]),
            "obs": int(len(y_q)),
        })
    quant_df = pd.DataFrame(q_rows)

    return {
        "lags": lags_df,
        "asymmetry": asym_df,
        "quadratic": quad_df,
        "quantiles": quant_df,
    }
