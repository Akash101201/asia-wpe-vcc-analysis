"""Transmission channels (moderation + formal mediation), subgroup/temporal splits,
bounded-outcome models (Fractional Logit & Tobit), DFE/ECM, Jackknife, and System GMM runner.
"""

from __future__ import annotations
import warnings
import numpy as np
import pandas as pd
from scipy import stats, optimize
import statsmodels.api as sm
from linearmodels.panel import PanelOLS

from src.system_gmm import fit_system_gmm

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


def run_table4_channels(df_42: pd.DataFrame, n_boot: int = 400, seed: int = 42) -> dict:
    """Table 4: (A) Moderation WPE x Readiness dims + Marginal Effects; (B) Formal Mediation + Cluster Bootstrap."""
    # --- Part A: Moderation (Two-Way FE, controlling for the OTHER two readiness dimensions) ---
    mod_rows = []
    marginal_curves = {}

    channel_specs = [
        ("Social Readiness (soc)", "soc", ["gov", "eco"]),
        ("Governance Readiness (gov)", "gov", ["soc", "eco"]),
        ("Economic Readiness (eco)", "eco", ["soc", "gov"]),
    ]
    for label, ch, other_ctrls in channel_specs:
        d = df_42.copy()
        inter = f"WPE_x_{ch}"
        d[inter] = d["WPE"] * d[ch]
        p = _panel_index(d)

        # Two-Way FE (Clustered SEs)
        r2 = PanelOLS(p["VCC"], p[["WPE", ch, inter] + other_ctrls], entity_effects=True, time_effects=True).fit(
            cov_type="clustered", cluster_entity=True
        )
        # One-Way FE (Paper comparison)
        r1 = PanelOLS(p["VCC"], p[["WPE", ch, inter] + other_ctrls], entity_effects=True).fit(
            cov_type="clustered", cluster_entity=True
        )

        # Marginal effects grid across 5th..95th percentile of channel
        z_grid = np.linspace(d[ch].quantile(0.05), d[ch].quantile(0.95), 40)
        b1, b3 = float(r2.params["WPE"]), float(r2.params[inter])
        cov_sub = r2.cov.loc[["WPE", inter], ["WPE", inter]].values
        me = b1 + b3 * z_grid
        me_se = np.sqrt(np.maximum(cov_sub[0, 0] + (z_grid**2) * cov_sub[1, 1] + 2.0 * z_grid * cov_sub[0, 1], 1e-18))
        me_df = pd.DataFrame({
            "z": z_grid,
            "me_twfe": me,
            "se_twfe": me_se,
            "ci_low": me - 1.96 * me_se,
            "ci_high": me + 1.96 * me_se,
        })
        # Also compute 1-Way FE marginal effect for reference
        b1_1, b3_1 = float(r1.params["WPE"]), float(r1.params[inter])
        cov_1 = r1.cov.loc[["WPE", inter], ["WPE", inter]].values
        me_1 = b1_1 + b3_1 * z_grid
        me_se_1 = np.sqrt(np.maximum(cov_1[0, 0] + (z_grid**2) * cov_1[1, 1] + 2.0 * z_grid * cov_1[0, 1], 1e-18))
        me_df["me_owfe"] = me_1
        me_df["ci_low_owfe"] = me_1 - 1.96 * me_se_1
        me_df["ci_high_owfe"] = me_1 + 1.96 * me_se_1
        marginal_curves[ch] = me_df

        mod_rows.append({
            "channel": label,
            "channel_code": ch,
            "twfe_wpe": b1,
            "twfe_wpe_se": float(r2.std_errors["WPE"]),
            "twfe_wpe_p": float(r2.pvalues["WPE"]),
            "twfe_ch": float(r2.params[ch]),
            "twfe_ch_p": float(r2.pvalues[ch]),
            "twfe_inter": b3,
            "twfe_inter_se": float(r2.std_errors[inter]),
            "twfe_inter_p": float(r2.pvalues[inter]),
            "me_at_p10": float(b1 + b3 * d[ch].quantile(0.10)),
            "me_at_median": float(b1 + b3 * d[ch].median()),
            "me_at_p90": float(b1 + b3 * d[ch].quantile(0.90)),
            "owfe_wpe": b1_1,
            "owfe_inter": b3_1,
            "owfe_inter_p": float(r1.pvalues[inter]),
            "r2_within": float(r2.rsquared_within),
            "obs": int(r2.nobs),
        })

    # --- Part B: Formal Mediation Analysis (Two-Way FE + Sobel + Country-Cluster Bootstrap) ---
    p42 = _panel_index(df_42)
    # Total effect c (WPE -> VCC without readiness controls)
    tot_2w = PanelOLS(p42["VCC"], p42[["WPE"]], entity_effects=True, time_effects=True).fit(
        cov_type="clustered", cluster_entity=True
    )
    c_total = float(tot_2w.params["WPE"])
    c_total_se = float(tot_2w.std_errors["WPE"])
    c_total_p = float(tot_2w.pvalues["WPE"])

    # Direct + b paths (WPE + soc + gov + eco -> VCC)
    full_2w = PanelOLS(p42["VCC"], p42[["WPE"] + CONTROLS], entity_effects=True, time_effects=True).fit(
        cov_type="clustered", cluster_entity=True
    )
    c_direct = float(full_2w.params["WPE"])
    c_direct_se = float(full_2w.std_errors["WPE"])
    c_direct_p = float(full_2w.pvalues["WPE"])

    # Also composite Readiness (adg) mediation
    adg_2w = PanelOLS(p42["VCC"], p42[["WPE", "adg"]], entity_effects=True, time_effects=True).fit(
        cov_type="clustered", cluster_entity=True
    )

    # First-stage paths a_M: WPE -> M
    a_res = {}
    for m in ["soc", "gov", "eco", "adg"]:
        a_res[m] = PanelOLS(p42[m], p42[["WPE"]], entity_effects=True, time_effects=True).fit(
            cov_type="clustered", cluster_entity=True
        )

    # Country-cluster bootstrap for indirect effects a_M * b_M (fast numpy two-way demeaning)
    rng = np.random.default_rng(seed)
    countries = sorted(df_42["iso3"].unique())
    by_country = {c: df_42[df_42["iso3"] == c].sort_values("year") for c in countries}
    n_c = len(countries)
    boot_ind = {m: np.zeros(n_boot) for m in ["soc", "gov", "eco", "adg"]}

    def _twoway_demean_ols(Y: np.ndarray, X: np.ndarray, g_ids: np.ndarray, t_ids: np.ndarray) -> np.ndarray:
        """Exact two-way within transformation for a balanced panel."""
        # Panel is balanced: N_g x T_y
        n_g = int(g_ids.max()) + 1
        n_t = int(t_ids.max()) + 1

        def dm(arr):
            if arr.ndim == 1:
                M = arr.reshape(n_g, n_t)
                M = M - M.mean(axis=1, keepdims=True) - M.mean(axis=0, keepdims=True) + M.mean()
                return M.ravel()
            out = np.empty_like(arr)
            for j in range(arr.shape[1]):
                M = arr[:, j].reshape(n_g, n_t)
                M = M - M.mean(axis=1, keepdims=True) - M.mean(axis=0, keepdims=True) + M.mean()
                out[:, j] = M.ravel()
            return out

        yd = dm(Y)
        Xd = dm(X)
        return np.linalg.lstsq(Xd, yd, rcond=None)[0]

    T_len = len(by_country[countries[0]])
    g_ids = np.repeat(np.arange(n_c), T_len)
    t_ids = np.tile(np.arange(T_len), n_c)

    # Pre-extract country numpy arrays for blazing-fast bootstrap
    c_arrays = {
        c: by_country[c][["VCC", "WPE", "soc", "gov", "eco", "adg"]].values
        for c in countries
    }
    for b_idx in range(n_boot):
        sampled = rng.choice(countries, size=n_c, replace=True)
        mat = np.vstack([c_arrays[c] for c in sampled])
        vcc_b, wpe_b, soc_b, gov_b, eco_b, adg_b = mat[:, 0], mat[:, 1], mat[:, 2], mat[:, 3], mat[:, 4], mat[:, 5]

        # Stage 1 slopes
        a_soc = _twoway_demean_ols(soc_b, wpe_b[:, None], g_ids, t_ids)[0]
        a_gov = _twoway_demean_ols(gov_b, wpe_b[:, None], g_ids, t_ids)[0]
        a_eco = _twoway_demean_ols(eco_b, wpe_b[:, None], g_ids, t_ids)[0]
        a_adg = _twoway_demean_ols(adg_b, wpe_b[:, None], g_ids, t_ids)[0]

        # Stage 2 slopes (joint readiness + composite)
        b_full = _twoway_demean_ols(vcc_b, np.column_stack([wpe_b, soc_b, gov_b, eco_b]), g_ids, t_ids)
        b_adg = _twoway_demean_ols(vcc_b, np.column_stack([wpe_b, adg_b]), g_ids, t_ids)

        boot_ind["soc"][b_idx] = a_soc * b_full[1]
        boot_ind["gov"][b_idx] = a_gov * b_full[2]
        boot_ind["eco"][b_idx] = a_eco * b_full[3]
        boot_ind["adg"][b_idx] = a_adg * b_adg[1]

    med_rows = []
    for m, label in [
        ("soc", "Social Readiness (soc)"),
        ("gov", "Governance Readiness (gov)"),
        ("eco", "Economic Readiness (eco)"),
        ("adg", "Composite Readiness (adg)"),
    ]:
        a_hat = float(a_res[m].params["WPE"])
        a_se = float(a_res[m].std_errors["WPE"])
        a_p = float(a_res[m].pvalues["WPE"])
        src = adg_2w if m == "adg" else full_2w
        b_hat = float(src.params[m])
        b_se = float(src.std_errors[m])
        b_p = float(src.pvalues[m])
        ind = a_hat * b_hat
        sobel_se = float(np.sqrt((b_hat**2) * (a_se**2) + (a_hat**2) * (b_se**2)))
        sobel_z = ind / sobel_se if sobel_se > 0 else 0.0
        sobel_p = float(2.0 * (1.0 - stats.norm.cdf(abs(sobel_z))))
        ci_lo, ci_hi = np.percentile(boot_ind[m], [2.5, 97.5])
        pct_med = float(100.0 * ind / c_total) if abs(c_total) > 1e-8 else np.nan
        med_rows.append({
            "mediator": label,
            "a_path_WPE_to_M": a_hat,
            "a_se": a_se,
            "a_p": a_p,
            "b_path_M_to_VCC": b_hat,
            "b_se": b_se,
            "b_p": b_p,
            "indirect_ab": ind,
            "sobel_z": sobel_z,
            "sobel_p": sobel_p,
            "boot_ci_low": float(ci_lo),
            "boot_ci_high": float(ci_hi),
            "total_effect_c": c_total,
            "direct_effect_c_prime": float(src.params["WPE"]),
            "pct_mediated": pct_med,
        })

    return {
        "moderation": pd.DataFrame(mod_rows),
        "mediation": pd.DataFrame(med_rows),
        "marginal_curves": marginal_curves,
        "total_effect": {"coef": c_total, "se": c_total_se, "p": c_total_p},
        "direct_effect": {"coef": c_direct, "se": c_direct_se, "p": c_direct_p},
    }


def run_table5_subgroups_and_time(df_43: pd.DataFrame, df_42: pd.DataFrame) -> pd.DataFrame:
    """Table 5: Subgroup heterogeneity (Sub-regions, Core Asia, Income, Fragility, LDC, Size) & Temporal splits."""
    splits = [
        # Sub-regions
        ("Sub-region", "South Asia", df_42[df_42["subregion"] == "South Asia"], CONTROLS),
        ("Sub-region", "East Asia (excl. PRK)", df_42[df_42["subregion"] == "East Asia"], CONTROLS),
        ("Sub-region", "East Asia (incl. PRK, Readiness)", df_43[df_43["subregion"] == "East Asia"], ["adg"]),
        ("Sub-region", "Southeast Asia", df_42[df_42["subregion"] == "Southeast Asia"], CONTROLS),
        ("Sub-region", "Central Asia", df_42[df_42["subregion"] == "Central Asia"], CONTROLS),
        ("Sub-region", "West Asia & Caucasus", df_42[df_42["subregion"] == "West Asia & Caucasus"], CONTROLS),
        ("Sub-region", "Core Asia (S+E+SE+Central)", df_42[df_42["core_asia"] == 1], CONTROLS),
        # Income Groups (WB FY2024)
        ("Income (FY24)", "High Income", df_42[df_42["income_group"] == "High"], CONTROLS),
        ("Income (FY24)", "Upper-Middle Income", df_42[df_42["income_group"] == "Upper-Middle"], CONTROLS),
        ("Income (FY24)", "Lower-Middle Income", df_42[df_42["income_group"] == "Lower-Middle"], CONTROLS),
        ("Income (FY24)", "Low Income (Small N=3)", df_42[df_42["income_group"] == "Low"], CONTROLS),
        ("Income (FY24)", "Low & Lower-Middle Combined", df_42[df_42["income_3grp"] == "Low & Lower-Middle"], CONTROLS),
        # Structural Traits
        ("Fragility", "Fragile States (FCS)", df_42[df_42["fragile_fcs"] == 1], CONTROLS),
        ("Fragility", "Non-Fragile States", df_42[df_42["fragile_fcs"] == 0], CONTROLS),
        ("Development", "UN LDCs", df_42[df_42["ldc"] == 1], CONTROLS),
        ("Development", "Non-LDCs", df_42[df_42["ldc"] == 0], CONTROLS),
        ("Size/Geo", "Small or Island States", df_42[df_42["small_or_island"] == 1], CONTROLS),
        ("Size/Geo", "Large Continental States", df_42[df_42["small_or_island"] == 0], CONTROLS),
        # Temporal Windows
        ("Time Window", "Paper Window (1995-2017)", df_42[df_42["year"] <= 2017], CONTROLS),
        ("Time Window", "Full Window (1995-2024)", df_42, CONTROLS),
        ("Time Window", "Recent Era (2018-2024)", df_42[df_42["year"] >= 2018], CONTROLS),
    ]

    rows = []
    for group_cat, name, sub, ctrls in splits:
        p = _panel_index(sub)
        n_c = int(sub["iso3"].nunique())
        # 1-Way FE (Paper spec, robust SEs)
        r1 = PanelOLS(p["VCC"], p[["WPE"] + ctrls], entity_effects=True).fit(cov_type="robust")
        # 2-Way FE (Clustered SEs; note if n_c <= 4 cluster SEs can be noisy, also report Driscoll-Kraay)
        r2 = PanelOLS(p["VCC"], p[["WPE"] + ctrls], entity_effects=True, time_effects=True).fit(
            cov_type="clustered", cluster_entity=True
        )
        r2_dk = PanelOLS(p["VCC"], p[["WPE"] + ctrls], entity_effects=True, time_effects=True).fit(
            cov_type="kernel", kernel="bartlett"
        )
        rows.append({
            "category": group_cat,
            "subgroup": name,
            "countries": n_c,
            "obs": int(r2.nobs),
            "owfe_coef": float(r1.params["WPE"]),
            "owfe_se": float(r1.std_errors["WPE"]),
            "owfe_p": float(r1.pvalues["WPE"]),
            "twfe_coef": float(r2.params["WPE"]),
            "twfe_se_clust": float(r2.std_errors["WPE"]),
            "twfe_p_clust": float(r2.pvalues["WPE"]),
            "twfe_se_dk": float(r2_dk.std_errors["WPE"]),
            "twfe_p_dk": float(r2_dk.pvalues["WPE"]),
            "r2_within_twfe": float(r2.rsquared_within),
        })

    return pd.DataFrame(rows)


def fit_fractional_logit(df: pd.DataFrame, include_year_fe: bool = True) -> dict:
    """Papke & Wooldridge (1996) Fractional Logit QMLE with Country (+ Year) dummies and Clustered SEs."""
    d = df.reset_index(drop=True).copy()
    c_dum = pd.get_dummies(d["iso3"], prefix="c", drop_first=True, dtype=float)
    parts = [d[["WPE"] + CONTROLS], c_dum]
    if include_year_fe:
        y_dum = pd.get_dummies(d["year"], prefix="y", drop_first=True, dtype=float)
        parts.append(y_dum)
    X = sm.add_constant(pd.concat(parts, axis=1))
    y = d["VCC"].values

    glm = sm.GLM(y, X, family=sm.families.Binomial(link=sm.families.links.Logit())).fit(
        cov_type="cluster", cov_kwds={"groups": d["iso3"]}
    )
    # Average Partial Effect (APE) of WPE and Delta-method SE
    eta = glm.fittedvalues  # mu = E[y|x] in (0,1)
    g_prime = eta * (1.0 - eta)  # d mu / d linear_pred
    beta_wpe = float(glm.params["WPE"])
    ape_wpe = float(np.mean(g_prime * beta_wpe))

    # Exact Delta-method gradient of APE_WPE w.r.t. full parameter vector theta
    # APE(theta) = (1/n) sum_i beta_wpe * mu_i(1-mu_i)
    # d/d theta_j = (1/n) sum_i [ 1(j==wpe)*mu_i(1-mu_i) + beta_wpe * mu_i(1-mu_i)(1-2*mu_i) * X_{ij} ]
    X_mat = X.values
    wpe_idx = list(X.columns).index("WPE")
    factor = beta_wpe * g_prime * (1.0 - 2.0 * eta)
    grad = (factor @ X_mat) / len(y)
    grad[wpe_idx] += np.mean(g_prime)
    V = glm.cov_params().values
    ape_se = float(np.sqrt(max(float(grad @ V @ grad), 1e-18)))
    ape_z = ape_wpe / ape_se
    ape_p = float(2.0 * (1.0 - stats.norm.cdf(abs(ape_z))))

    return {
        "model": "Fractional Logit QMLE (2-Way FE)" if include_year_fe else "Fractional Logit QMLE (1-Way FE)",
        "logit_coef": beta_wpe,
        "logit_se": float(glm.bse["WPE"]),
        "ape_coef": ape_wpe,
        "ape_se": ape_se,
        "ape_p": ape_p,
        "obs": int(len(y)),
        "countries": int(d["iso3"].nunique()),
    }


def fit_tobit_bounded(df: pd.DataFrame, include_year_fe: bool = False) -> dict:
    """Double-censored Tobit MLE on [0, 1] with Country (+ optional Year) dummies and Clustered SEs."""
    d = df.reset_index(drop=True).copy()
    c_dum = pd.get_dummies(d["iso3"], prefix="c", drop_first=True, dtype=float)
    parts = [d[["WPE"] + CONTROLS], c_dum]
    if include_year_fe:
        y_dum = pd.get_dummies(d["year"], prefix="y", drop_first=True, dtype=float)
        parts.append(y_dum)
    X = sm.add_constant(pd.concat(parts, axis=1))
    X_mat = X.values
    y = d["VCC"].values
    n, k = X_mat.shape

    # Initialize from OLS
    ols = sm.OLS(y, X_mat).fit()
    init = np.concatenate([ols.params, [np.log(np.std(ols.resid))]])

    left = y <= 0.0
    right = y >= 1.0
    uncens = ~(left | right)

    def neg_ll(params):
        beta = params[:-1]
        sigma = np.exp(params[-1])
        xb = X_mat @ beta
        ll = 0.0
        if np.any(uncens):
            z = (y[uncens] - xb[uncens]) / sigma
            ll += np.sum(-0.5 * np.log(2.0 * np.pi) - np.log(sigma) - 0.5 * z**2)
        if np.any(left):
            ll += np.sum(stats.norm.logcdf((0.0 - xb[left]) / sigma))
        if np.any(right):
            ll += np.sum(stats.norm.logsf((1.0 - xb[right]) / sigma))
        return -ll

    opt = optimize.minimize(neg_ll, init, method="BFGS")
    beta_hat = opt.x[:-1]
    sigma_hat = float(np.exp(opt.x[-1]))
    xb_hat = X_mat @ beta_hat

    # Cluster-robust sandwich SE via score vector at MLE
    # Since no observations are at 0 or 1 in our dataset (0.308..0.648), uncensored score = (y - xb)/sigma^2 * X
    # Compute numerical gradient per observation for generality
    eps = 1e-6
    scores = np.zeros((n, k + 1))
    # Analytical scores for uncensored + censored
    z_all = (y - xb_hat) / sigma_hat
    for i in range(n):
        if uncens[i]:
            scores[i, :-1] = (z_all[i] / sigma_hat) * X_mat[i]
            scores[i, -1] = z_all[i] ** 2 - 1.0
        elif left[i]:
            z0 = (0.0 - xb_hat[i]) / sigma_hat
            lam = stats.norm.pdf(z0) / max(stats.norm.cdf(z0), 1e-15)
            scores[i, :-1] = -(lam / sigma_hat) * X_mat[i]
            scores[i, -1] = -lam * z0
        else:
            z1 = (1.0 - xb_hat[i]) / sigma_hat
            lam = stats.norm.pdf(z1) / max(stats.norm.sf(z1), 1e-15)
            scores[i, :-1] = (lam / sigma_hat) * X_mat[i]
            scores[i, -1] = lam * z1

    # Cluster meat
    clusters = d["iso3"].values
    unique_c = np.unique(clusters)
    G = len(unique_c)
    meat = np.zeros((k + 1, k + 1))
    for g in unique_c:
        sg = scores[clusters == g].sum(axis=0)
        meat += np.outer(sg, sg)
    # Bread = inverse Hessian (BFGS hess_inv or exact Fisher info for uncensored)
    if np.all(uncens):
        H_beta = (X_mat.T @ X_mat) / (sigma_hat**2)
        bread_beta = np.linalg.pinv(H_beta)
        meat_beta = meat[:-1, :-1]
        cov_beta = (G / (G - 1)) * (bread_beta @ meat_beta @ bread_beta)
    else:
        bread = opt.hess_inv
        cov_full = (G / (G - 1)) * (bread @ meat @ bread)
        cov_beta = cov_full[:-1, :-1]

    wpe_idx = list(X.columns).index("WPE")
    b_wpe = float(beta_hat[wpe_idx])
    se_wpe = float(np.sqrt(max(cov_beta[wpe_idx, wpe_idx], 1e-18)))

    # Average Partial Effect on E[y* | 0 < y* < 1] = beta * mean(Phi((1-xb)/s) - Phi((0-xb)/s))
    prob_in = stats.norm.cdf((1.0 - xb_hat) / sigma_hat) - stats.norm.cdf((0.0 - xb_hat) / sigma_hat)
    scale_factor = float(np.mean(prob_in))
    ape = b_wpe * scale_factor
    ape_se = se_wpe * scale_factor
    ape_p = float(2.0 * (1.0 - stats.t.cdf(abs(ape / ape_se), df=G - 1)))

    return {
        "model": "Tobit [0,1] (2-Way FE)" if include_year_fe else "Tobit [0,1] (1-Way FE, Paper Spec)",
        "latent_coef": b_wpe,
        "ape_coef": ape,
        "ape_se": ape_se,
        "ape_p": ape_p,
        "n_censored": int(np.sum(left) + np.sum(right)),
        "obs": int(n),
        "countries": int(G),
    }


def fit_dfe_ecm(df: pd.DataFrame, include_year_fe: bool = True) -> dict:
    """Dynamic Fixed Effects / Error Correction Model (ECM) separating short-run & long-run effects."""
    d = df.sort_values(["iso3", "year"]).copy()
    for c in ["VCC", "WPE"] + CONTROLS:
        d[f"L_{c}"] = d.groupby("iso3")[c].shift(1)
        d[f"D_{c}"] = d.groupby("iso3")[c].diff()
    d = d.dropna(subset=["D_VCC", "L_VCC", "D_WPE", "L_WPE", "D_soc", "D_gov", "D_eco"]).copy()
    p = _panel_index(d)

    exog_cols = ["L_VCC", "L_WPE", "L_soc", "L_gov", "L_eco", "D_WPE", "D_soc", "D_gov", "D_eco"]
    res = PanelOLS(p["D_VCC"], p[exog_cols], entity_effects=True, time_effects=include_year_fe).fit(
        cov_type="clustered", cluster_entity=True
    )

    phi = float(res.params["L_VCC"])
    phi_se = float(res.std_errors["L_VCC"])
    phi_p = float(res.pvalues["L_VCC"])

    pi_wpe = float(res.params["L_WPE"])
    sr_wpe = float(res.params["D_WPE"])
    sr_se = float(res.std_errors["D_WPE"])
    sr_p = float(res.pvalues["D_WPE"])

    # Long-run WPE multiplier: theta = -pi_wpe / phi, Delta-method SE
    lr_wpe = -pi_wpe / phi
    cov2 = res.cov.loc[["L_VCC", "L_WPE"], ["L_VCC", "L_WPE"]].values
    grad = np.array([pi_wpe / (phi**2), -1.0 / phi])
    lr_se = float(np.sqrt(max(float(grad @ cov2 @ grad), 1e-18)))
    lr_p = float(2.0 * (1.0 - stats.t.cdf(abs(lr_wpe / lr_se), df=int(res.entity_info.total) - 1)))

    return {
        "model": "DFE / ECM (2-Way FE)" if include_year_fe else "DFE / ECM (1-Way FE, Paper Spec)",
        "lr_wpe": float(lr_wpe),
        "lr_wpe_se": lr_se,
        "lr_wpe_p": lr_p,
        "sr_dwpe": sr_wpe,
        "sr_dwpe_se": sr_se,
        "sr_dwpe_p": sr_p,
        "ec_phi": phi,
        "ec_phi_se": phi_se,
        "ec_phi_p": phi_p,
        "r2_within": float(res.rsquared_within),
        "obs": int(res.nobs),
        "countries": int(res.entity_info.total),
    }


def run_table6_robustness_and_jackknife(df_42: pd.DataFrame) -> dict:
    """Table 6: Fractional Logit, Tobit, DFE/ECM, Shock Exclusions, and 42-Country LOCO Jackknife."""
    fl_1w = fit_fractional_logit(df_42, include_year_fe=False)
    fl_2w = fit_fractional_logit(df_42, include_year_fe=True)
    tob_1w = fit_tobit_bounded(df_42, include_year_fe=False)
    tob_2w = fit_tobit_bounded(df_42, include_year_fe=True)
    dfe_1w = fit_dfe_ecm(df_42, include_year_fe=False)
    dfe_2w = fit_dfe_ecm(df_42, include_year_fe=True)

    # Shock exclusions (Two-Way FE, Country-Clustered SEs + Driscoll-Kraay SEs)
    shock_rows = []
    for label, drop_isos in [
        ("Full Balanced Asian Sample (42)", []),
        ("Excl. Afghanistan (AFG)", ["AFG"]),
        ("Excl. Myanmar (MMR)", ["MMR"]),
        ("Excl. Russia (RUS)", ["RUS"]),
        ("Excl. AFG, MMR, RUS (Top-3 Backsliders)", ["AFG", "MMR", "RUS"]),
        ("Excl. Top-5 Backsliders (AFG,MMR,RUS,SYR,PAK)", ["AFG", "MMR", "RUS", "SYR", "PAK"]),
    ]:
        sub = df_42[~df_42["iso3"].isin(drop_isos)]
        p = _panel_index(sub)
        rc = PanelOLS(p["VCC"], p[["WPE"] + CONTROLS], entity_effects=True, time_effects=True).fit(
            cov_type="clustered", cluster_entity=True
        )
        rdk = PanelOLS(p["VCC"], p[["WPE"] + CONTROLS], entity_effects=True, time_effects=True).fit(
            cov_type="kernel", kernel="bartlett"
        )
        r1 = PanelOLS(p["VCC"], p[["WPE"] + CONTROLS], entity_effects=True).fit(cov_type="clustered", cluster_entity=True)
        shock_rows.append({
            "sample": label,
            "countries": int(sub["iso3"].nunique()),
            "obs": int(rc.nobs),
            "twfe_coef": float(rc.params["WPE"]),
            "twfe_se_clust": float(rc.std_errors["WPE"]),
            "twfe_p_clust": float(rc.pvalues["WPE"]),
            "twfe_se_dk": float(rdk.std_errors["WPE"]),
            "twfe_p_dk": float(rdk.pvalues["WPE"]),
            "owfe_coef": float(r1.params["WPE"]),
            "owfe_se_clust": float(r1.std_errors["WPE"]),
            "owfe_p_clust": float(r1.pvalues["WPE"]),
        })

    # Full 42-country Leave-One-Country-Out Jackknife (both 2-Way FE and 1-Way FE)
    jk_rows = []
    for iso in sorted(df_42["iso3"].unique()):
        cname = df_42.loc[df_42["iso3"] == iso, "country"].iloc[0]
        sub = df_42[df_42["iso3"] != iso]
        p = _panel_index(sub)
        r2 = PanelOLS(p["VCC"], p[["WPE"] + CONTROLS], entity_effects=True, time_effects=True).fit(
            cov_type="clustered", cluster_entity=True
        )
        r1 = PanelOLS(p["VCC"], p[["WPE"] + CONTROLS], entity_effects=True).fit(
            cov_type="clustered", cluster_entity=True
        )
        jk_rows.append({
            "dropped_iso3": iso,
            "dropped_country": cname,
            "twfe_coef": float(r2.params["WPE"]),
            "twfe_se": float(r2.std_errors["WPE"]),
            "twfe_p": float(r2.pvalues["WPE"]),
            "owfe_coef": float(r1.params["WPE"]),
            "owfe_se": float(r1.std_errors["WPE"]),
            "owfe_p": float(r1.pvalues["WPE"]),
        })

    bounded_df = pd.DataFrame([
        {"model": fl_1w["model"], "wpe_ape": fl_1w["ape_coef"], "se": fl_1w["ape_se"], "p_value": fl_1w["ape_p"], "notes": "QMLE logit APE (1-Way FE)", "obs": fl_1w["obs"], "countries": fl_1w["countries"]},
        {"model": fl_2w["model"], "wpe_ape": fl_2w["ape_coef"], "se": fl_2w["ape_se"], "p_value": fl_2w["ape_p"], "notes": "QMLE logit APE (2-Way FE)", "obs": fl_2w["obs"], "countries": fl_2w["countries"]},
        {"model": tob_1w["model"], "wpe_ape": tob_1w["ape_coef"], "se": tob_1w["ape_se"], "p_value": tob_1w["ape_p"], "notes": f"Censored obs={tob_1w['n_censored']}", "obs": tob_1w["obs"], "countries": tob_1w["countries"]},
        {"model": tob_2w["model"], "wpe_ape": tob_2w["ape_coef"], "se": tob_2w["ape_se"], "p_value": tob_2w["ape_p"], "notes": f"Censored obs={tob_2w['n_censored']}", "obs": tob_2w["obs"], "countries": tob_2w["countries"]},
    ])

    dfe_df = pd.DataFrame([dfe_1w, dfe_2w])

    return {
        "bounded": bounded_df,
        "dfe": dfe_df,
        "shocks": pd.DataFrame(shock_rows),
        "jackknife": pd.DataFrame(jk_rows),
    }


def run_table7_system_gmm(df_42: pd.DataFrame, df_5yr: pd.DataFrame) -> pd.DataFrame:
    """Table 7: Two-Step Blundell-Bond System GMM with Windmeijer SEs & Collapsed Instruments (< 42)."""
    # Spec 1: 5-year non-overlapping averages (N=42, T=6), period dummies, WPE endogenous (lags 2-3)
    g1 = fit_system_gmm(
        df=df_5yr,
        id_col="iso3",
        time_col="period_5yr",
        y_col="VCC",
        endog_cols=["WPE"],
        exog_cols=CONTROLS,
        min_lag_y=2,
        max_lag_y=3,
        min_lag_endog=2,
        max_lag_endog=3,
        include_time_dummies=True,
    )

    # Spec 2: 5-year averages treating WPE + all readiness controls as endogenous (lags 2-2 collapsed -> instruments < 42)
    g2 = fit_system_gmm(
        df=df_5yr,
        id_col="iso3",
        time_col="period_5yr",
        y_col="VCC",
        endog_cols=["WPE"] + CONTROLS,
        exog_cols=[],
        min_lag_y=2,
        max_lag_y=3,
        min_lag_endog=2,
        max_lag_endog=2,
        include_time_dummies=True,
    )

    # Spec 3: Annual panel (N=42, T=30), collapsed lags 2-4, with 5-year era dummies (keeps instruments << 42)
    d_ann = df_42.copy()
    era_dums = pd.get_dummies(d_ann["period_5yr"], prefix="era", drop_first=True, dtype=float)
    era_cols = list(era_dums.columns)
    d_ann = pd.concat([d_ann.reset_index(drop=True), era_dums.reset_index(drop=True)], axis=1)

    g3 = fit_system_gmm(
        df=d_ann,
        id_col="iso3",
        time_col="year",
        y_col="VCC",
        endog_cols=["WPE"],
        exog_cols=CONTROLS + era_cols,
        min_lag_y=2,
        max_lag_y=4,
        min_lag_endog=2,
        max_lag_endog=4,
        include_time_dummies=False,
    )

    # Spec 4: Annual panel (N=42, T=30), collapsed lags 2-3, no era dummies (closest to paper's Table 7)
    g4 = fit_system_gmm(
        df=df_42,
        id_col="iso3",
        time_col="year",
        y_col="VCC",
        endog_cols=["WPE"],
        exog_cols=CONTROLS,
        min_lag_y=2,
        max_lag_y=3,
        min_lag_endog=2,
        max_lag_endog=3,
        include_time_dummies=False,
    )

    specs = [
        ("(1) 5-Yr Avg Sys-GMM (Period FE, WPE Endog)", g1),
        ("(2) 5-Yr Avg Sys-GMM (Period FE, All Endog)", g2),
        ("(3) Annual Collapsed Sys-GMM (Era FE, Lags 2-4)", g3),
        ("(4) Annual Collapsed Sys-GMM (No Time FE, Paper-Style)", g4),
    ]

    rows = []
    for name, g in specs:
        rows.append({
            "spec": name,
            "L_VCC_coef": float(g.params["L.VCC"]),
            "L_VCC_se": float(g.se_windmeijer["L.VCC"]),
            "L_VCC_p": float(g.pvalues["L.VCC"]),
            "WPE_coef": float(g.params["WPE"]),
            "WPE_se": float(g.se_windmeijer["WPE"]),
            "WPE_p": float(g.pvalues["WPE"]),
            "soc_coef": float(g.params["soc"]),
            "soc_p": float(g.pvalues["soc"]),
            "gov_coef": float(g.params["gov"]),
            "gov_p": float(g.pvalues["gov"]),
            "eco_coef": float(g.params["eco"]),
            "eco_p": float(g.pvalues["eco"]),
            "lr_wpe": g.long_run_wpe,
            "lr_wpe_se": g.long_run_wpe_se,
            "obs_level": g.n_obs_level,
            "countries": g.n_groups,
            "instruments": g.n_instruments,
            "inst_lt_countries": bool(g.n_instruments < g.n_groups),
            "ar1_z": g.ar1_z,
            "ar1_p": g.ar1_p,
            "ar2_z": g.ar2_z,
            "ar2_p": g.ar2_p,
            "hansen_j": g.hansen_j,
            "hansen_df": g.hansen_df,
            "hansen_p": g.hansen_p,
            "wald_chi2": g.wald_chi2,
            "wald_p": g.wald_p,
        })
    return pd.DataFrame(rows)
