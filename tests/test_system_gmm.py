"""Synthetic Monte Carlo validation for Two-Step System GMM (Windmeijer SEs),
Fractional Logit APEs, and Double-Censored Tobit APEs.
"""

from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.system_gmm import fit_system_gmm
from src.channels_and_robustness import fit_fractional_logit, fit_tobit_bounded


def test_system_gmm_synthetic():
    """Verify Two-Step System GMM recovers true (rho=0.70, beta=-0.10) on a mean-stationary dynamic panel."""
    rng = np.random.default_rng(2025)
    N, T, burn = 250, 8, 60
    rho_true = 0.70
    beta_true = -0.10
    gamma_true = -0.05

    rows = []
    for i in range(N):
        mu_i = rng.normal(0.0, 0.2)
        # Endogenous x correlated with mu_i; long burn-in satisfies Blundell-Bond mean stationarity
        x = np.zeros(T + burn)
        z = np.zeros(T + burn)
        y = np.zeros(T + burn)
        for t in range(1, T + burn):
            x[t] = 0.6 * x[t - 1] + 0.3 * mu_i + rng.normal(0.0, 0.3)
            z[t] = 0.5 * z[t - 1] + rng.normal(0.0, 0.3)
            eps = rng.normal(0.0, 0.08)
            y[t] = rho_true * y[t - 1] + beta_true * x[t] + gamma_true * z[t] + mu_i + eps
        for t in range(burn, T + burn):
            rows.append({"id": f"C{i:03d}", "t": t - burn + 1, "y": y[t], "WPE": x[t], "z": z[t]})

    df = pd.DataFrame(rows)
    res = fit_system_gmm(
        df=df,
        id_col="id",
        time_col="t",
        y_col="y",
        endog_cols=["WPE"],
        exog_cols=["z"],
        min_lag_y=2,
        max_lag_y=3,
        min_lag_endog=2,
        max_lag_endog=3,
        include_time_dummies=True,
    )
    print(f"[GMM Synthetic] rho={res.params['L.y']:.4f} (true {rho_true}), SE={res.se_windmeijer['L.y']:.4f}")
    print(f"[GMM Synthetic] beta={res.params['WPE']:.4f} (true {beta_true}), SE={res.se_windmeijer['WPE']:.4f}")
    print(f"[GMM Synthetic] instruments={res.n_instruments} < N={res.n_groups}, AR2_p={res.ar2_p:.3f}, Hansen_p={res.hansen_p:.3f}")

    assert abs(res.params["L.y"] - rho_true) < 2.0 * res.se_windmeijer["L.y"], f"rho outside 95% CI: {res.params['L.y']}"
    assert abs(res.params["WPE"] - beta_true) < 2.0 * res.se_windmeijer["WPE"], f"beta outside 95% CI: {res.params['WPE']}"
    assert res.n_instruments < res.n_groups, "Instrument proliferation!"
    assert res.ar2_p > 0.05, f"Unexpected AR(2) rejection: {res.ar2_p}"
    assert res.hansen_p > 0.05, f"Unexpected Hansen rejection: {res.hansen_p}"
    print("PASS: System GMM synthetic recovery & diagnostics verified.")


def test_fractional_logit_and_tobit():
    """Verify Fractional Logit & Tobit APEs recover known linear-index partial effects."""
    rng = np.random.default_rng(123)
    N, T = 25, 12
    rows = []
    for i in range(N):
        alpha_i = rng.normal(0.0, 0.25)
        for t in range(T):
            wpe = rng.uniform(0.1, 0.9)
            soc = rng.uniform(0.1, 0.9)
            gov = rng.uniform(0.1, 0.9)
            eco = rng.uniform(0.1, 0.9)
            eta = -0.2 + alpha_i - 0.5 * wpe - 0.3 * soc - 0.1 * gov - 0.1 * eco
            mu = 1.0 / (1.0 + np.exp(-eta))
            # Bounded continuous outcome centered at mu
            y = np.clip(mu + rng.normal(0.0, 0.02), 0.05, 0.95)
            rows.append({"iso3": f"C{i:02d}", "year": 2000 + t, "VCC": y, "WPE": wpe, "soc": soc, "gov": gov, "eco": eco})
    df = pd.DataFrame(rows)
    fl = fit_fractional_logit(df, include_year_fe=True)
    tb = fit_tobit_bounded(df, include_year_fe=True)
    # True average partial effect of WPE ≈ -0.5 * mean(mu*(1-mu)) ≈ -0.115
    print(f"[FracLogit] APE={fl['ape_coef']:.4f} (SE={fl['ape_se']:.4f}, p={fl['ape_p']:.4g})")
    print(f"[Tobit]     APE={tb['ape_coef']:.4f} (SE={tb['ape_se']:.4f}, p={tb['ape_p']:.4g})")
    assert -0.16 < fl["ape_coef"] < -0.08, f"FracLogit APE out of range: {fl['ape_coef']}"
    assert abs(fl["ape_coef"] - tb["ape_coef"]) < 0.02, "FracLogit and Tobit APE diverged unexpectedly"
    print("PASS: Fractional Logit & Tobit APEs verified.")


if __name__ == "__main__":
    test_system_gmm_synthetic()
    test_fractional_logit_and_tobit()
