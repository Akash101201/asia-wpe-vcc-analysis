"""Two-Step Blundell-Bond System GMM with Windmeijer (2005) Finite-Sample SE Correction,
Roodman (2009) Collapsed Instruments, Arellano-Bond AR(1)/AR(2) Tests, and Hansen J-Test.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class SystemGMMResult:
    params: pd.Series
    se_windmeijer: pd.Series
    se_onestep: pd.Series
    tstats: pd.Series
    pvalues: pd.Series
    n_obs_diff: int
    n_obs_level: int
    n_groups: int
    n_instruments: int
    ar1_z: float
    ar1_p: float
    ar2_z: float
    ar2_p: float
    hansen_j: float
    hansen_df: int
    hansen_p: float
    wald_chi2: float
    wald_p: float
    long_run_wpe: float | None = None
    long_run_wpe_se: float | None = None


def _build_panel_matrices(
    df: pd.DataFrame,
    id_col: str,
    time_col: str,
    y_col: str,
    endog_cols: list[str],
    exog_cols: list[str],
    min_lag_y: int = 2,
    max_lag_y: int = 3,
    min_lag_endog: int = 2,
    max_lag_endog: int = 3,
    include_time_dummies: bool = True,
    collapse: bool = True,
):
    """Build per-group stacked (difference + level) design and collapsed instrument matrices."""
    data = df.sort_values([id_col, time_col]).copy()
    times = sorted(data[time_col].unique())
    t_to_idx = {t: idx for idx, t in enumerate(times)}
    T = len(times)

    # Effective estimation periods: t_idx >= 2 so both Delta y_{t-1} and y_{t-2} exist
    est_t = list(range(2, T))
    # Time dummies (drop first estimation period to avoid collinearity with intercept)
    td_times = est_t[1:] if include_time_dummies and len(est_t) > 1 else []
    n_td = len(td_times)

    reg_names = [f"L.{y_col}"] + list(endog_cols) + list(exog_cols) + [f"td_{times[t]}" for t in td_times] + ["const"]
    k = len(reg_names)

    # Instrument layout (collapsed Roodman style):
    # Difference block GMM instruments:
    #   - lags min_lag_y..max_lag_y of y
    #   - lags min_lag_endog..max_lag_endog of each endog_col
    # Level block GMM instruments:
    #   - Delta y_{t-1} (1 col)
    #   - Delta endog_{t-1} (1 col each)
    # IV-style instruments (stacked in diff & level, or level-only for constant & time dummies):
    #   - exog_cols (Delta x in diff, x in level)
    #   - time dummies (Delta td in diff, td in level)
    #   - constant (0 in diff, 1 in level)
    y_lags = list(range(min_lag_y, max_lag_y + 1))
    e_lags = list(range(min_lag_endog, max_lag_endog + 1))

    n_gmm_diff = len(y_lags) + len(endog_cols) * len(e_lags)
    n_gmm_lev = 1 + len(endog_cols)
    n_iv = len(exog_cols) + n_td + 1

    if not collapse:
        raise NotImplementedError("Only Roodman collapsed instruments are enabled to prevent instrument proliferation.")

    L = n_gmm_diff + n_gmm_lev + n_iv

    Y_list, X_list, Z_list, H_list, n_diff_list, t_diff_list = [], [], [], [], [], []
    groups = sorted(data[id_col].unique())

    for gid in groups:
        sub = data[data[id_col] == gid].set_index(time_col)
        # Map into dense arrays of length T
        y_arr = np.full(T, np.nan)
        endog_arr = np.full((T, len(endog_cols)), np.nan)
        exog_arr = np.full((T, len(exog_cols)), np.nan)

        for t_val, row in sub.iterrows():
            ti = t_to_idx[t_val]
            y_arr[ti] = row[y_col]
            for j, c in enumerate(endog_cols):
                endog_arr[ti, j] = row[c]
            for j, c in enumerate(exog_cols):
                exog_arr[ti, j] = row[c]

        # Build difference rows (t in est_t)
        yd_rows, xd_rows, zd_rows, td_idx_rows = [], [], [], []
        for t in est_t:
            if np.isnan(y_arr[t]) or np.isnan(y_arr[t - 1]) or np.isnan(y_arr[t - 2]):
                continue
            if len(endog_cols) and (np.any(np.isnan(endog_arr[t])) or np.any(np.isnan(endog_arr[t - 1]))):
                continue
            if len(exog_cols) and (np.any(np.isnan(exog_arr[t])) or np.any(np.isnan(exog_arr[t - 1]))):
                continue

            dy = y_arr[t] - y_arr[t - 1]
            x_row = np.zeros(k)
            x_row[0] = y_arr[t - 1] - y_arr[t - 2]
            idx = 1
            for j in range(len(endog_cols)):
                x_row[idx] = endog_arr[t, j] - endog_arr[t - 1, j]
                idx += 1
            for j in range(len(exog_cols)):
                x_row[idx] = exog_arr[t, j] - exog_arr[t - 1, j]
                idx += 1
            for j, td_t in enumerate(td_times):
                x_row[idx] = (1.0 if t == td_t else 0.0) - (1.0 if (t - 1) == td_t else 0.0)
                idx += 1
            x_row[idx] = 0.0  # constant drops out in first difference

            z_row = np.zeros(L)
            z_pos = 0
            for lag in y_lags:
                if t - lag >= 0 and not np.isnan(y_arr[t - lag]):
                    z_row[z_pos] = y_arr[t - lag]
                z_pos += 1
            for j in range(len(endog_cols)):
                for lag in e_lags:
                    if t - lag >= 0 and not np.isnan(endog_arr[t - lag, j]):
                        z_row[z_pos] = endog_arr[t - lag, j]
                    z_pos += 1
            # Level-GMM columns are 0 in difference rows
            z_pos += n_gmm_lev
            # IV columns for exog + time dummies (first-differenced), const=0
            for j in range(len(exog_cols)):
                z_row[z_pos] = exog_arr[t, j] - exog_arr[t - 1, j]
                z_pos += 1
            for j, td_t in enumerate(td_times):
                z_row[z_pos] = (1.0 if t == td_t else 0.0) - (1.0 if (t - 1) == td_t else 0.0)
                z_pos += 1
            z_row[z_pos] = 0.0

            yd_rows.append(dy)
            xd_rows.append(x_row)
            zd_rows.append(z_row)
            td_idx_rows.append(t)

        # Build level rows (t in est_t)
        yl_rows, xl_rows, zl_rows = [], [], []
        for t in est_t:
            if np.isnan(y_arr[t]) or np.isnan(y_arr[t - 1]):
                continue
            if len(endog_cols) and np.any(np.isnan(endog_arr[t])):
                continue
            if len(exog_cols) and np.any(np.isnan(exog_arr[t])):
                continue

            x_row = np.zeros(k)
            x_row[0] = y_arr[t - 1]
            idx = 1
            for j in range(len(endog_cols)):
                x_row[idx] = endog_arr[t, j]
                idx += 1
            for j in range(len(exog_cols)):
                x_row[idx] = exog_arr[t, j]
                idx += 1
            for j, td_t in enumerate(td_times):
                x_row[idx] = 1.0 if t == td_t else 0.0
                idx += 1
            x_row[idx] = 1.0  # constant in level equation

            z_row = np.zeros(L)
            z_pos = n_gmm_diff
            # Level GMM instruments: Delta y_{t-1} and Delta endog_{t-1}
            if t - 2 >= 0 and not np.isnan(y_arr[t - 1]) and not np.isnan(y_arr[t - 2]):
                z_row[z_pos] = y_arr[t - 1] - y_arr[t - 2]
            z_pos += 1
            for j in range(len(endog_cols)):
                if t - 2 >= 0 and not np.isnan(endog_arr[t - 1, j]) and not np.isnan(endog_arr[t - 2, j]):
                    z_row[z_pos] = endog_arr[t - 1, j] - endog_arr[t - 2, j]
                z_pos += 1
            # IV columns in levels
            for j in range(len(exog_cols)):
                z_row[z_pos] = exog_arr[t, j]
                z_pos += 1
            for j, td_t in enumerate(td_times):
                z_row[z_pos] = 1.0 if t == td_t else 0.0
                z_pos += 1
            z_row[z_pos] = 1.0

            yl_rows.append(y_arr[t])
            xl_rows.append(x_row)
            zl_rows.append(z_row)

        if not yd_rows or not yl_rows:
            continue

        nd = len(yd_rows)
        nl = len(yl_rows)
        Y_i = np.concatenate([np.array(yd_rows), np.array(yl_rows)])
        X_i = np.vstack([np.array(xd_rows), np.array(xl_rows)])
        Z_i = np.vstack([np.array(zd_rows), np.array(zl_rows)])

        # Step-1 weighting block H_i: tridiagonal (2 on diag, -1 on adjacent consecutive periods) for diff, I for level
        H_d = np.eye(nd) * 2.0
        for a in range(nd):
            for b in range(nd):
                if abs(td_idx_rows[a] - td_idx_rows[b]) == 1:
                    H_d[a, b] = -1.0
        H_i = np.zeros((nd + nl, nd + nl))
        H_i[:nd, :nd] = H_d
        H_i[nd:, nd:] = np.eye(nl)

        Y_list.append(Y_i)
        X_list.append(X_i)
        Z_list.append(Z_i)
        H_list.append(H_i)
        n_diff_list.append(nd)
        t_diff_list.append(td_idx_rows)

    return Y_list, X_list, Z_list, H_list, n_diff_list, t_diff_list, reg_names


def _arellano_bond_ar_test(
    order: int,
    e_diff_list: list[np.ndarray],
    t_diff_list: list[list[int]],
    X_diff_list: list[np.ndarray],
    Z_list: list[np.ndarray],
    u_full_list: list[np.ndarray],
    W_mat: np.ndarray,
    A_mat: np.ndarray,
    S_ZX: np.ndarray,
    V_theta: np.ndarray,
) -> tuple[float, float]:
    """Arellano-Bond (1991) / Roodman (2009) m-test for AR(order) in first-differenced residuals."""
    N = len(e_diff_list)
    k = S_ZX.shape[1]

    num = 0.0
    d0 = 0.0
    d1_vec = np.zeros(k)
    d2_vec = np.zeros(Z_list[0].shape[1])

    for i in range(N):
        e_i = e_diff_list[i]
        ts = t_diff_list[i]
        t_pos = {t: idx for idx, t in enumerate(ts)}
        # Build aligned lag vector w_i (e_{i, t-order})
        w_i = np.zeros_like(e_i)
        for idx, t in enumerate(ts):
            if (t - order) in t_pos:
                w_i[idx] = e_i[t_pos[t - order]]
        num += float(w_i @ e_i)
        d0 += float((w_i @ e_i) ** 2)
        d1_vec += w_i @ X_diff_list[i]
        d2_vec += (w_i @ e_i) * (Z_list[i].T @ u_full_list[i])

    # Variance = d0 - 2 * d1' * A * S_ZX' * W * d2 + d1' * V_theta * d1
    term_mid = -2.0 * float(d1_vec @ A_mat @ S_ZX.T @ W_mat @ d2_vec)
    term_last = float(d1_vec @ V_theta @ d1_vec)
    var = d0 + term_mid + term_last
    if var <= 0:
        var = max(d0, 1e-12)
    z = num / np.sqrt(var)
    p = 2.0 * (1.0 - stats.norm.cdf(abs(z)))
    return float(z), float(p)


def fit_system_gmm(
    df: pd.DataFrame,
    id_col: str,
    time_col: str,
    y_col: str,
    endog_cols: list[str],
    exog_cols: list[str],
    min_lag_y: int = 2,
    max_lag_y: int = 3,
    min_lag_endog: int = 2,
    max_lag_endog: int = 3,
    include_time_dummies: bool = True,
    wpe_col_for_lr: str | None = "WPE",
) -> SystemGMMResult:
    """Fit Two-Step Blundell-Bond System GMM with Windmeijer finite-sample SEs."""
    Y_list, X_list, Z_list, H_list, n_diff_list, t_diff_list, reg_names = _build_panel_matrices(
        df=df,
        id_col=id_col,
        time_col=time_col,
        y_col=y_col,
        endog_cols=endog_cols,
        exog_cols=exog_cols,
        min_lag_y=min_lag_y,
        max_lag_y=max_lag_y,
        min_lag_endog=min_lag_endog,
        max_lag_endog=max_lag_endog,
        include_time_dummies=include_time_dummies,
        collapse=True,
    )

    N = len(Y_list)
    k = len(reg_names)
    L = Z_list[0].shape[1]

    # Drop any all-zero instrument columns (e.g. if max_lag exceeds available T)
    col_norms = np.sum([np.sum(np.abs(Z_i), axis=0) for Z_i in Z_list], axis=0)
    keep_cols = col_norms > 1e-12
    Z_list = [Z_i[:, keep_cols] for Z_i in Z_list]
    L = int(np.sum(keep_cols))

    S_ZX = sum(Z_i.T @ X_i for Z_i, X_i in zip(Z_list, X_list))
    S_ZY = sum(Z_i.T @ Y_i for Z_i, Y_i in zip(Z_list, Y_list))

    # Step 1 weighting matrix
    ZHZ = sum(Z_i.T @ H_i @ Z_i for Z_i, H_i in zip(Z_list, H_list))
    W1 = np.linalg.pinv(ZHZ)

    A1 = np.linalg.pinv(S_ZX.T @ W1 @ S_ZX)
    theta1 = A1 @ (S_ZX.T @ W1 @ S_ZY)
    u1_list = [Y_i - X_i @ theta1 for Y_i, X_i in zip(Y_list, X_list)]

    # Robust Step-1 variance & Step-2 optimal weighting matrix
    Omega1 = sum(np.outer(Z_i.T @ u1_i, Z_i.T @ u1_i) for Z_i, u1_i in zip(Z_list, u1_list))
    M1 = A1 @ S_ZX.T @ W1
    V1_rob = M1 @ Omega1 @ M1.T
    se1 = np.sqrt(np.maximum(np.diag(V1_rob), 1e-18))

    # Step 2 estimation
    W2 = np.linalg.pinv(Omega1)
    A2 = np.linalg.pinv(S_ZX.T @ W2 @ S_ZX)
    theta2 = A2 @ (S_ZX.T @ W2 @ S_ZY)
    u2_list = [Y_i - X_i @ theta2 for Y_i, X_i in zip(Y_list, X_list)]
    S_Zu2 = sum(Z_i.T @ u2_i for Z_i, u2_i in zip(Z_list, u2_list))

    # Windmeijer (2005) finite-sample variance correction
    D = np.zeros((k, k))
    W2_g2 = W2 @ S_Zu2
    for j in range(k):
        dOmega_dj = np.zeros((L, L))
        for X_i, Z_i, u1_i in zip(X_list, Z_list, u1_list):
            xj = X_i[:, j]
            zxj = Z_i.T @ xj
            zu1 = Z_i.T @ u1_i
            dOmega_dj -= np.outer(zxj, zu1) + np.outer(zu1, zxj)
        D[:, j] = -A2 @ S_ZX.T @ W2 @ dOmega_dj @ W2_g2

    V_wind = A2 + D @ A2 + A2 @ D.T + D @ V1_rob @ D.T
    # Symmetrize numerically
    V_wind = 0.5 * (V_wind + V_wind.T)
    se_wind = np.sqrt(np.maximum(np.diag(V_wind), 1e-18))

    # Finite-sample t-stats with df = N - 1 (matches Stata xtabond2 small option)
    tstats = theta2 / se_wind
    pvalues = 2.0 * (1.0 - stats.t.cdf(np.abs(tstats), df=max(N - 1, 1)))

    # Hansen J-test of overidentifying restrictions
    hansen_j = float(S_Zu2.T @ W2 @ S_Zu2)
    hansen_df = max(L - k, 1)
    hansen_p = float(1.0 - stats.chi2.cdf(hansen_j, df=hansen_df))

    # Overall Wald chi2 (excluding constant)
    non_const = [i for i, n in enumerate(reg_names) if n != "const"]
    b_nc = theta2[non_const]
    V_nc = V_wind[np.ix_(non_const, non_const)]
    wald_chi2 = float(b_nc.T @ np.linalg.pinv(V_nc) @ b_nc)
    wald_p = float(1.0 - stats.chi2.cdf(wald_chi2, df=len(non_const)))

    # Arellano-Bond AR(1) and AR(2) tests on differenced residuals
    e_diff_list = [u2_i[:nd] for u2_i, nd in zip(u2_list, n_diff_list)]
    X_diff_list = [X_i[:nd, :] for X_i, nd in zip(X_list, n_diff_list)]
    ar1_z, ar1_p = _arellano_bond_ar_test(
        1, e_diff_list, t_diff_list, X_diff_list, Z_list, u2_list, W2, A2, S_ZX, V_wind
    )
    ar2_z, ar2_p = _arellano_bond_ar_test(
        2, e_diff_list, t_diff_list, X_diff_list, Z_list, u2_list, W2, A2, S_ZX, V_wind
    )

    # Long-run multiplier for WPE via Delta method: beta / (1 - rho)
    lr_wpe, lr_se = None, None
    if wpe_col_for_lr and wpe_col_for_lr in reg_names:
        rho_idx = 0
        w_idx = reg_names.index(wpe_col_for_lr)
        rho = theta2[rho_idx]
        beta = theta2[w_idx]
        if abs(1.0 - rho) > 1e-4:
            lr_wpe = float(beta / (1.0 - rho))
            grad = np.array([beta / ((1.0 - rho) ** 2), 1.0 / (1.0 - rho)])
            sub_V = V_wind[np.ix_([rho_idx, w_idx], [rho_idx, w_idx])]
            lr_se = float(np.sqrt(max(float(grad @ sub_V @ grad), 1e-18)))

    return SystemGMMResult(
        params=pd.Series(theta2, index=reg_names),
        se_windmeijer=pd.Series(se_wind, index=reg_names),
        se_onestep=pd.Series(se1, index=reg_names),
        tstats=pd.Series(tstats, index=reg_names),
        pvalues=pd.Series(pvalues, index=reg_names),
        n_obs_diff=int(sum(n_diff_list)),
        n_obs_level=int(sum(len(Y_i) - nd for Y_i, nd in zip(Y_list, n_diff_list))),
        n_groups=N,
        n_instruments=L,
        ar1_z=ar1_z,
        ar1_p=ar1_p,
        ar2_z=ar2_z,
        ar2_p=ar2_p,
        hansen_j=hansen_j,
        hansen_df=hansen_df,
        hansen_p=hansen_p,
        wald_chi2=wald_chi2,
        wald_p=wald_p,
        long_run_wpe=lr_wpe,
        long_run_wpe_se=lr_se,
    )
