"""Publication-grade matplotlib figures for Asian WPE & Climate Vulnerability (1995-2024)."""

from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 220,
    "savefig.bbox": "tight",
})

SUBREGION_COLORS = {
    "South Asia": "#D55E00",
    "East Asia": "#0072B2",
    "Southeast Asia": "#009E73",
    "Central Asia": "#CC79A7",
    "West Asia & Caucasus": "#E69F00",
}


def plot_fig1_trends(df_43: pd.DataFrame, out_dir: Path) -> Path:
    """Fig 1: Regional trajectories of WPE & Climate Vulnerability (1995-2024)."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), sharex=True)

    for ax, col, title, ylabel in [
        (axes[0], "WPE", "A. Women's Political Empowerment (WPE), 1995–2024", "Mean WPE Index (0–1)"),
        (axes[1], "VCC", "B. Climate Change Vulnerability (VCC), 1995–2024", "Mean ND-GAIN Vulnerability (0–1)"),
    ]:
        ax.axvspan(2017.5, 2024.5, color="#F3E5AB", alpha=0.35, label="Post-Paper Era (2018–2024)")
        ax.axvline(2017, color="#666666", linestyle=":", linewidth=1.1)

        # Sub-region lines
        for subreg, color in SUBREGION_COLORS.items():
            s = df_43[df_43["subregion"] == subreg].groupby("year")[col].mean()
            ax.plot(s.index, s.values, label=subreg, color=color, linewidth=1.7, alpha=0.85)

        # All-Asia bold line
        overall = df_43.groupby("year")[col].mean()
        ax.plot(overall.index, overall.values, label="All Asia (43 countries)", color="#111111", linewidth=2.8)

        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
        ax.set_xlabel("Year", fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_xlim(1995, 2024.5)

    # Annotate post-2020 WPE reversal on Panel A
    w20 = df_43[df_43["year"] == 2020]["WPE"].mean()
    w24 = df_43[df_43["year"] == 2024]["WPE"].mean()
    axes[0].annotate(
        f"2020–24 reversal\n({w20:.3f} → {w24:.3f})",
        xy=(2024, w24),
        xytext=(2013.5, w24 - 0.11),
        arrowprops=dict(arrowstyle="->", color="#B22222", lw=1.3),
        fontsize=8.5,
        color="#B22222",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#B22222", alpha=0.9),
    )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.07))
    fig.suptitle("Asian Trends in Women's Political Empowerment and Climate Vulnerability (1995–2024)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = out_dir / "fig1_asia_trends_1995_2024.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_fig2_estimators(t1: pd.DataFrame, t6: dict, t7: pd.DataFrame, out_dir: Path) -> Path:
    """Fig 2: Forest plot comparing WPE coefficient across all econometric estimators."""
    items = []
    # From Table 1
    t1_map = [
        ("(2) OLS (Sub-reg FE, Controls)", "OLS + Sub-region FE", "Baseline"),
        ("(3) Random Effects", "Random Effects (RE)", "Baseline"),
        ("(4) 1-Way FE (Paper Spec)", "1-Way Country FE (Paper Spec)", "Baseline"),
        ("(5) 2-Way FE (Clustered SE) [Main]", "2-Way FE (Clustered SE) [Main]", "Upgraded"),
        ("(6) 2-Way FE (Driscoll-Kraay SE)", "2-Way FE (Driscoll-Kraay SE)", "Upgraded"),
        ("(7) 2-Way FE (All 43, Readiness)", "2-Way FE (All 43, Readiness)", "Upgraded"),
    ]
    for key, lbl, cat in t1_map:
        r = t1[t1["spec"] == key].iloc[0]
        items.append((lbl, r["WPE_coef"], r["WPE_se"], cat))

    # Bounded models
    bd = t6["bounded"]
    for key, lbl, cat in [
        ("Fractional Logit QMLE (2-Way FE)", "Fractional Logit APE (2-Way FE)", "Robustness"),
        ("Tobit [0,1] (1-Way FE, Paper Spec)", "Tobit [0,1] APE (1-Way FE)", "Baseline"),
    ]:
        r = bd[bd["model"] == key].iloc[0]
        items.append((lbl, r["wpe_ape"], r["se"], cat))

    # DFE Long-Run
    dfe = t6["dfe"]
    for key, lbl, cat in [
        ("DFE / ECM (1-Way FE, Paper Spec)", "DFE / ECM Long-Run (1-Way FE)", "Baseline"),
        ("DFE / ECM (2-Way FE)", "DFE / ECM Long-Run (2-Way FE)", "Robustness"),
    ]:
        r = dfe[dfe["model"] == key].iloc[0]
        items.append((lbl, r["lr_wpe"], r["lr_wpe_se"], cat))

    # System GMM
    for idx, lbl in [
        (0, "System GMM 5-Yr Avg (Period FE)"),
        (2, "System GMM Annual Collapsed (Era FE)"),
    ]:
        r = t7.iloc[idx]
        items.append((lbl, r["WPE_coef"], r["WPE_se"], "Dynamic GMM"))

    df_p = pd.DataFrame(items, columns=["label", "coef", "se", "cat"]).iloc[::-1].reset_index(drop=True)
    cat_colors = {"Baseline": "#7F7F7F", "Upgraded": "#0072B2", "Robustness": "#009E73", "Dynamic GMM": "#D55E00"}

    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    ax.axvline(0.0, color="#222222", linestyle="--", linewidth=1.1)

    for i, row in df_p.iterrows():
        c = cat_colors[row["cat"]]
        ci = 1.96 * row["se"]
        ax.errorbar(
            row["coef"], i, xerr=ci, fmt="o", color=c, ecolor=c,
            elinewidth=2.0, capsize=4, markersize=7,
            label=row["cat"] if row["cat"] not in ax.get_legend_handles_labels()[1] else None,
        )
        # Right-align numeric text outside the error bar
        x_txt = row["coef"] + ci + 0.004
        ax.text(x_txt, i, f"{row['coef']:+.4f}", va="center", ha="left", fontsize=8.5, color="#222222")

    ax.set_yticks(range(len(df_p)))
    ax.set_yticklabels(df_p["label"], fontsize=9.5)
    ax.set_xlabel("Estimated Effect of WPE on Climate Vulnerability (with 95% CI)", fontsize=10)
    ax.set_title("Comparison of WPE Effect Across Estimators (Asia, 1995–2024)", fontsize=12, fontweight="bold", pad=10)
    # Expand x right margin for text labels
    xmin, xmax = ax.get_xlim()
    ax.set_xlim(xmin - 0.01, xmax + 0.04)
    ax.legend(loc="lower left", frameon=True, facecolor="white", fontsize=9)
    plt.tight_layout()
    out = out_dir / "fig2_estimator_comparison.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_fig3_components_and_lags(t2: pd.DataFrame, t3: dict, out_dir: Path) -> Path:
    """Fig 3: (A) WPE Components (1-Way vs 2-Way FE), (B) Distributed Lags, (C) Asymmetry."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9))

    # Panel A: WPE & Components
    ax = axes[0]
    comps = ["WPE", "WCL", "WPCS", "WPP"]
    y_pos = np.arange(len(comps))
    s1 = t2[t2["model"] == "1-Way FE (Paper Spec)"].set_index("component").loc[comps]
    s2 = t2[t2["model"] == "2-Way FE (Clustered SE)"].set_index("component").loc[comps]

    ax.axvline(0.0, color="#222222", linestyle="--", lw=1.0)
    ax.errorbar(s1["coef"], y_pos + 0.14, xerr=1.96 * s1["se"], fmt="s", color="#888888", capsize=3.5, label="1-Way FE (Paper)")
    ax.errorbar(s2["coef"], y_pos - 0.14, xerr=1.96 * s2["se"], fmt="o", color="#0072B2", capsize=3.5, label="2-Way FE (Clustered)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(["Overall WPE", "Civil Liberties\n(WCL)", "Civil Society\n(WPCS)", "Political Part.\n(WPP)"], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Coefficient (95% CI)")
    ax.set_title("A. WPE Sub-Components", fontsize=11, fontweight="bold")
    ax.set_ylim(3.65, -0.55)
    ax.legend(loc="lower left", fontsize=8.0, framealpha=0.92)

    # Panel B: Distributed Lags (2-Way FE Clustered + Driscoll-Kraay)
    ax = axes[1]
    lags = t3["lags"]
    x_idx = np.arange(len(lags))
    ax.axhline(0.0, color="#222222", linestyle="--", lw=1.0)
    ax.errorbar(x_idx - 0.08, lags["twfe_coef"], yerr=1.96 * lags["twfe_se_clust"], fmt="o-", color="#0072B2", capsize=4, lw=1.8, label="2-Way FE (Clustered)")
    ax.errorbar(x_idx + 0.08, lags["twfe_coef"], yerr=1.96 * lags["twfe_se_dk"], fmt="d--", color="#009E73", capsize=4, lw=1.3, alpha=0.85, label="2-Way FE (Driscoll-Kraay)")
    ax.set_xticks(x_idx)
    ax.set_xticklabels(["t", "t-1", "t-2", "t-3", "t-5"], fontsize=9.5)
    ax.set_xlabel("WPE Lag Horizon (Years)")
    ax.set_ylabel("Estimated WPE Coefficient")
    ax.set_title("B. Distributed Lag Effects", fontsize=11, fontweight="bold")
    ax.legend(loc="best", fontsize=8.5)

    # Panel C: Asymmetry (Cumulative Gains vs. Cumulative Drops)
    ax = axes[2]
    asym = t3["asymmetry"]
    r2w = asym[asym["model"] == "2-Way FE (Clustered SE)"].iloc[0]
    r1w = asym[asym["model"] == "1-Way FE (Clustered SE)"].iloc[0]

    ax.axhline(0.0, color="#222222", linestyle="--", lw=1.0)
    ax.errorbar([0 - 0.1, 1 - 0.1], [r1w["beta_pos_gains"], r1w["beta_neg_drops"]],
                yerr=[1.96 * r1w["se_pos"], 1.96 * r1w["se_neg"]],
                fmt="s", color="#888888", capsize=4.5, markersize=7, label="1-Way FE (Clustered)")
    ax.errorbar([0 + 0.1, 1 + 0.1], [r2w["beta_pos_gains"], r2w["beta_neg_drops"]],
                yerr=[1.96 * r2w["se_pos"], 1.96 * r2w["se_neg"]],
                fmt="o", color="#D55E00", capsize=4.5, markersize=7, label="2-Way FE (Clustered)")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Cumulative Gains\n(WPE+)", "Cumulative Drops\n(WPE−)"], fontsize=9.5)
    ax.set_xlim(-0.5, 1.5)
    ax.set_title(f"C. Asymmetric Response\n(2-Way Symmetry p={r2w['symmetry_p']:.3f})", fontsize=10.5, fontweight="bold")
    ax.legend(loc="best", fontsize=8.5)

    fig.suptitle("Disaggregated Components, Lagged Transmission, and Asymmetric Effects (Asia, 1995–2024)", fontsize=12.5, fontweight="bold", y=1.03)
    plt.tight_layout()
    out = out_dir / "fig3_components_and_lags.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_fig4_subgroups(t5: pd.DataFrame, out_dir: Path) -> Path:
    """Fig 4: Subgroup & temporal heterogeneity forest plot (2-Way FE vs 1-Way FE)."""
    left_cats = ["Sub-region", "Time Window"]
    right_cats = ["Income (FY24)", "Fragility", "Development", "Size/Geo"]

    d_left = t5[t5["category"].isin(left_cats)].reset_index(drop=True)
    d_right = t5[t5["category"].isin(right_cats)].reset_index(drop=True)

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.8))
    for ax, sub, title in [
        (axes[0], d_left, "A. Sub-Regions & Time Windows"),
        (axes[1], d_right, "B. Income, Fragility, LDC & Size"),
    ]:
        sub = sub.iloc[::-1].reset_index(drop=True)
        y = np.arange(len(sub))
        ax.axvline(0.0, color="#222222", linestyle="--", lw=1.0)
        ax.errorbar(sub["owfe_coef"], y + 0.16, xerr=1.96 * sub["owfe_se"], fmt="s", color="#999999",
                    capsize=3, markersize=5, alpha=0.85, label="1-Way FE (Paper Spec)")
        ax.errorbar(sub["twfe_coef"], y - 0.16, xerr=1.96 * sub["twfe_se_clust"], fmt="o", color="#0072B2",
                    capsize=3.5, markersize=6, label="2-Way FE (Clustered SE)")
        labels = [f"{r['subgroup']} (N={r['countries']})" for _, r in sub.iterrows()]
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=8.8)
        ax.set_xlabel("WPE Coefficient on Climate Vulnerability (95% CI)", fontsize=9.5)
        ax.set_title(title, fontsize=11.5, fontweight="bold")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Subgroup and Temporal Heterogeneity Across Asia (1995–2024)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = out_dir / "fig4_subgroup_heterogeneity.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_fig5_marginal_effects(t4: dict, out_dir: Path) -> Path:
    """Fig 5: 3-panel Marginal Effects Plots for WPE x Social, Governance, and Economic Readiness."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    specs = [
        ("soc", "Social Readiness (soc)", "#0072B2"),
        ("gov", "Governance Readiness (gov)", "#009E73"),
        ("eco", "Economic Readiness (eco)", "#D55E00"),
    ]
    mod_df = t4["moderation"].set_index("channel_code")

    for ax, (ch, title, color) in zip(axes, specs):
        mc = t4["marginal_curves"][ch]
        r = mod_df.loc[ch]

        ax.axhline(0.0, color="#222222", linestyle="--", lw=1.0)
        ax.fill_between(mc["z"], mc["ci_low"], mc["ci_high"], color=color, alpha=0.18, label="2-Way FE 95% CI")
        ax.plot(mc["z"], mc["me_twfe"], color=color, linewidth=2.3, label="2-Way FE Marginal Effect")
        ax.plot(mc["z"], mc["me_owfe"], color="#555555", linestyle=":", linewidth=1.6, label="1-Way FE (Paper Style)")

        ax.set_title(f"WPE × {title}\n(2-Way Inter.={r['twfe_inter']:+.3f}, p={r['twfe_inter_p']:.3f})", fontsize=10.5, fontweight="bold")
        ax.set_xlabel(title, fontsize=9.5)
        ax.set_ylabel("Marginal Effect of WPE on VCC", fontsize=9.5)
        ax.legend(loc="best", fontsize=8)

    fig.suptitle("Conditional Marginal Effects of WPE Across ND-GAIN Readiness Channels (Asia, 1995–2024)", fontsize=12.5, fontweight="bold", y=1.03)
    plt.tight_layout()
    out = out_dir / "fig5_marginal_effects_channels.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_fig6_jackknife_and_quantiles(t1: pd.DataFrame, t3: dict, t6: dict, out_dir: Path) -> Path:
    """Fig 6: (A) 42-Country Leave-One-Country-Out Jackknife Stability; (B) Quantile Regression Profile."""
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8))

    # Panel A: Jackknife (2-Way FE)
    ax = axes[0]
    jk = t6["jackknife"].sort_values("twfe_coef").reset_index(drop=True)
    base_tw = float(t1[t1["spec"] == "(5) 2-Way FE (Clustered SE) [Main]"]["WPE_coef"].iloc[0])

    x = np.arange(len(jk))
    ax.axhline(0.0, color="#222222", linestyle="--", lw=1.0)
    ax.axhline(base_tw, color="#0072B2", linestyle="-", lw=1.4, alpha=0.8, label=f"Full 42-Country 2-Way FE ({base_tw:+.4f})")
    ax.fill_between(x, jk["twfe_coef"] - 1.96 * jk["twfe_se"], jk["twfe_coef"] + 1.96 * jk["twfe_se"],
                    color="#0072B2", alpha=0.14, label="95% CI (Clustered)")
    ax.plot(x, jk["twfe_coef"], "o-", color="#0072B2", markersize=4, lw=1.3)

    # Annotate top 2 most extreme drops at both ends with staggered offsets
    annot_offsets = [
        (0, (1.5, -0.0085)),
        (1, (3.2, -0.0065)),
        (len(jk) - 2, (-3.5, 0.0055)),
        (len(jk) - 1, (-1.0, 0.0085)),
    ]
    for idx, (dx, dy) in annot_offsets:
        row = jk.iloc[idx]
        ax.annotate(
            f"-{row['dropped_iso3']}",
            xy=(idx, row["twfe_coef"]),
            xytext=(idx + dx, row["twfe_coef"] + dy),
            ha="center",
            fontsize=8,
            fontweight="bold",
            color="#B22222",
            arrowprops=dict(arrowstyle="-", color="#B22222", lw=0.8, alpha=0.7),
        )

    ax.set_xticks(range(0, len(jk), 4))
    ax.set_xticklabels([jk.iloc[i]["dropped_iso3"] for i in range(0, len(jk), 4)], rotation=45, fontsize=8)
    ax.set_xlabel("Dropped Country (Sorted by Resulting 2-Way FE WPE Estimate)", fontsize=9.5)
    ax.set_ylabel("2-Way FE WPE Coefficient", fontsize=9.5)
    ax.set_title("A. Leave-One-Country-Out Jackknife Stability (42 Countries)", fontsize=11, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.5)

    # Panel B: Quantile Regression Profile
    ax = axes[1]
    qdf = t3["quantiles"]
    qs = qdf["quantile"].values
    ax.axhline(0.0, color="#222222", linestyle="--", lw=1.0)
    ax.axhline(base_tw, color="#0072B2", linestyle=":", lw=1.3, label=f"Mean 2-Way FE ({base_tw:+.4f})")
    ax.errorbar(qs - 0.012, qdf["canay_fe_coef"], yerr=1.96 * qdf["canay_fe_se"], fmt="o-", color="#009E73",
                capsize=4, lw=2.0, label="Canay FE Quantile Reg (Within-Country)")
    ax.errorbar(qs + 0.012, qdf["pooled_qreg_coef"], yerr=1.96 * qdf["pooled_qreg_se"], fmt="s--", color="#D55E00",
                capsize=4, lw=1.6, alpha=0.85, label="Pooled Quantile Reg (Sub-reg + Year FE)")
    ax.set_xticks(qs)
    ax.set_xticklabels([f"Q{int(q*100)}" for q in qs], fontsize=9.5)
    ax.set_xlabel("Climate Vulnerability Quantile (Q10 = Least Vulnerable → Q90 = Most Vulnerable)", fontsize=9.5)
    ax.set_ylabel("Estimated WPE Coefficient", fontsize=9.5)
    ax.set_title("B. Distributional Effects Across Vulnerability Quantiles", fontsize=11, fontweight="bold")
    ax.legend(loc="best", fontsize=8.5)

    fig.suptitle("Influence Diagnostics (Jackknife) and Distributional Heterogeneity (Quantiles)", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = out_dir / "fig6_jackknife_and_quantiles.png"
    fig.savefig(out)
    plt.close(fig)
    return out
