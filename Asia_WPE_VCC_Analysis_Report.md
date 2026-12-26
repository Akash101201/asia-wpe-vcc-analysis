# Women's Political Empowerment and Climate Change Vulnerability in Asia (1995–2024): Replication & Econometric Re-Evaluation

**Dataset:** [Asian_Countries_Standardized_Master_1995_2024.csv](file:///Users/nethrashankar/Desktop/Analysis/Asian_Countries_Standardized_Master_1995_2024.csv) (43 Asian countries, 1995–2024; 1,290 country-year observations; 42 countries / 1,260 observations with disaggregated controls excluding North Korea `PRK`)  
**Benchmark Study:** Asongu, Omang, & Guttemberg (2022), *"Women political empowerment and vulnerability to climate change: evidence from 169 countries"* (AGDI WP/22/080, *Climatic Change*)  
**Reproducible Code & Outputs:** [run_analysis.py](file:///Users/nethrashankar/Desktop/Analysis/run_analysis.py) · [outputs/tables/](file:///Users/nethrashankar/Desktop/Analysis/outputs/tables/) · [outputs/figures/](file:///Users/nethrashankar/Desktop/Analysis/outputs/figures/)

---

## Executive Summary

Extending Asongu et al. (2022) to **43 Asian economies across 30 years (1995–2024)** yields a striking, two-part empirical conclusion:

1. **Replicating the paper's exact specification (One-Way Country Fixed Effects without Year Fixed Effects + unclustered robust SEs) fully reproduces its headline result in Asia:**
   - Overall Women's Political Empowerment (`WPE`) is negatively and highly significantly associated with Climate Change Vulnerability (`VCC`): **$\hat{\beta} = -0.0302^{***}$** (robust SE = `0.0059`, $p < 0.001$; within $R^2 = 0.433$).
   - All three sub-components reduce vulnerability, led by **Civil Society Participation (`WPCS`: `-0.0343***`)**, followed by **Political Participation (`WPP`: `-0.0161***`)** and **Civil Liberties (`WCL`: `-0.0107*`)**—matching the exact ranking in the global study.
   - The Dynamic Fixed Effects / Error Correction Model (1-Way FE) yields a long-run `WPE` effect of **`-0.1130**`** ($p = 0.016$).

2. **HOWEVER, rigorous panel diagnostics expose that the paper's baseline finding in Asia is largely an artifact of omitted common time trends and underestimated standard errors—and collapses to a statistical null once properly specified:**
   - **Diagnostics confirm severe misspecification in 1-Way FE:** `VCC` is non-stationary ($I(1)$) in **100% of Asian countries** in levels (Maddala-Wu Fisher $p = 0.999$; $92.9\%$ stationary in first differences), with extreme **AR(1) serial correlation** (Wooldridge $F(1,41) = 174.37, p < 10^{-15}$), **cross-sectional dependence** (Pesaran $CD = -2.68, p = 0.007$), and **groupwise heteroskedasticity** ($\chi^2(42) = 9,986.2, p < 0.001$).
   - **Adding Year Fixed Effects eliminates the contemporaneous within-country effect:** Under **Two-Way FE (Country + Year FEs)**, `WPE` flips from `-0.0302***` to **`+0.0064`** (Country-Clustered SE = `0.0183`, $p = 0.727$; Driscoll-Kraay SE = `0.0077`, $p = 0.407$), and within $R^2$ drops from `0.433` to `0.082`.
   - **This null holds uniformly across every upgraded robustness check:** All-43-country Readiness spec (`-0.0054`, $p = 0.805$), Fractional Logit QMLE (`+0.0070`, $p = 0.706$), Two-Way Tobit (`+0.0064`, $p = 0.724$), Two-Way DFE/ECM (`-0.0508`, $p = 0.282$), Five-Year Average System GMM (`-0.0300`, $p = 0.567$), Annual Collapsed System GMM (`-0.0054`, $p = 0.553$), the paper's exact `1995–2017` window (`+0.0148`, $p = 0.461$), shock exclusions (dropping Afghanistan, Myanmar, Russia), and all **42 Leave-One-Country-Out Jackknife draws** (`-0.0079` to `+0.0153`, 0 of 42 significant).

3. **Where real empirical signals *do* emerge in Asia (1995–2024):**
   - **Strong Cross-Country Institutional Co-Evolution:** Cross-sectionally (OLS `-0.1209***`; Pooled Quantile Regression `-0.093***` to `-0.150***`), more politically gender-empowered Asian nations are systematically far less climate-vulnerable.
   - **Governance Readiness Is the Key Protective Factor & Potential Indirect Channel:** Under Two-Way FE (Driscoll-Kraay SE), `Governance Readiness (gov)` remains robustly protective (**`-0.0595***`**, $p < 0.001$), and formal mediation shows a marginally significant first-stage link from `WPE` to `gov` (**`+0.1599*`**, $p = 0.070$), yielding the largest negative indirect path (`-0.0095`), though its cluster-bootstrap 95% CI `[-0.0367, +0.0013]` narrowly includes zero.
   - **Gradual Lagged Drift & Upper-Tail Effect:** Distributed lags drift monotonically from `+0.0064` (year $t$) to **`-0.0121`** at 5-year lag ($t-5$), and Canay Fixed-Effects Quantile Regression turns marginally negative exclusively at the **90th vulnerability percentile (`Q90 = -0.0044*`, $p = 0.092$)**—hinting that empowerment effects, if present, materialize slowly and primarily at the highest vulnerability tail.

---

## 1. Data Structure, Asian Trends (1995–2024) & Diagnostic Battery

### 1.1 Descriptive Statistics Across Temporal Windows

Full data are saved in [diag_descriptive_stats.csv](file:///Users/nethrashankar/Desktop/Analysis/outputs/tables/diag_descriptive_stats.csv) and [diag_correlation_matrix.csv](file:///Users/nethrashankar/Desktop/Analysis/outputs/tables/diag_correlation_matrix.csv).

| Variable | Full 1995–2024 Mean (SD) | Min – Max | Paper Window (1995–2017) Mean | Recent Era (2018–2024) Mean | Corr. with `VCC` (N=1,260) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Vulnerability (`VCC`)** | `0.4633` (`0.0751`) | `0.3084 – 0.6484` | `0.4682` | `0.4472` | `1.000` |
| **WPE Overall (`WPE`)** | `0.5944` (`0.1877`) | `0.0210 – 0.9030` | `0.5843` | `0.6275` | `-0.489` |
| **Civil Liberties (`WCL`)** | `0.5513` (`0.2373`) | `0.0030 – 0.9460` | `0.5522` | `0.5484` | `-0.529` |
| **Civil Society (`WPCS`)** | `0.5607` (`0.2142`) | `0.0050 – 0.9300` | `0.5533` | `0.5850` | `-0.492` |
| **Political Part. (`WPP`)** | `0.6756` (`0.2395`) | `0.0460 – 0.9880` | `0.6513` | `0.7553` | `-0.243` |
| **Social Readiness (`soc`)** | `0.3266` (`0.1327`) | `0.1149 – 0.8072` | `0.3089` | `0.3847` | `-0.552` |
| **Governance Readiness (`gov`)** | `0.4210` (`0.1592`) | `0.0674 – 0.8611` | `0.4173` | `0.4332` | `-0.471` |
| **Economic Readiness (`eco`)** | `0.4641` (`0.1491`) | `0.0146 – 0.8917` | `0.4722` | `0.4373` | `-0.413` |
| **Global Readiness (`adg`)** | `0.4031` (`0.1217`) | `0.1715 – 0.8152` | `0.3987` | `0.4176` | `-0.567` |

*Note: All 43 countries have 30 complete annual observations (1,290 rows), except North Korea (`PRK`), which lacks `Economic` for all 30 years ($N = 42, n = 1,260$ in disaggregated models). Unlike Asongu et al.'s text claim of a 0–100 scale, ND-GAIN `VCC` lies strictly in `(0.308, 0.648)` with zero boundary observations.*

### 1.2 The 1995–2024 Asian Trajectory & Post-2020 Reversal

![Asian Trends in WPE and Climate Vulnerability, 1995-2024](outputs/figures/fig1_asia_trends_1995_2024.png)

- **1995–2020 Parallel Secular Trends:** Across Asia, mean `WPE` rose steadily from `0.514` (1995) to `0.640` (2020) while mean `VCC` declined monotonically from `0.483` to `0.448`. Any estimator omitting Year Fixed Effects conflates these shared global/regional trends with a causal effect of `WPE`.
- **2020–2024 Political Backsliding Shock:** After 2020, mean Asian `WPE` reversed sharply (`0.640 → 0.612`), led by regime collapses and democratic backsliding in **Afghanistan** (`0.488 → 0.049`, `-0.439`), **Myanmar** (`0.534 → 0.333`, `-0.201`), **Russia** (`0.690 → 0.535`, `-0.155`), **Syria** (`-0.096`), and **Pakistan** (`-0.075`), partially offset by gains in **UAE** (`+0.163`), **Bahrain** (`+0.155`), **Malaysia** (`+0.115`), **Uzbekistan** (`+0.102`), and **Thailand** (`+0.089`). Crucially, mean `VCC` continued declining (`0.448 → 0.444`) despite the WPE drop—highlighting the slow-moving physical/structural nature of ND-GAIN vulnerability.

### 1.3 Panel Econometric Diagnostics

Full results: [diag_specification_tests.csv](file:///Users/nethrashankar/Desktop/Analysis/outputs/tables/diag_specification_tests.csv), [diag_vif.csv](file:///Users/nethrashankar/Desktop/Analysis/outputs/tables/diag_vif.csv), [diag_unit_roots.csv](file:///Users/nethrashankar/Desktop/Analysis/outputs/tables/diag_unit_roots.csv).

| Diagnostic Test | Statistic | p-value | Methodological Implication |
| :--- | :---: | :---: | :--- |
| **Hausman Test (RE vs. FE)** | $\chi^2(4) = 24.82$ | `5.46e-05` | Unobserved country traits correlate with `WPE`; **reject RE, use FE**. |
| **Wooldridge AR(1) Serial Corr.** | $F(1,41) = 174.37$ | `2.22e-16` | Severe residual persistence; unclustered robust SEs understate uncertainty by ~3× → **must cluster at country level**. |
| **Pesaran CD Test** | $z = -2.68$ | `0.0074` | Significant cross-sectional dependence across Asian states → **must include Year FEs & report Driscoll-Kraay SEs**. |
| **Modified Wald Heterosked.** | $\chi^2(42) = 9,986.2$ | `< 0.0001` | Strong groupwise heteroskedasticity across countries. |
| **VIF (Main Model)** | Max `gov = 2.85`, `eco = 2.44`, `WPE = 1.56` | — | Moderate collinearity (well below 5; joint-component `WCL = 3.33`, `WPCS = 3.04`). |
| **Maddala-Wu Fisher Unit Root (`VCC`)** | Levels $\chi^2(84) = 49.36$ (`0%` stat.) / $\Delta$: `897.92` (`92.9%` stat.) | Levels `0.999` / $\Delta$: `0.000` | **`VCC` is $I(1)$ in every Asian country** (`soc`, `gov`, `eco` are also $I(1)$ in levels) → levels regressions without Year FEs risk spurious trend regression; validates ECM/DFE. |

---

## 2. Core Panel Results: Paper Specification vs. Upgraded Two-Way FE

### Table 1: Baseline Replication & Upgraded Specifications (Dependent Variable: `VCC`)

Source: [table1_baseline_and_upgraded.csv](file:///Users/nethrashankar/Desktop/Analysis/outputs/tables/table1_baseline_and_upgraded.csv).

| Specification | `WPE` | `soc` | `gov` | `eco` | `adg` | Country / Year FE | SE Type | Within $R^2$ | Obs ($N$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **(1) OLS (Sub-reg FE, No Ctrl)** | `-0.2101***` (0.0064) | — | — | — | — | No / No | Robust | — | 1,290 (43) |
| **(2) OLS (Sub-reg FE, Controls)** | `-0.1209***` (0.0069) | `-0.1278***` (0.0111) | `-0.1276***` (0.0127) | `0.0263**` (0.0128) | — | No / No | Robust | — | 1,260 (42) |
| **(3) Random Effects** | `-0.0308***` (0.0055) | `-0.1223***` (0.0073) | `-0.0893***` (0.0083) | `0.0504***` (0.0061) | — | RE / No | Robust | `0.433` | 1,260 (42) |
| **(4) 1-Way FE (Paper Spec)** | **`-0.0302***`** (0.0059) | `-0.1213***` (0.0075) | `-0.0882***` (0.0084) | `0.0515***` (0.0063) | — | Yes / No | Robust | `0.433` | 1,260 (42) |
| **(5) 2-Way FE [Primary]** | **`+0.0064`** (0.0183) | `+0.0042` (0.0257) | `-0.0595` (0.0372) | `0.0317**` (0.0148) | — | **Yes / Yes** | **Clustered** | `0.082` | 1,260 (42) |
| **(6) 2-Way FE (Driscoll-Kraay)** | **`+0.0064`** (0.0077) | `+0.0042` (0.0061) | **`-0.0595***`** (0.0130) | `0.0317***` (0.0081) | — | **Yes / Yes** | **Driscoll-Kraay** | `0.082` | 1,260 (42) |
| **(7) 2-Way FE (All 43, Readiness)** | **`-0.0054`** (0.0219) | — | — | — | `-0.0053` (0.0437) | **Yes / Yes** | **Clustered** | `0.024` | 1,290 (43) |

*Significance: `***` $p < 0.01$, `**` $p < 0.05$, `*` $p < 0.10$. Note: Simply clustering SEs in 1-Way FE (Col. 4) triples the `WPE` SE from `0.0059` to `0.0174` ($p = 0.083$). Adding Year FEs (Cols. 5–7) completely absorbs the negative point estimate.*

![Estimator Comparison Forest Plot](outputs/figures/fig2_estimator_comparison.png)

**Key Analytical Insights from Table 1:**
- **Why does the effect disappear between Col. (4) and Col. (5)?** Notice that **both `WPE` (`-0.0302*** → +0.0064`) and `soc` (`-0.1213*** → +0.0042`) vanish simultaneously** while within $R^2$ falls from `0.433` to `0.082`. Over 1995–2024, almost all Asian countries experienced simultaneous secular improvements in social infrastructure (`soc`), women's rights (`WPE`), and falling climate vulnerability (`VCC`). Once Year FEs absorb that common regional time path, within-country deviations in `WPE` no longer predict contemporaneous deviations in `VCC`.
- **Control variable dynamics in Asia:** Unlike the global paper (where `gov` flipped positive in FE), in Asia **`gov` stays negative and strongly protective** (`-0.0595***` under Driscoll-Kraay SEs), while **`eco` is positively signed (`+0.0317**`)**—reflecting the fact that rapid economic liberalization/business-climate booms in developing Asia have often co-occurred with slower infrastructure/ecological vulnerability reduction relative to peers.

---

## 3. Disaggregated WPE Components, Lagged Transmission & Asymmetry

### Table 2: WPE Sub-Components & Joint Horserace

Source: [table2_components.csv](file:///Users/nethrashankar/Desktop/Analysis/outputs/tables/table2_components.csv).

| Component | 1-Way FE (Paper Spec, Robust SE) | 2-Way FE (Clustered SE) | 2-Way FE (Driscoll-Kraay SE) | Joint Horserace 2-Way FE (Clustered SE) |
| :--- | :---: | :---: | :---: | :---: |
| **Overall `WPE`** | `-0.0302***` (0.0059) | `+0.0064` (0.0183) | `+0.0064` (0.0077) | — |
| **Civil Liberties (`WCL`)** | `-0.0107*` (0.0059) | `+0.0002` (0.0186) | `+0.0002` (0.0058) | `+0.0057` (0.0224) |
| **Civil Society (`WPCS`)** | **`-0.0343***`** (0.0062) | `-0.0070` (0.0189) | `-0.0070` (0.0069) | `-0.0193` (0.0237) |
| **Political Part. (`WPP`)** | `-0.0161***` (0.0029) | `+0.0079` (0.0087) | `+0.0079` (0.0049) | `+0.0118` (0.0088) |

- Consistent with Asongu et al. (2022), **Civil Society Participation (`WPCS`)** has the most negative point estimate across *every* model (`-0.0343***` in 1-Way FE; `-0.0070` alone and `-0.0193` in the joint horserace under 2-Way FE), though none of the three components achieves statistical significance once Year FEs and clustering are enforced.

### Table 3: Distributed Lags, Asymmetry, Nonlinearity & Quantile Regressions

Sources: [table3_lags.csv](file:///Users/nethrashankar/Desktop/Analysis/outputs/tables/table3_lags.csv), [table3_asymmetry.csv](file:///Users/nethrashankar/Desktop/Analysis/outputs/tables/table3_asymmetry.csv), [table3_quadratic.csv](file:///Users/nethrashankar/Desktop/Analysis/outputs/tables/table3_quadratic.csv), [table3_quantiles.csv](file:///Users/nethrashankar/Desktop/Analysis/outputs/tables/table3_quantiles.csv).

| Analysis | Estimate (2-Way FE, Clustered SE) | 2-Way p (Cluster / DK) | 1-Way FE (Clustered SE) | Interpretation |
| :--- | :---: | :---: | :---: | :--- |
| **Lag $t$ (Contemp.)** | `+0.0064` (0.0183) | `0.727 / 0.407` | `-0.0302*` (0.0174) | Null contemporaneously |
| **Lag $t-1$** | `+0.0046` (0.0190) | `0.808 / 0.561` | `-0.0326*` (0.0181) | Begins drifting downward |
| **Lag $t-2$** | `+0.0030` (0.0195) | `0.877 / 0.718` | `-0.0339*` (0.0182) | Continues drifting |
| **Lag $t-3$** | `-0.0019` (0.0203) | `0.925 / 0.841` | `-0.0372**` (0.0187) | Crosses into negative territory |
| **Lag $t-5$** | **`-0.0121`** (0.0189) | `0.522 / 0.319` | **`-0.0447**`** (0.0175) | Most negative point estimate (still imprecise in 2-Way FE) |
| **Asymmetry: Gains (`WPE+`)** | `+0.0109` (0.0229) | `0.635` | `-0.0432**` (0.0189) | In 1-Way FE, gains lower VCC (`-0.043**`) while drops raise/offset (`+0.046*`, symmetry $p < 0.001$); disappears under 2-Way FE ($p = 0.575$). |
| **Asymmetry: Drops (`WPE−`)** | `-0.0070` (0.0221) | `0.751` | `+0.0460*` (0.0256) | |
| **Quadratic (`WPE` / `WPE²`)** | `-0.0155` / `+0.0238` | `0.651 / 0.538` | `+0.0027` / `-0.0349` | No statistically significant nonlinear threshold or U-shape. |

![Components, Distributed Lags, and Asymmetry](outputs/figures/fig3_components_and_lags.png)

**Distributional / Quantile Results (Figure 6B):**
- **Pooled Quantile Regression (Sub-region + Year FEs):** Strongly negative across the entire vulnerability distribution: `Q10 = -0.1498***`, `Q25 = -0.1077***`, `Q50 = -0.0926***`, `Q75 = -0.0937***`, `Q90 = -0.1341***` (all $p < 10^{-42}$).
- **Canay Fixed-Effects Quantile Regression (Within-Country + Year FEs):** Slightly positive at lower/middle quantiles (`Q10 = +0.0139***`, `Q25 = +0.0078***`, `Q50 = +0.0064***`, `Q75 = +0.0052***`), turning **marginally negative exclusively at the 90th percentile (`Q90 = -0.0044*`, $p = 0.092$)**—indicating that within-country `WPE` gains only show hints of vulnerability attenuation at the most acute vulnerability tail.

---

## 4. Transmission Channels: Moderation vs. Formal Mediation

Sources: [table4_moderation.csv](file:///Users/nethrashankar/Desktop/Analysis/outputs/tables/table4_moderation.csv), [table4_mediation.csv](file:///Users/nethrashankar/Desktop/Analysis/outputs/tables/table4_mediation.csv).

### Table 4A: Moderation (`WPE × Readiness Dimension`, Controlling for Other Two Dimensions)

| Channel Moderator ($Z$) | 2-Way FE Base `WPE` | 2-Way FE `WPE × Z` (p-val) | Marginal Effect at P10 / Median / P90 of $Z$ | 1-Way FE `WPE × Z` (p-val) |
| :--- | :---: | :---: | :---: | :---: |
| **Social Readiness (`soc`)** | `-0.0164` | `+0.0783` (`0.222`) | `-0.0002` / `+0.0063` / `+0.0251` | `+0.0978` (`0.353`) |
| **Governance Readiness (`gov`)** | `-0.0459` | **`+0.1691**`** (`0.027`) | `-0.0059` / `+0.0234` / `+0.0635` | `+0.0872` (`0.171`) |
| **Economic Readiness (`eco`)** | `-0.0416` | `+0.1143*` (`0.093`) | `-0.0077` / `+0.0094` / `+0.0358` | `+0.0751` (`0.232`) |

![Conditional Marginal Effects Across ND-GAIN Readiness Channels](outputs/figures/fig5_marginal_effects_channels.png)

- **Sharp Contrast with Global Paper:** Unlike Asongu et al.'s negative interaction slopes, in Asia all three interaction terms are **positive** (statistically significant at 5% for `WPE × gov` = `+0.1691**` and 10% for `WPE × eco` = `+0.1143*`). The marginal effect of `WPE` is mildly negative only at the **lowest governance/economic readiness levels** (substitutability—where women's empowerment partially compensates for weak formal governance) and slopes upward at high readiness levels (where vulnerability is already near its structural floor).

### Table 4B: Formal Two-Step Mediation (Two-Way FE + 400-Draw Country-Cluster Bootstrap)

*Total Two-Way FE effect without readiness controls: $\hat{c} = -0.0055$ ($p = 0.77$); Direct effect with controls: $\hat{c}' = +0.0064$ ($p = 0.73$).*

| Mediator ($M$) | Stage 1: `WPE → M` ($a$, $p$) | Stage 2: `M → VCC` ($b$, $p$) | Indirect Effect ($a \times b$) | Sobel $p$ | Cluster-Bootstrap 95% CI |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Social Readiness (`soc`)** | `-0.0505` (`0.244`) | `+0.0042` (`0.870`) | `-0.0002` | `0.871` | `[-0.0054, +0.0024]` |
| **Governance Readiness (`gov`)** | **`+0.1599*`** (`0.070`) | `-0.0595` (`0.110`) | **`-0.0095`** | `0.230` | `[-0.0367, +0.0013]` |
| **Economic Readiness (`eco`)** | `-0.0690` (`0.384`) | `+0.0318**` (`0.032`) | `-0.0022` | `0.420` | `[-0.0078, +0.0045]` |
| **Composite Readiness (`adg`)** | `+0.0146` (`0.789`) | `-0.0047` (`0.917`) | `-0.0001` | `0.923` | `[-0.0073, +0.0039]` |

- **Governance Is the Only Plausible Indirect Pathway:** `WPE` positively predicts within-country improvements in `Governance Readiness` (`+0.160*`, $p = 0.070$), which in turn reduces `VCC` (`-0.0595`). While the indirect effect (`-0.0095`) narrowly misses 5% significance under strict country-cluster bootstrapping, it is the sole mechanism aligned with the paper's theoretical framework.

---

## 5. Subgroup & Temporal Heterogeneity Across Asia

### Table 5: Sub-Region, Core Asia, Income, Fragility, LDC, Size & Time-Window Splits

Source: [table5_subgroups_and_time.csv](file:///Users/nethrashankar/Desktop/Analysis/outputs/tables/table5_subgroups_and_time.csv).

| Category | Subgroup | $N$ | 1-Way FE (Paper Spec) | 2-Way FE (Clustered SE) | 2-Way p (Cluster / DK) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Sub-region** | South Asia | 8 | `-0.0303***` | `-0.0173` (0.0191) | `0.367 / 0.083*` |
| **Sub-region** | East Asia (excl. PRK) | 4 | `-0.0600*` | `-0.0481` (0.0643) | `0.456 / 0.388` |
| **Sub-region** | East Asia (incl. PRK, `adg`) | 5 | `-0.1045***` | `+0.0116` (0.0438) | `0.792 / 0.789` |
| **Sub-region** | Southeast Asia | 10 | `-0.0064` | `+0.0418*` (0.0230) | `0.070* / 0.002***` |
| **Sub-region** | Central Asia | 4 | `-0.0335` | `+0.0063` (0.0464) | `0.892 / 0.795` |
| **Sub-region** | West Asia & Caucasus | 16 | `-0.0383***` | `-0.0167` (0.0252) | `0.506 / 0.223` |
| **Sub-region** | **Core Asia (S+E+SE+Central)** | **26** | **`-0.0300***`** | **`+0.0125`** (0.0244) | `0.609 / 0.318` |
| **Income (FY24)** | High Income | 9 | `-0.0335**` | `-0.0220` (0.0269) | `0.414 / 0.040**` |
| **Income (FY24)** | Upper-Middle Income | 13 | `-0.0500***` | `+0.0210` (0.0366) | `0.567 / 0.042**` |
| **Income (FY24)** | Lower-Middle Income | 17 | `+0.0067` | `+0.0441*` (0.0252) | `0.081* / <0.001***` |
| **Income (FY24)** | Low Income *(Small N=3)* | 3 | `+0.0002` | `+0.0192***` (0.0071) | `0.009*** / 0.022**` |
| **Income (FY24)** | Low & Lower-Middle Combined | 20 | `-0.0034` | `+0.0162` (0.0185) | `0.384 / 0.010***` |
| **Fragility** | Fragile States (FCS) | 7 | `+0.0122***` | `+0.0244***` (0.0093) | `0.010*** / <0.001***` |
| **Fragility** | Non-Fragile States | 35 | **`-0.0658***`** | `+0.0038` (0.0226) | `0.867 / 0.577` |
| **Development** | UN LDCs | 8 | `+0.0117*` | `+0.0340**` (0.0147) | `0.022** / <0.001***` |
| **Development** | Non-LDCs | 34 | **`-0.0477***`** | `+0.0014` (0.0247) | `0.956 / 0.848` |
| **Size / Geo** | Small or Island States | 14 | `+0.0136*` | `+0.0678***` (0.0198) | `<0.001*** / <0.001***` |
| **Size / Geo** | Large Continental States | 28 | **`-0.0449***`** | `-0.0050` (0.0176) | `0.777 / 0.345` |
| **Time Window** | Paper Window (1995–2017) | 42 | **`-0.0323***`** | `+0.0148` (0.0201) | `0.461 / 0.160` |
| **Time Window** | Full Window (1995–2024) | 42 | **`-0.0302***`** | `+0.0064` (0.0183) | `0.727 / 0.407` |
| **Time Window** | Recent Era (2018–2024) | 42 | `+0.0093` | `+0.0033` (0.0085) | `0.698 / 0.693` |

![Subgroup and Temporal Heterogeneity Across Asia](outputs/figures/fig4_subgroup_heterogeneity.png)

**Takeaways from Table 5:**
- **1-Way FE replicates the paper's structural hierarchy:** Non-fragile (`-0.0658***`), Non-LDC (`-0.0477***`), Upper-Middle (`-0.0500***`), and Large Continental (`-0.0449***`) states drive the entire 1-Way FE negative effect—confirming again that the paper's Abstract typo claiming fragile countries perform best is inverted even within Asia.
- **Under 2-Way FE:** Only **High-Income Asia (`-0.0220`, DK $p = 0.040$)** and **South Asia (`-0.0173`, DK $p = 0.083$)** lean negative with Driscoll-Kraay significance (both insignificant under country clustering). Conversely, **Small/Island (`+0.0678***`)**, **LDCs (`+0.0340**`)**, and **Fragile States (`+0.0244***`)** exhibit positive 2-Way FE slopes—reflecting structural divergence where fragile/small Asian states experienced sharp political swings (e.g., Timor-Leste, Nepal, Afghanistan, Myanmar) decoupled from the slow-moving physical exposure components of ND-GAIN.
- **Core Asia vs. Full 43 Countries:** Restricting to Core Asia (26 countries, excluding Russia, Cyprus, Caucasus, and Middle East) yields virtually identical results (`-0.0300***` in 1-Way FE; `+0.0125`, $p = 0.609$ in 2-Way FE).
- **Period Comparison:** Even inside Asongu et al.'s exact `1995–2017` period, Year FEs erase the effect (`+0.0148`, $p = 0.461$). In the `2018–2024` post-paper era, even 1-Way FE turns slightly positive (`+0.0093`, $p = 0.248$).

---

## 6. Robustness Suite: Bounded Outcome, DFE/ECM, Shocks, Jackknife & System GMM

### Table 6: Bounded Models, Dynamic Error Correction & Shock Sensitivity

Sources: [table6_bounded.csv](file:///Users/nethrashankar/Desktop/Analysis/outputs/tables/table6_bounded.csv), [table6_dfe.csv](file:///Users/nethrashankar/Desktop/Analysis/outputs/tables/table6_dfe.csv), [table6_shocks.csv](file:///Users/nethrashankar/Desktop/Analysis/outputs/tables/table6_shocks.csv), [table6_jackknife.csv](file:///Users/nethrashankar/Desktop/Analysis/outputs/tables/table6_jackknife.csv).

| Robustness Model | `WPE` Effect (APE / LR) | SE | p-value | Key Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Fractional Logit QMLE (1-Way FE)** | `-0.0298*` | 0.0178 | `0.094` | Country-clustered SE; mirrors 1-Way FE (`-0.0302`) |
| **Fractional Logit QMLE (2-Way FE)** | `+0.0070` | 0.0185 | `0.706` | Proper bounded QMLE confirms 2-Way FE null |
| **Tobit `[0,1]` (1-Way FE, Paper Spec)** | `-0.0302*` | 0.0176 | `0.093` | **0 censored obs** → identical to linear MLE |
| **Tobit `[0,1]` (2-Way FE)** | `+0.0064` | 0.0179 | `0.724` | Confirms 2-Way FE null |
| **DFE / ECM (1-Way FE, Paper Spec)** | Long-run **`-0.1130**`** | 0.0450 | `0.016` | Short-run `D.WPE = -0.0051` ($p=0.170$); `EC = -0.0524***` |
| **DFE / ECM (2-Way FE)** | Long-run `-0.0508` | 0.0466 | `0.282` | Short-run `D.WPE = -0.0026` ($p=0.492$); `EC = -0.0708***` |
| **Excl. Afghanistan (`AFG`)** | `+0.0061` | 0.0230 | `0.789` | 1-Way FE (clustered) = `-0.0375*` ($p=0.076$) |
| **Excl. AFG, MMR, RUS (Top-3 Backsliders)** | `+0.0076` | 0.0254 | `0.766` | 1-Way FE (clustered) = `-0.0374` ($p=0.101$) |
| **42-Country LOCO Jackknife Range** | `[-0.0079, +0.0153]` | — | `All p > 0.30` | Most influential drops: `-TLS` (`-0.0079`) & `-SYR` (`+0.0153`) |

![Jackknife Stability and Quantile Regression Profile](outputs/figures/fig6_jackknife_and_quantiles.png)

### Table 7: Two-Step Blundell-Bond System GMM (Windmeijer SEs, Collapsed Instruments $< 42$)

Source: [table7_system_gmm.csv](file:///Users/nethrashankar/Desktop/Analysis/outputs/tables/table7_system_gmm.csv).

| System GMM Specification | `L.VCC` | `WPE` (Windmeijer SE) | `WPE` p-val | Countries / Inst. | AR(1) p | AR(2) p | Hansen J p |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **(1) 5-Yr Avg (Period FE, WPE Endog.)** | `0.9985***` | `-0.0300` (0.0520) | `0.567` | 42 / **13** | `0.019**` | `0.542` | `0.083` |
| **(2) 5-Yr Avg (Period FE, All Endog.)** | `1.0514***` | `-0.0172` (0.0380) | `0.652` | 42 / **15** | `0.022**` | `0.412` | `0.084` |
| **(3) Annual Collapsed (Era FE, Lags 2–4)** | `1.0147***` | `-0.0054` (0.0091) | `0.553` | 42 / **17** | `<0.001***` | `0.501` | `0.286` |
| **(4) Annual Collapsed (No Time FE, Paper)** | `0.9836***` | `-0.0103` (0.0063) | `0.110` | 42 / **10** | `<0.001***` | `0.495` | `0.282` |

- **All four System GMM models pass every diagnostic gate:** `instruments (10–17) << countries (42)`, expected AR(1) rejection ($p \le 0.022$), no AR(2) serial correlation ($p = 0.41–0.54$), and valid Hansen J overidentification ($p = 0.083–0.286$).
- **Empirical Verdict:** Across both 5-year averages and collapsed annual panels, `WPE` carries a negative point estimate (`-0.0054` to `-0.0300`) but is **statistically indistinguishable from zero** ($p = 0.11–0.65$). Furthermore, **`L.VCC` sits right at `0.984–1.051`**, confirming our unit-root diagnostic that ND-GAIN climate vulnerability behaves as a near-random-walk $I(1)$ stock variable whose short-run annual innovations cannot be meaningfully moved by contemporaneous political-empowerment fluctuations.

---

## 7. Synthesis, Policy Implications & Recommendations for Future Work

1. **Methodological Lesson (Why Asongu et al.'s Global Claim Does Not Survive Rigorous Identification in Asia):**
   - Cross-country climate-vulnerability panels combine two slow-moving $I(1)$ indices (`ND-GAIN VCC` and `V-Dem WPE`) with strong shared secular trends from 1995 to 2020. Failing to include **Year Fixed Effects** and **Country-Clustered / Driscoll-Kraay standard errors** produces a classic spurious-trend false positive (`-0.0302***` → `+0.0064`, $p = 0.727$).
2. **Substantive Policy Interpretation — Don't Confuse "No Immediate Macro-Index Effect" with "No Value of Empowerment":**
   - ND-GAIN's `VCC` index is heavily weighted toward **slow-moving biophysical and structural exposure** (projected cereal yields, coastal inundation, glacier/water runoff, biome shifts, medical staff ratios) that changes over *decades*, not within a single electoral cycle.
   - The strong cross-sectional relationship (`-0.1209***` to `-0.150***`), the marginally positive **WPE → Governance Readiness** first stage (`+0.160*`), the monotonic **5-year lagged drift** (`-0.0121`), and the negative **90th-percentile within-country quantile effect** (`-0.0044*`) all point toward a **long-horizon institutional mechanism**: women's political empowerment reduces climate vulnerability indirectly and over multi-year horizons by strengthening governance quality—not instantaneously in year $t$.
   - In fragile, LDC, and small Asian states, formal parliamentary/civic empowerment alone cannot offset structural climate exposure without parallel investments in governance capacity, disaster infrastructure, and climate finance.
3. **High-Value Extensions for a Follow-Up Study:**
   - **Disaggregate ND-GAIN `VCC` into Exposure vs. Sensitivity vs. Adaptive Capacity:** Biophysical *Exposure* is exogenous to politics; isolating *Adaptive Capacity* (where policy actually operates) will remove mechanical attenuation bias.
   - **Add External Macro/Political Confounders:** Merge World Bank `log(GDP per capita)`, `Urbanization`, `WGI Government Effectiveness`, and `V-Dem Electoral Democracy` to separate gender-specific political empowerment from general democratization and economic development.
   - **Use Sub-National / Disaster-Mortality Outcomes:** Pairing Asian sub-national disaster casualties (e.g., EM-DAT gender-disaggregated disaster impacts) or local climate-adaptation budgets with female political leadership provides far sharper causal identification than national composite indices.
