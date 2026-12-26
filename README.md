# Women's Political Empowerment and Climate Change Vulnerability in Asia (1995–2024)

Replication and econometric re-evaluation of Asongu, Omang, & Guttemberg (2022) (*"Women political empowerment and vulnerability to climate change: evidence from 169 countries"*) across 43 Asian countries from 1995 to 2024.

## Repository Structure

```text
.
├── Asian_Countries_Standardized_Master_1995_2024.csv   # Standardized 43-country panel dataset (1995–2024)
├── Asia_Reference_Paper_Replication_1995_2024.ipynb    # Direct replication notebook
├── Asia_WPE_VCC_Analysis_1995_2024.ipynb               # Extended econometric analysis notebook
├── Asia_WPE_VCC_Analysis_Report.md                     # Full empirical report
├── run_analysis.py                                     # End-to-end reproducible analysis runner
├── requirements.txt                                    # Python dependencies
├── src/
│   ├── data_prep.py                                    # Dataset loading & country metadata
│   ├── panel_models.py                                 # Diagnostics, FE/RE, lags, quantiles
│   ├── channels_and_robustness.py                      # Mediation, moderation, Tobit, Fractional Logit, jackknife
│   ├── system_gmm.py                                   # Two-step System GMM with Windmeijer SEs
│   └── plots.py                                        # Publication figures
├── tests/
│   └── test_system_gmm.py                              # Synthetic Monte Carlo validation tests
└── outputs/
    ├── tables/                                         # Generated CSV regression & diagnostic tables
    └── figures/                                        # Generated PNG figures
```

## Setup

Requires Python 3.9+.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

### Run the full reproducible pipeline

Regenerates all tables in `outputs/tables/` and figures in `outputs/figures/`:

```bash
python run_analysis.py
```

### Run validation tests

Runs synthetic Monte Carlo validation for Two-Step System GMM, Fractional Logit, and Tobit estimators:

```bash
python tests/test_system_gmm.py
```

### Launch notebooks

```bash
jupyter notebook
```
