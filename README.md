# Data Analytics: Two Policy Topics on Real Government Data

| # | Topic |
|---|-------|
| 1 | Manufacturing Linked Incentive (MLI) scheme for the domestic production of firearms |
| 2 | Large pendency of court cases relating to crime against women and children: systemic gaps and delays in justice delivery |

Every dataset is **real, public Government of India data** from the Open Government Data Platform ([data.gov.in](https://data.gov.in)): NCRB *Crime in India* tables and Rajya Sabha answers. Every random step uses one fixed seed (`SEED` in `src/common.py`), so results are reproducible.

## Run it

```bash
pip install -r requirements.txt
python src/topic1_firearms_mli.py      # Topic 1 -> outputs/topic1/
python src/topic2_court_pendency.py    # Topic 2  -> outputs/topic2/
```

## Repository layout

```
data/raw/topic1_firearms/     6 source CSVs (unaltered downloads)
data/raw/topic2_pendency/     6 source CSVs (unaltered downloads)
data/processed/               integrated master tables, OLAP cube (long format), semi-structured JSON
src/common.py                 seed, entity resolution (State/UT names, regions), Tufte theme,
                              Haar DWT (hand-written), entropy discretiser, outlier helpers
src/topic1_firearms_mli.py    Topic 1 end-to-end pipeline
src/topic2_court_pendency.py  Topic 2 end-to-end pipeline
outputs/topic*/figures/       300-dpi charts and the executive dashboards
outputs/topic*/console_output.txt   full console log
outputs/topic*/veracity_audit.json  data-quality checks
outputs/topic*/results.json          key result tables
```

## Course techniques covered (both topics)

| Area | Techniques |
|------|-----------|
| Lifecycle & exploration | problem formulation, hypotheses H1–H5, universe/sample, CSV + semi-structured JSON (`json_normalize`), veracity audit |
| Pre-processing | mean / median / k-NN / regression imputation (masking experiment with RMSE), Z-score & Tukey IQR outliers, binning smoothing, multi-source schema integration, entity & conflict resolution, Pearson r & χ² redundancy, leakage-free `sklearn.Pipeline` (contrasted with two leaky designs) |
| Reduction & transformation | PCA, Haar wavelets, parametric (log-linear) regression, k-Means prototypes, stratified sampling, robust (median/IQR) normalisation, entropy-based supervised discretisation, OLAP roll-up / drill-down / slice / dice / pivot |
| Visualisation | histogram, ECDF, box, violin, stratification, correlation heatmap, one-way ANOVA (+ Levene, Kruskal-Wallis), multi-panel executive dashboard following Tufte's principles |

## Data sources

| File | Source |
|------|--------|
| `arms_seizures_2021/2022/2023_NCRB_20B1.csv` | NCRB Crime in India, Table 20B.1 – State/UT-wise seizures under the Arms Act |
| `arms_act_cases_2019_RS253.csv` | Rajya Sabha Session 253 – Arms Act cases registered/charge-sheeted/convicted, 2019 |
| `defence_production_value_2017_22_RS259.csv` | Rajya Sabha Session 259 – value of defence production, 2017-18 to 2021-22 |
| `defence_fdi_approvals_2014_15_RS234.csv` | Rajya Sabha Session 234 – FDI approvals in the defence sector |
| `ncrb_caw_conviction_pendency_2016_2020.csv` | Rajya Sabha Session 256 – conviction rate & court pendency %, crime against women |
| `cac_court_disposal_state_2022_NCRB_4A6.csv` | NCRB Table 4A.6 – State/UT-wise court disposal, crime against children, 2022 |
| `cac_court_disposal_crimehead_2022_NCRB_4A5.csv` | NCRB Table 4A.5 – crime-head-wise court disposal, crime against children, 2022 |
| `ipc_pending_trial_age_2020_NCRB_18A7.csv` | NCRB Table 18A.7 – period of cases pending trial under IPC, 2020 |
| `ftsc_disposal_rate_oct2023_RS262.csv` | Rajya Sabha Session 262 – FTSC rate of disposal, Oct 2023 |
| `ftsc_pendency_conviction_trialtime_2025_RS270.csv` | Rajya Sabha Session 270 – FTSC pendency, conviction rate, average trial time |

**Limitation (Topic 1):** no public dataset reports the output or capacity of individual firearms manufacturers. The analysis therefore uses official proxies: illicit supply (unlicensed seizures), enforcement capacity, the defence-production base, and FDI approvals.
