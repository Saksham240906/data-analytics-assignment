"""
TOPIC 1 - Manufacturing Linked Incentive (MLI) Scheme for the Domestic Production of Firearms:
          an evidence base for a responsible, traceable domestic manufacturing framework.

Data   : real, public data from data.gov.in - NCRB Table 20B.1 (Arms Act seizures 2021-23) and Rajya Sabha
         answers (Arms Act cases 2019; value of defence production; defence FDI approvals).
Note   : no public dataset reports firm-level small-arms production, so official PROXIES are used:
         illicit supply (unlicensed seizures), enforcement capacity, industrial base, technology transfer.
Run    : python src/topic1_firearms_mli.py        (outputs -> outputs/topic1/)
"""
import os, re, sys, json, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.decomposition import PCA
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *          # noqa: F401,F403  (seed, theme, entity resolution, shared helpers)

warnings.filterwarnings("ignore")
OUT, SRC = os.path.join(OUTPUTS, "topic1"), os.path.join(RAW, "topic1_firearms")
FIG = os.path.join(OUT, "figures"); os.makedirs(FIG, exist_ok=True); os.makedirs(PROCESSED, exist_ok=True)
sys.stdout = Tee(os.path.join(OUT, "console_output.txt"))
tufte_style()
NOTE = "Source: NCRB Crime in India (Table 20B.1); Rajya Sabha answers (MHA, MoD) via data.gov.in."
fig_path = lambda name: os.path.join(FIG, name)
JK = "Jammu and Kashmir (incl. Ladakh)"; REGION[JK] = "North"

# ======================================================================================
section("0. PROBLEM FORMULATION, HYPOTHESES, UNIVERSE & SAMPLE")
print("""Problem : what does official data say about the case for, and design of, an MLI framework for responsible
          domestic firearms manufacturing - illicit supply, enforcement, industrial base, technology transfer?
H1: unlicensed arms > 90% of arms seized.          H2: illicit-arms seizure intensity differs by region.
H3: 2019 Arms Act cases correlate with 2023 unlicensed seizures.   H4: seizures unchanged 2021-2023.
H5: licence status of seized arms independent of source (NE insurgents vs others).
Universe: all States/UTs; sample = 35 harmonised units (J&K+Ladakh, DNH+DD combined); State-year panel 2021-23.""")

# ======================================================================================
section("1. DATA ACQUISITION & EXPLORATION (CSV + free text -> JSON)")
MEAS = ["ne_lic_arms", "ne_lic_ammo", "ne_unl_arms", "ne_unl_ammo", "oth_lic_arms", "oth_lic_ammo",
        "oth_unl_arms", "oth_unl_ammo", "tot_arms", "tot_ammo"]
seiz_raw = {}
for yr in (2021, 2022, 2023):
    df = pd.read_csv(os.path.join(SRC, f"arms_seizures_{yr}_NCRB_20B1.csv"))
    print(f"--- seizures {yr}: {df.shape}; header style: {df.columns[2][-22:]!r}")
    seiz_raw[yr] = df.set_axis(["sl", "unit"] + MEAS, axis=1).assign(year=yr)   # 3 header styles -> 1 schema
cases = pd.read_csv(os.path.join(SRC, "arms_act_cases_2019_RS253.csv")).set_axis(["sl", "unit", "CR", "CCS", "CON", "PAR", "PCS", "PCV"], axis=1)
prod = pd.read_csv(os.path.join(SRC, "defence_production_value_2017_22_RS259.csv"))
fdi = pd.read_csv(os.path.join(SRC, "defence_fdi_approvals_2014_15_RS234.csv"))
print("--- Arms Act cases 2019:", cases.shape, "\n", cases.head(3).to_string())
print("--- defence production:\n", prod.to_string(index=False))
print("--- FDI approvals (free text):\n", fdi.to_string(max_colwidth=34))


def parse_fdi(r):
    """Free-text Parliament record -> nested JSON (regular expressions)."""
    date = re.search(r"(\d{1,2}\.\d{1,2}\.\d{4})", r["NAME OF THE INDIAN COMPANY"])
    prop, partner = str(r["PROPOSED FOREIGN INVESTMENT"]), str(r["NAME OF THE JV COMPANY"])
    amt = re.search(r"Rs\.?\s*([\d.]+)\s*Crore", str(r["AMOUNT INVOLVED"]))
    country = re.search(r"(Canada|Mauritius|Netherlands|France|USA|UK|Israel|Russia)", partner)
    return {"company": re.sub(r",?\s*[Dd]ated.*", "", r["NAME OF THE INDIAN COMPANY"]).replace("M/s.", "").replace("M/s", "").strip(" ,"),
            "approval_date": pd.to_datetime(date.group(1), dayfirst=True).date().isoformat() if date else None,
            "partner": {"name": partner.replace("M/s.", "").replace("M/s", "").strip(" .,"),
                        "country": country.group(1) if country else "Not stated (NRI/FII)"},
            "investment": {"route": "FDI" if "FDI" in prop else ("NRI/FII" if ("NRI" in prop or "FII" in prop) else "Equity issue"),
                           "stake_pct_mentioned": [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)%", prop)],
                           "amount_crore": float(amt.group(1)) if amt else None}}


jpath = os.path.join(PROCESSED, "topic1_fdi_semistructured.json")
write_json([parse_fdi(r) for _, r in fdi.iterrows() if "TOTAL" not in str(r["S. NO."])], jpath)
fdi_flat = pd.json_normalize(json.load(open(jpath)))
print("parsed & flattened FDI JSON:\n", fdi_flat.drop(columns="partner.name").to_string(max_colwidth=26))
keep("fdi", fdi_flat.set_index("company"))

# ======================================================================================
section("2. VERACITY AUDIT")
audit = []
def check(name, ok, detail=""):
    audit.append({"check": name, "result": "PASS" if ok else "FLAG", "detail": detail})
    print(f"  [{'PASS' if ok else 'FLAG'}] {name} {detail}")

for yr, df in seiz_raw.items():
    u, ai = drop_total_rows(df, "sl"), df[df.sl.astype(str).str.contains("All India")].iloc[0]
    parts_ok = (u[MEAS[0:8:2]].sum(axis=1) == u.tot_arms).all() and (u[MEAS[1:8:2]].sum(axis=1) == u.tot_ammo).all()
    check(f"{yr}: arms & ammunition components add to totals", parts_ok)
    check(f"{yr}: State/UT rows add to All-India total arms", u.tot_arms.sum() == ai.tot_arms, f"({int(ai.tot_arms):,})")
    dup = u[u.sl.duplicated(keep=False)]
    check(f"{yr}: serial numbers unique", dup.empty, "" if dup.empty else
          f"-> Sl. No. {dup.sl.iloc[0]!r} used for {dup.unit.tolist()} (source typo; rows keyed by name)")
cu = drop_total_rows(cases, "sl")
over = cu[cu.CCS > cu.CR].unit.tolist()
check("2019: charge-sheeted <= registered", not over, f"-> {over}: charge-sheets include earlier-year cases (rate capped at 100%)")
check("2019: rows add to All-India cases", cu.CR.sum() == cases[cases.sl.astype(str).str.contains("All-India")].CR.iloc[0])
check("FDI: parsed amounts reproduce published total (Rs 96.1 crore)", abs(fdi_flat["investment.amount_crore"].sum() - 96.1) < .01)
write_json(audit, os.path.join(OUT, "veracity_audit.json")); keep("audit", pd.DataFrame(audit))

# ======================================================================================
section("3a. ENTITY / CONFLICT RESOLUTION & MULTI-SOURCE INTEGRATION")
harm = lambda n: JK if canon_state(n) in ("Jammu and Kashmir", "Ladakh") else canon_state(n)
seiz = pd.concat([drop_total_rows(df, "sl").assign(state=lambda t: t.unit.map(harm)).groupby(["state", "year"], as_index=False)[MEAS].sum()
                  for df in seiz_raw.values()], ignore_index=True)
cu["state"] = cu.unit.map(harm)
print("2019 lists 'Dadra & Nagar Haveli' and 'Daman & Diu' separately -> summed;"
      " 2019 J&K includes Ladakh -> J&K and Ladakh combined in every year (coarser common geography).")
cases_h = cu.groupby("state")[["CR", "CCS", "CON", "PAR", "PCS", "PCV"]].sum()
print(f"units: seizures {seiz.state.nunique()}, cases {len(cases_h)}; unmatched: {sorted(set(seiz.state) ^ set(cases_h.index))}")
seiz = seiz.assign(unl_arms=seiz.ne_unl_arms + seiz.oth_unl_arms, lic_arms=seiz.ne_lic_arms + seiz.oth_lic_arms,
                   ne_arms=seiz.ne_lic_arms + seiz.ne_unl_arms)
w = seiz.pivot(index="state", columns="year")
share = lambda a, b: w[(a, b[1])] / w[(b[0], b[1])].replace(0, np.nan) * 100
master = pd.DataFrame({f"unl_arms_{y}": w[("unl_arms", y)] for y in (2021, 2022, 2023)})
master = master.assign(illicit_share_2023=share("unl_arms", ("tot_arms", 2023)), ne_share_2023=share("ne_arms", ("tot_arms", 2023)),
                       ne_share_2021=share("ne_arms", ("tot_arms", 2021)),
                       ammo_per_arm_2021=w[("tot_ammo", 2021)] / w[("tot_arms", 2021)].replace(0, np.nan),
                       growth_21_23=np.log1p(w[("unl_arms", 2023)]) - np.log1p(w[("unl_arms", 2021)]),
                       arms_cases_2019=cases_h.CR, chargesheet_rate_2019=(cases_h.CCS / cases_h.CR.replace(0, np.nan) * 100).clip(upper=100),
                       conviction_proxy_2019=cases_h.CON / cases_h.CCS.replace(0, np.nan) * 100, persons_arrested_2019=cases_h.PAR)
master["region"] = master.index.map(REGION)
print(f"integrated master: {master.shape}; missing cells:\n{master.isna().sum()[lambda s: s > 0].to_string()}")

# ======================================================================================
section("3b. MISSING VALUES - Mean, Median, k-NN, Regression (masking experiment, log scale)")
imp_res, _ = masking_experiment(np.log1p(master[["unl_arms_2021", "unl_arms_2022", "unl_arms_2023", "arms_cases_2019"]]).values)
GAP = ["conviction_proxy_2019", "chargesheet_rate_2019", "arms_cases_2019", "unl_arms_2021", "ne_share_2021"]
Xg = master[GAP].assign(arms_cases_2019=np.log1p(master.arms_cases_2019), unl_arms_2021=np.log1p(master.unl_arms_2021))
gaps = master.index[master.conviction_proxy_2019.isna()]
fills = pd.DataFrame({n: pd.DataFrame(i.fit_transform(Xg), index=Xg.index, columns=GAP).loc[gaps, GAP[0]]
                      for n, i in [("mean", SimpleImputer()), ("median", SimpleImputer(strategy="median")), ("k-NN", KNNImputer(n_neighbors=5))]}).round(1)
print("genuine gaps in the conviction proxy (imputed inside models only):\n", fills.to_string())
plot_imputation(imp_res, "RMSE on hidden cells (log units) - lower is better", "Imputation accuracy on seizure / case counts",
                fig_path("t1_01_imputation_comparison.png"), NOTE)
keep("imputation", imp_res.set_index("method")); keep("gap_fills", fills)

section("3c. OUTLIERS - Z-score and Tukey fences, raw vs log scale")
out_tab = outlier_table({f"{lab} ({sc})": (np.log1p(master[c]) if sc == "log" else master[c])
                         for c, lab in [("unl_arms_2023", "Unlicensed arms 2023"), ("arms_cases_2019", "Arms Act cases 2019"),
                                        ("conviction_proxy_2019", "Conviction proxy % 2019")] for sc in ("raw", "log")})
print("Raw-scale outliers vanish on the log scale -> scale effects of large States, kept.")
fig, axes = plt.subplots(1, 2, figsize=(10.5, 2.8))
outlier_strip(axes[0], master.unl_arms_2023, "Unlicensed arms seized 2023 - raw count", "raw count")
outlier_strip(axes[1], np.log1p(master.unl_arms_2023), "Unlicensed arms seized 2023 - log(1 + count)", "log(1 + count)")
savefig(fig, fig_path("t1_02_outliers.png"), NOTE); keep("outliers", out_tab.set_index("variable"))

section("3d. NOISE SMOOTHING BY BINNING (ammunition per seized arm, 2021)")
s = master.ammo_per_arm_2021.dropna().sort_values(); b = pd.qcut(s, 4, labels=["Q1", "Q2", "Q3", "Q4"])
smooth = pd.DataFrame({"bin": b, "raw": s.round(2), "by_bin_mean": s.groupby(b).transform("mean").round(2),
                       "by_bin_median": s.groupby(b).transform("median").round(2)})
print(smooth.to_string()); keep("binning", smooth.groupby("bin").agg(n=("raw", "size"), low=("raw", "min"), high=("raw", "max"),
                                                                     mean=("by_bin_mean", "first"), median=("by_bin_median", "first")))

section("3e. REDUNDANCY - Pearson r and chi-square")
NUM = ["unl_arms_2021", "unl_arms_2022", "unl_arms_2023", "arms_cases_2019", "persons_arrested_2019", "chargesheet_rate_2019",
       "conviction_proxy_2019", "illicit_share_2023", "ne_share_2023", "ammo_per_arm_2021", "growth_21_23"]
L = master[NUM].copy(); L[NUM[:5]] = np.log1p(L[NUM[:5]])
corr, pairs = redundancy(L)
print("-> cases vs persons arrested r = 0.99 (keep cases); yearly seizures collinear (2021 is enough as a model input).")
corr_heatmap(corr, "Pearson correlation (counts log-transformed; |r| >= 0.4 labelled)", fig_path("t1_03_correlation_heatmap.png"), NOTE)
nat = seiz.groupby("year")[MEAS].sum()
ct = pd.DataFrame({"Licensed": [nat.loc[2023, "ne_lic_arms"], nat.loc[2023, "oth_lic_arms"]],
                   "Unlicensed": [nat.loc[2023, "ne_unl_arms"], nat.loc[2023, "oth_unl_arms"]]}, index=["NE insurgents", "Others"])
print(ct.to_string()); h5 = chi_square(ct, "H5 source x licence status (2023)")
keep("pairs", pairs.head(8).reset_index(drop=True)); keep("ct_h5", ct)

section("3f. LEAKAGE-FREE PIPELINE - 2019/2021 information -> 2023 hot-spots (temporal hold-out)")
master["high_illicit_2023"] = (master.unl_arms_2023 > master.unl_arms_2023.median()).astype(int)
FEATS = ["arms_cases_2019", "chargesheet_rate_2019", "conviction_proxy_2019", "unl_arms_2021", "ne_share_2021", "ammo_per_arm_2021"]
X = master[FEATS].assign(arms_cases_2019=np.log1p(master.arms_cases_2019), unl_arms_2021=np.log1p(master.unl_arms_2021))
y = master.high_illicit_2023.values
print(f"target: unlicensed arms 2023 > median ({master.unl_arms_2023.median():.0f}); classes {np.bincount(y)}")
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=SEED)
pipe = Pipeline([("impute", KNNImputer(n_neighbors=5)), ("scale", RobustScaler()), ("clf", LogisticRegression(C=0.5, max_iter=2000))])
leak = leakage_comparison(X, y, pipe, X.assign(unl_arms_2023_log=np.log1p(master.unl_arms_2023)), cv, extra=[
    ("Leakage-free Pipeline - decision tree (depth 2)", Pipeline([("impute", KNNImputer(n_neighbors=5)),
                                                                  ("clf", DecisionTreeClassifier(max_depth=2, random_state=SEED))]), X),
    ("Baseline: 2021 seizures only", Pipeline([("s", RobustScaler()), ("c", LogisticRegression(max_iter=2000))]), X[["unl_arms_2021"]])])
print("-> 2021 seizures alone almost determine 2023: hot-spots are persistent, so leakage adds little here.")
keep("leakage", leak.set_index("setup"))

# ======================================================================================
section("4a. OUTLIER-ROBUST NORMALISATION")
x = master.unl_arms_2023
cmp_ = pd.DataFrame({"raw": x, "z_score": StandardScaler().fit_transform(x.to_frame()).ravel(),
                     "robust": RobustScaler().fit_transform(x.to_frame()).ravel(),
                     "robust_on_log": RobustScaler().fit_transform(np.log1p(x).to_frame()).ravel()}).sort_values("raw").round(2)
print(f"mean {x.mean():,.0f}, SD {x.std(ddof=0):,.0f} | median {x.median():,.0f}, IQR {x.quantile(.75) - x.quantile(.25):,.0f}")
print(cmp_.iloc[[0, 8, 17, 26, 32, 33, 34]].to_string()); keep("scaling", cmp_.iloc[[0, 8, 17, 26, 32, 33, 34]])

section("4b. PCA -> Illicit Supply Pressure Index")
PF = ["unl_arms_2023", "arms_cases_2019", "chargesheet_rate_2019", "conviction_proxy_2019", "illicit_share_2023",
      "ne_share_2023", "ammo_per_arm_2021", "growth_21_23"]
Xp = master[PF].copy(); Xp[["unl_arms_2023", "arms_cases_2019", "ammo_per_arm_2021"]] = np.log1p(Xp[["unl_arms_2023", "arms_cases_2019", "ammo_per_arm_2021"]])
Z = StandardScaler().fit_transform(RobustScaler().fit_transform(KNNImputer(n_neighbors=5).fit_transform(Xp)))
pca = PCA(random_state=SEED).fit(Z)
ev = pd.Series(pca.explained_variance_ratio_, index=[f"PC{i+1}" for i in range(len(PF))])
load = pd.DataFrame(pca.components_[:2].T, index=PF, columns=["PC1", "PC2"])
sc_ = pca.transform(Z)[:, :2]
master["illicit_pressure_index"] = sc_[:, 0] * np.sign(load.loc["unl_arms_2023", "PC1"])
print("explained variance %:", (ev * 100).round(1).to_dict(), f"-> {int(np.searchsorted(ev.cumsum(), .9) + 1)} PCs keep 90%")
print(load.round(2).to_string(), "\nIllicit Supply Pressure Index, top 8:\n", master.illicit_pressure_index.nlargest(8).round(2).to_string())
pca_figure(ev, sc_, load, master.index, master.region.values, fig_path("t1_04_pca.png"), NOTE)
keep("pca_ev", ev); keep("pca_load", load); keep("pressure_index", master.illicit_pressure_index.nlargest(8).round(2))

section("4c. HAAR WAVELETS - each State's 8-component seizure profile (2^3, no padding)")
prof = np.log1p(seiz[seiz.year == 2023].set_index("state")[MEAS[:8]])
haar_tab, rec = haar_compress(prof, keeps=(1, 2, 3, 4, 8), store=3)
fig, axes = plt.subplots(1, 3, figsize=(10.5, 2.9), sharey=True)
XL = ["NE lic\narms", "NE lic\nammo", "NE unl\narms", "NE unl\nammo", "Oth lic\narms", "Oth lic\nammo", "Oth unl\narms", "Oth unl\nammo"]
for ax, st in zip(axes, ["Uttar Pradesh", "Manipur", JK]):
    ax.plot(range(8), prof.loc[st], color=PALETTE[0], marker="o", ms=4, label="original")
    ax.plot(range(8), rec[st], color=PALETTE[1], ls="--", marker="s", ms=3, label="Haar, 3 of 8 coefficients")
    ax.set_xticks(range(8), XL, fontsize=6); ax.set_title(st.replace(" (incl. Ladakh)", " + Ladakh"), fontsize=9)
axes[0].set_ylabel("log(1 + count)")
fig.subplots_adjust(top=0.78, bottom=0.2); fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncol=2, fontsize=7.5)
savefig(fig, fig_path("t1_05_haar_wavelet.png"), NOTE); keep("haar", haar_tab.set_index("coefficients_kept"))

section("4d. NUMEROSITY - parametric regression")
pv = prod.set_index("Year").T.reset_index().set_axis(["fy", "value_cr"], axis=1).astype({"value_cr": float}).assign(t=range(5))
lr = LinearRegression().fit(pv[["t"]], np.log(pv.value_cr)); r2 = lr.score(pv[["t"]], np.log(pv.value_cr))
cagr = (pv.value_cr.iloc[-1] / pv.value_cr.iloc[0]) ** 0.25 - 1
mm = master[(master.arms_cases_2019 > 0) & (master.unl_arms_2023 > 0)]
lr2 = LinearRegression().fit(np.log(mm[["arms_cases_2019"]]), np.log(mm.unl_arms_2023))
r2b = lr2.score(np.log(mm[["arms_cases_2019"]]), np.log(mm.unl_arms_2023))
print(pv.to_string(index=False))
print(f"production: log-linear growth {np.expm1(lr.coef_[0])*100:.2f}%/yr, R^2 = {r2:.3f}; CAGR {cagr*100:.2f}% (5 values -> 2 parameters)")
print(f"log(unlicensed 2023) = {lr2.intercept_:.2f} + {lr2.coef_[0]:.3f} log(cases 2019), R^2 = {r2b:.3f}, n = {len(mm)}")
keep("production", pv.set_index("fy")[["value_cr"]])
keep("regression", {"prod_growth": float(np.expm1(lr.coef_[0])), "prod_r2": r2, "cagr": cagr, "case_slope": lr2.coef_[0], "case_r2": r2b, "case_n": len(mm)})

section("4e. k-MEANS - State typology for a phased roll-out")
base = master[master.unl_arms_2023 >= 20]
print("excluded (< 20 unlicensed arms seized in 2023, shares unstable):", sorted(set(master.index) - set(base.index)))
KF = ["unl_arms_2023", "illicit_share_2023", "ne_share_2023", "conviction_proxy_2019", "chargesheet_rate_2019"]
Xk = base[KF].assign(unl_arms_2023=np.log1p(base.unl_arms_2023))
lab, proto, sil = kmeans_typology(pd.DataFrame(KNNImputer(n_neighbors=5).fit_transform(Xk), index=Xk.index.str.replace(" (incl. Ladakh)", " + Ladakh"), columns=KF))
keep("kmeans", proto); keep("silhouette", {str(k): v for k, v in sil.items()})

section("4f. STRATIFIED SAMPLING (State-year panel, by region)")
keep("sampling", stratified_vs_srs(seiz.assign(region=seiz.state.map(REGION), log_unl=np.log1p(seiz.unl_arms)), "region", "log_unl"))

section("4g. SUPERVISED (ENTROPY) DISCRETISATION vs 2023 hot-spot class")
disc = {}
for col in ["chargesheet_rate_2019", "ammo_per_arm_2021"]:
    dd = master[[col, "high_illicit_2023"]].dropna()
    cuts = entropy_split_points(dd[col], dd.high_illicit_2023, max_bins=2)
    tab = pd.crosstab(pd.cut(dd[col], [-np.inf] + cuts + [np.inf]), dd.high_illicit_2023)
    print(f"{col}: cut {np.round(cuts, 2)}\n{tab.to_string()}")
    disc[col] = {"cuts": [round(c, 2) for c in cuts], "table": tab.astype(int).values.tolist(), "intervals": [str(i) for i in tab.index]}
keep("discretisation", disc)

section("4h. OLAP CUBE - Year x Region x State x Source x Licence x Item")
cube = seiz.melt(id_vars=["state", "year"], value_vars=MEAS[:8], var_name="cell", value_name="count")
cube = cube.assign(source=np.where(cube.cell.str.startswith("ne_"), "NE insurgent", "Other"),
                   licence=np.where(cube.cell.str.contains("_lic_"), "Licensed", "Unlicensed"),
                   item=np.where(cube.cell.str.endswith("arms"), "Arms", "Ammunition"), region=cube.state.map(REGION))
cube.to_csv(os.path.join(PROCESSED, "topic1_seizure_cube_long.csv"), index=False)
arms = cube[cube.item == "Arms"]
OL = {"olap_rollup": arms.pivot_table(index="region", columns="year", values="count", aggfunc="sum").reindex(REGION_ORDER),
      "olap_drill": arms[arms.region == "Central"].pivot_table(index="state", columns="year", values="count", aggfunc="sum"),
      "olap_slice": arms[arms.licence == "Licensed"].pivot_table(index="source", columns="year", values="count", aggfunc="sum"),
      "olap_dice": cube[(cube.region == "North-East") & (cube.source == "NE insurgent") & cube.year.isin([2022, 2023])]
                  .pivot_table(index="state", columns=["year", "item"], values="count", aggfunc="sum"),
      "olap_pivot": cube[cube.year == 2023].pivot_table(index="licence", columns="item", values="count", aggfunc="sum")}
for k_, v_ in OL.items():
    print(f"{k_.replace('olap_', '').upper()}:\n{v_.to_string()}"); keep(k_, v_)
print("ROLL-UP to All-India:", arms.groupby("year")["count"].sum().to_dict())

# ======================================================================================
section("5a. DISTRIBUTIONS - histogram, ECDF, box, violin (log scale)")
print(master[["unl_arms_2021", "unl_arms_2022", "unl_arms_2023"]].describe().round(1).to_string())
distribution_panels({y_: master[f"unl_arms_{y_}"] for y_ in (2021, 2022, 2023)}, "unlicensed arms seized (log scale)",
                    fig_path("t1_06_distributions.png"), NOTE, log=True, hist_years=[2021, 2023])
keep("describe", master[["unl_arms_2021", "unl_arms_2022", "unl_arms_2023"]].describe().round(1))

section("5b. HYPOTHESIS TESTS")
tot_unl, tot_all = nat.ne_unl_arms + nat.oth_unl_arms, nat.tot_arms
H = {"H1": {}}
for yr in (2021, 2022, 2023):
    n_, k_ = int(tot_all[yr]), int(tot_unl[yr])
    ci = stats.binomtest(k_, n_).proportion_ci(method="wilson")
    H["H1"][str(yr)] = {"share": k_ / n_ * 100, "n": n_, "wilson_low": ci.low * 100,
                        "p_vs_90": float(stats.binomtest(k_, n_, 0.9, alternative="greater").pvalue)}
    print(f"H1 {yr}: unlicensed {k_/n_*100:.2f}% of {n_:,} (Wilson low {ci.low*100:.2f}%), binomial p vs 90% = {H['H1'][str(yr)]['p_vs_90']:.1e}")
H["H2"] = anova([np.log1p(master.loc[master.region == r, "unl_arms_2023"]) for r in REGION_ORDER], "H2 log unlicensed 2023 ~ region")
h3 = np.log1p(master[["arms_cases_2019", "unl_arms_2023"]])
r3, p3 = stats.pearsonr(h3.arms_cases_2019, h3.unl_arms_2023); H["H3"] = {"r": float(r3), "p": float(p3), "n": len(h3)}
print(f"H3 Pearson r = {r3:.3f}, p = {p3:.2e}, n = {len(h3)}")
H["H4"] = anova([np.log1p(master[f"unl_arms_{y_}"]) for y_ in (2021, 2022, 2023)], "H4 log seizures ~ year")
H["H4"]["friedman_p"] = float(stats.friedmanchisquare(*[master[f"unl_arms_{y_}"] for y_ in (2021, 2022, 2023)]).pvalue)
print(f"   Friedman (repeated measures) p = {H['H4']['friedman_p']:.3f}; All-India arms seized {tot_all.to_dict()}")
H["H5"] = h5; keep("hypotheses", H)
print(master.groupby("region").unl_arms_2023.agg(["count", "median", "sum"]).reindex(REGION_ORDER).to_string())
keep("region_stats", master.groupby("region").unl_arms_2023.agg(["count", "median", "sum"]).reindex(REGION_ORDER))

fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), gridspec_kw={"width_ratios": [1.3, 1]})
region_strip(axes[0], master.unl_arms_2023.values, master.region.values, "unlicensed arms seized 2023 (log)",
             f"H2 by region: ANOVA F={H['H2']['F']:.2f}, p={H['H2']['p']:.3f}", log=True)
ax = axes[1]
ax.scatter(h3.arms_cases_2019, h3.unl_arms_2023, s=26, color=PALETTE[0], edgecolor="white", lw=0.7)
bb, aa = np.polyfit(h3.arms_cases_2019, h3.unl_arms_2023, 1); xx = np.linspace(0, h3.arms_cases_2019.max(), 10)
ax.plot(xx, aa + bb * xx, color=PALETTE[1], lw=1.5)
LAB = ["Uttar Pradesh", "Madhya Pradesh", "Rajasthan", "Delhi", "Bihar"]
place_labels(ax, h3.loc[LAB, "arms_cases_2019"], h3.loc[LAB, "unl_arms_2023"], LAB, fontsize=6.8, extra_xy=h3.values)
ax.set_xlabel("log(1 + Arms Act cases, 2019)"); ax.set_ylabel("log(1 + unlicensed arms, 2023)"); ax.set_title(f"H3: r = {r3:.2f} (p = {p3:.1e})")
savefig(fig, fig_path("t1_07_anova_and_h3.png"), NOTE)

section("5c. CONCENTRATION")
sh = (master.unl_arms_2023 / master.unl_arms_2023.sum() * 100).sort_values(ascending=False)
top6 = sh.head(6).sum(); print(sh.head(8).round(1).to_string(), f"\ntop 6 = {top6:.1f}% of unlicensed seizures (2023)")
keep("concentration", sh.head(8).round(1))
fig, ax = plt.subplots(figsize=(8.5, 4)); t12 = master.nlargest(12, "unl_arms_2023")[::-1]
names = t12.index.str.replace(" (incl. Ladakh)", " + Ladakh"); lic = w.loc[t12.index, ("lic_arms", 2023)]
ax.barh(names, t12.unl_arms_2023, color=PALETTE[0], height=0.6, label="Unlicensed")
ax.barh(names, lic, left=t12.unl_arms_2023, color=PALETTE[1], height=0.6, label="Licensed")
for i, st in enumerate(t12.index):
    ax.text(t12.unl_arms_2023[st] + lic[st] + 300, i, f"{int(t12.unl_arms_2023[st]):,}  ({sh[st]:.1f}%)", va="center", fontsize=7)
ax.set_xticks([]); ax.spines["bottom"].set_visible(False); ax.legend(loc="lower right")
ax.set_title("Arms seized under the Arms Act, 2023 - top 12 States/UTs (share of national unlicensed)")
savefig(fig, fig_path("t1_08_concentration.png"), NOTE)

section("5d. EXECUTIVE DASHBOARD")
cp = master.conviction_proxy_2019.dropna()
fig = plt.figure(figsize=(13, 7.8)); gs = fig.add_gridspec(3, 4, height_ratios=[0.32, 1, 1], hspace=0.6, wspace=0.45)
kpi_row(fig, gs[0, :].subgridspec(1, 4), [
    (f"{tot_unl[2023]/tot_all[2023]*100:.1f}%", "of arms seized in 2023 were\nunlicensed (illicit supply)"),
    (f"{int(tot_all[2023]):,}", "arms seized under the\nArms Act in 2023"), (f"{top6:.0f}%", "of unlicensed seizures in\njust 6 States/UTs"),
    (f"+{(pv.value_cr.iloc[-1]/pv.value_cr.iloc[0]-1)*100:.0f}%", "growth in value of defence\nproduction, FY18 -> FY22")])
ax = fig.add_subplot(gs[1, 0:2]); YRS = [2021, 2022, 2023]
ax.plot(YRS, tot_unl[YRS], color=PALETTE[0], marker="o", label="Unlicensed")
ax.plot(YRS, nat.loc[YRS, ["ne_lic_arms", "oth_lic_arms"]].sum(axis=1), color=PALETTE[1], marker="o", label="Licensed")
for y_ in YRS:
    ax.annotate(f"{int(tot_unl[y_]):,}", (y_, tot_unl[y_]), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=7)
ax.set_xticks(YRS); ax.set_yscale("log"); ax.legend(fontsize=7); ax.set_title("Arms seized, All-India (log scale)")
ax = fig.add_subplot(gs[1, 2:]); ax.plot(pv.fy, pv.value_cr / 1000, color=PALETTE[2], marker="o")
for fy, v_ in zip(pv.fy, pv.value_cr):
    ax.annotate(f"{v_/1000:.1f}k", (fy, v_ / 1000), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=7)
ax.set_ylim(70, 100); ax.set_title("Value of defence production (Rs '000 crore)")
t8 = sh.head(8)[::-1]
hbar(fig.add_subplot(gs[2, 0:2]), t8.index.str.replace(" (incl. Ladakh)", " + L"), t8.values, lambda v: f"{v:.1f}%", "Share of unlicensed arms seized, 2023")
region_strip(fig.add_subplot(gs[2, 2]), master.unl_arms_2023.values, master.region.values, "", "By region (log)", log=True, short=True, size=12)
ax = fig.add_subplot(gs[2, 3]); ax.hist(cp, bins=np.arange(0, 101, 10), color=PALETTE[6], edgecolor="white")
ax.axvline(cp.median(), color=INK, lw=1); ax.text(cp.median() + 2, ax.get_ylim()[1] * 0.85, f"median {cp.median():.0f}%", fontsize=7)
ax.set_xlabel("convictions / charge-sheets, 2019 (%)", fontsize=7); ax.set_title("Arms Act enforcement")
fig.suptitle("MLI for Domestic Firearms Manufacturing - Evidence Dashboard", x=0.01, ha="left", fontsize=14, fontweight="bold", color=INK)
savefig(fig, fig_path("t1_09_executive_dashboard.png"), NOTE)

# ======================================================================================
section("6. KEY NUMBERS")
KEY = {"unl_share_2023": float(tot_unl[2023] / tot_all[2023] * 100), "arms_2023": int(tot_all[2023]), "top6": float(top6),
       "conviction_median": float(cp.median()), "prod_first": float(pv.value_cr.iloc[0]), "prod_last": float(pv.value_cr.iloc[-1]),
       "cagr": float(cagr * 100), "fdi_total": float(fdi_flat["investment.amount_crore"].sum()), "fdi_n": len(fdi_flat),
       "arms_by_year": {str(k): int(v) for k, v in tot_all.items()}, "unl_by_year": {str(k): int(v) for k, v in tot_unl.items()}}
print(json.dumps(KEY, indent=1)); keep("key", KEY)
master.round(3).to_csv(os.path.join(PROCESSED, "topic1_state_master.csv"))
dump_results(OUT)
