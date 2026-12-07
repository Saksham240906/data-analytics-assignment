"""
TOPIC 2 - Large Pendency of Court Cases relating to Crime against Women and Children:
          systemic gaps and delays in justice delivery and their impact on the criminal justice system.

Data   : real, public data from data.gov.in - NCRB "Crime in India" tables and Rajya Sabha answers.
Run    : python src/topic2_court_pendency.py      (outputs -> outputs/topic2/)
Stages : 0 problem | 1 acquisition & CSV/JSON exploration | 2 veracity audit | 3 pre-processing
         | 4 reduction & transformation | 5 visualisation & hypothesis tests | 6 findings
"""
import os, sys, json, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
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
OUT, SRC = os.path.join(OUTPUTS, "topic2"), os.path.join(RAW, "topic2_pendency")
FIG = os.path.join(OUT, "figures"); os.makedirs(FIG, exist_ok=True); os.makedirs(PROCESSED, exist_ok=True)
sys.stdout = Tee(os.path.join(OUT, "console_output.txt"))
tufte_style()
NOTE = "Source: NCRB Crime in India; Rajya Sabha answers (MHA, MoLJ) via data.gov.in."
fig_path = lambda name: os.path.join(FIG, name)

# ======================================================================================
section("0. PROBLEM FORMULATION, HYPOTHESES, UNIVERSE & SAMPLE")
print("""Problem : measure the extent and pattern of court pendency for crimes against women (CAW) and
          children (CAC), locate the bottlenecks, and test whether Fast Track Special Courts (FTSCs) help.
H1: State CAW pendency % differs across 2016-2020 (it has risen).   H2: CAC pendency % differs by region.
H3: higher FTSC disposal rate (2023) -> shorter trials (2024).       H4: women/child-related trials are older.
Universe: all 36 States/UTs. Units: State/UT, State-year (2016-20), IPC crime head (2020).""")

# ======================================================================================
section("1. DATA ACQUISITION & EXPLORATION (CSV + semi-structured JSON)")
FILES = {"S1": "ncrb_caw_conviction_pendency_2016_2020.csv", "S2": "cac_court_disposal_state_2022_NCRB_4A6.csv",
         "S3": "cac_court_disposal_crimehead_2022_NCRB_4A5.csv", "S4": "ipc_pending_trial_age_2020_NCRB_18A7.csv",
         "S5": "ftsc_disposal_rate_oct2023_RS262.csv", "S6": "ftsc_pendency_conviction_trialtime_2025_RS270.csv"}
raw = {k: pd.read_csv(os.path.join(SRC, f), na_values=["NA", "N.A.", "-"]) for k, f in FILES.items()}
for k, df in raw.items():
    print(f"\n--- {k} {FILES[k]}: {df.shape[0]} rows x {df.shape[1]} columns")
    print(df.head(3).rename(columns=lambda c: c[:24]).to_string(max_colwidth=22))
keep("shapes", {k: list(v.shape) for k, v in raw.items()})

# positional renaming -> short, documented column names
DISP = ["sl", "unit", "pending_prev", "sent_for_trial", "total_for_trial", "abated", "withdrawn", "compounded",
        "plea_bargain", "quashed", "disposed_without_trial", "stayed", "conv_prev", "conv_year", "convicted",
        "discharged", "acquitted", "trials_completed", "disposed_by_court", "pending_end", "cvr", "cpp"]
s1 = raw["S1"].rename(columns={"Sl. No.": "sl", "State/UT": "unit"})
s2, s3 = raw["S2"].set_axis(DISP, axis=1), raw["S3"].set_axis(DISP, axis=1)
BANDS = ["m3_6", "m6_12", "y1_3", "y3_5", "y5_10", "y10plus"]
BAND_LAB = ["3-6 m", "6-12 m", "1-3 y", "3-5 y", "5-10 y", ">10 y"]
s4 = raw["S4"].set_axis(["sl", "crime_head", "pending"] + BANDS, axis=1)
s5 = raw["S5"].set_axis(["sl", "unit", "ftsc_courts_2023", "instituted", "disposed_cum", "disposal_rate_2023"], axis=1)
s6 = raw["S6"].set_axis(["sl", "unit", "ftsc_courts_2025", "ftsc_pending_2025", "ftsc_cvr_2025", "trial_days_2024"], axis=1)

# semi-structured JSON: nest both FTSC sources into one document per State, then flatten again
doc = {}
for _, r in drop_total_rows(s6, "sl").iterrows():
    doc[canon_state(r.unit)] = {"state": r.unit, "ftsc": {
        "functional_courts": {"dec_2025": int(r.ftsc_courts_2025)},
        "workload": {"pending_dec_2025": int(r.ftsc_pending_2025)},
        "performance": {"conviction_rate_2025": r.ftsc_cvr_2025, "avg_trial_days_2024": r.trial_days_2024}}}
for _, r in drop_total_rows(s5, "sl").iterrows():
    rec = doc.setdefault(canon_state(r.unit), {"state": r.unit, "ftsc": {"functional_courts": {}}})
    rec["ftsc"]["functional_courts"]["oct_2023"] = int(r.ftsc_courts_2023)
    rec["ftsc"]["cumulative"] = {"instituted": int(r.instituted), "disposed": int(r.disposed_cum),
                                 "disposal_rate_pct": float(r.disposal_rate_2023)}
jpath = os.path.join(PROCESSED, "topic2_ftsc_semistructured.json")
write_json(list(doc.values()), jpath)
flat = pd.json_normalize(json.load(open(jpath)), sep=".")
print(f"\nJSON flattened with json_normalize -> {flat.shape}; nested keys:", list(flat.columns))
print(flat.head(3).rename(columns=lambda c: c.replace("ftsc.", "")).to_string(max_colwidth=16))
print("records without a 2023 block:", int(flat["ftsc.cumulative.disposal_rate_pct"].isna().sum()))

# ======================================================================================
section("2. VERACITY AUDIT - every published total and ratio recomputed")
audit = []
def check(name, ok, detail=""):
    audit.append({"check": name, "result": "PASS" if ok else "FLAG", "detail": detail})
    print(f"  [{'PASS' if ok else 'FLAG'}] {name} {detail}")

d = drop_total_rows(s2, "sl")
ai = s2[s2.sl.astype(str).str.contains("All India")].iloc[0]
check("4A.6 total for trial = carried over + sent this year", (d.total_for_trial == d.pending_prev + d.sent_for_trial).all())
check("4A.6 pending at year end = total - disposed by court", (d.pending_end == d.total_for_trial - d.disposed_by_court).all())
check("4A.6 trials completed = convicted + discharged + acquitted", (d.trials_completed == d.convicted + d.discharged + d.acquitted).all())
check("4A.6 published pendency % = recomputed (+-0.1)", ((d.pending_end / d.total_for_trial * 100).round(1) - d.cpp).abs().max() <= 0.1)
check("4A.6 States + UTs add up to All-India", d.pending_end.sum() == ai.pending_end, f"({d.pending_end.sum():,})")
heads = s4[~s4.sl.astype(str).str.contains("Total")].copy()
bad = heads[heads[BANDS].sum(axis=1) != heads.pending]
check("18A.7 age bands add up to cases pending", bad.empty, "" if bad.empty else
      f"-> {bad.crime_head.tolist()}: bands sum to {int(bad[BANDS].sum(axis=1).iloc[0]):,}, published {int(bad.pending.iloc[0]):,}")
f5, f6 = drop_total_rows(s5, "sl"), drop_total_rows(s6, "sl")
check("RS262 disposal rate = disposed / instituted x 100", ((f5.disposed_cum / f5.instituted * 100).round(2) - f5.disposal_rate_2023).abs().max() <= 0.05)
odd = f6[(f6.ftsc_courts_2025 == 0) & (f6.trial_days_2024 > 0)].unit.tolist()
check("RS270 no trial time where zero FTSCs function", not odd, f"-> {odd}" if odd else "")
check("S1 every CVR / CPP within [0, 100]", s1.filter(like=" - ").stack().dropna().between(0, 100).all())
print("  NOTE: units with 0 functional FTSCs report 0% conviction / 0 days -> recoded as 'not applicable' (NaN).")
write_json(audit, os.path.join(OUT, "veracity_audit.json")); keep("audit", pd.DataFrame(audit))

# ======================================================================================
section("3a. ENTITY RESOLUTION, CONFLICT RESOLUTION & MULTI-SOURCE INTEGRATION")
for df in (s1, s2, s5, s6):
    df["state"] = df.unit.map(canon_state)
s1u, s2u, s5u, s6u = (drop_total_rows(x, "sl") for x in (s1, s2, s5, s6))
print("raw names not found in S2:", {k: sorted(set(v.unit) - set(s2u.unit)) for k, v in {"S1": s1u, "S5": s5u, "S6": s6u}.items()})
print("after canonicalisation    :", {k: sorted(set(v.state) - set(s2u.state)) for k, v in {"S1": s1u, "S5": s5u, "S6": s6u}.items()})
conf = s5u[["state", "ftsc_courts_2023"]].merge(s6u[["state", "ftsc_courts_2025"]], on="state", how="outer")
conf = conf[conf.ftsc_courts_2023 != conf.ftsc_courts_2025]
print(f"conflicting functional-FTSC counts (2023 vs 2025): {len(conf)} States -> latest official figure used for capacity")
print(conf.to_string(index=False)); keep("conflicts", conf.set_index("state"))

panel = (s1u.melt(id_vars="state", value_vars=[c for c in s1u if " - " in c])
         .assign(year=lambda t: t.variable.str[:4].astype(int), metric=lambda t: t.variable.str[-3:])
         .pivot_table(index=["state", "year"], columns="metric", values="value").reset_index()
         .rename(columns={"CVR": "caw_cvr", "CPP": "caw_cpp"}).rename_axis(None, axis=1))
panel["region"] = panel.state.map(REGION)
trend = panel.dropna(subset=["caw_cpp"]).groupby("state").apply(lambda g: np.polyfit(g.year, g.caw_cpp, 1)[0]).rename("caw_cpp_trend")
c22 = s2u.set_index("state")
master = (pd.DataFrame({"cac_total_for_trial": c22.total_for_trial, "cac_pending_end": c22.pending_end,
                        "cac_cvr_2022": c22.cvr, "cac_cpp_2022": c22.cpp,
                        "cac_share_without_trial": c22.disposed_without_trial / c22.disposed_by_court.replace(0, np.nan) * 100,
                        "cac_acquittal_share": c22.acquitted / c22.trials_completed.replace(0, np.nan) * 100,
                        "cac_new_share": c22.sent_for_trial / c22.total_for_trial * 100})
          .join(panel[panel.year == 2020].set_index("state")[["caw_cvr", "caw_cpp"]].add_suffix("_2020"))
          .join(trend).join(s5u.set_index("state")[["disposal_rate_2023"]])
          .join(s6u.set_index("state")[["ftsc_courts_2025", "ftsc_pending_2025", "ftsc_cvr_2025", "trial_days_2024"]]))
master.loc[master.ftsc_courts_2025.fillna(0) == 0, ["ftsc_cvr_2025", "trial_days_2024", "ftsc_pending_2025"]] = np.nan
master["region"] = master.index.map(REGION)
print(f"integrated master table: {master.shape[0]} States/UTs x {master.shape[1]} attributes; missing cells:")
print(master.isna().sum()[lambda s: s > 0].to_string())

# ======================================================================================
section("3b. MISSING VALUES - Mean, Median, k-NN, Regression (masking experiment)")
cvr_w = panel.pivot(index="state", columns="year", values="caw_cvr")
imp_res, imps = masking_experiment(cvr_w.values)
best = imp_res.method.iloc[0]
filled = pd.DataFrame(imps[best].fit_transform(cvr_w.values), index=cvr_w.index, columns=cvr_w.columns)
gaps = [(s, int(y), round(float(filled.loc[s, y]), 1)) for s in cvr_w.index for y in cvr_w.columns if pd.isna(cvr_w.loc[s, y])]
print(f"best = {best}; genuine gaps imputed:", gaps, "\n(Ladakh pre-2019 is structurally missing: used only inside multivariate methods)")
plot_imputation(imp_res, "RMSE on hidden conviction-rate cells (percentage points)", "Imputation accuracy (15% of known cells hidden)",
                fig_path("t2_01_imputation_comparison.png"), NOTE)
keep("imputation", imp_res.set_index("method")); keep("imputed_gaps", gaps)

section("3c. OUTLIERS - Z-score and Tukey IQR fences")
out_tab = outlier_table({"CAC cases pending trial 2022": master.cac_pending_end, "Avg FTSC trial days 2024": master.trial_days_2024,
                         "CAC conviction rate % 2022": master.cac_cvr_2022, "CAW pendency % 2020": master.caw_cpp_2020})
print("Large States (UP, MH, MP) are outliers of scale, not errors: kept, and robust scaling is used downstream.")
fig, axes = plt.subplots(1, 2, figsize=(10, 2.8))
outlier_strip(axes[0], master.trial_days_2024, "Avg FTSC trial time, days", "days (2024)", sd_line=True)
outlier_strip(axes[1], master.cac_cvr_2022, "CAC conviction rate %", "conviction rate % (2022)", sd_line=True)
savefig(fig, fig_path("t2_02_outliers.png"), NOTE); keep("outliers", out_tab.set_index("variable"))

section("3d. NOISE SMOOTHING BY BINNING (equal-frequency bins)")
s = master.trial_days_2024.dropna().sort_values()
b = pd.qcut(s, 4, labels=["Q1", "Q2", "Q3", "Q4"])
lo_b, hi_b = s.groupby(b).transform("min"), s.groupby(b).transform("max")
smooth = pd.DataFrame({"bin": b, "raw_days": s, "by_bin_mean": s.groupby(b).transform("mean").round(0),
                       "by_bin_boundary": np.where(s - lo_b <= hi_b - s, lo_b, hi_b)})
print(smooth.to_string()); keep("binning", smooth.groupby("bin").agg(n=("raw_days", "size"), low=("raw_days", "min"),
                                                                    high=("raw_days", "max"), mean=("by_bin_mean", "first")))

section("3e. REDUNDANCY - Pearson r and chi-square")
NUM = ["cac_total_for_trial", "cac_pending_end", "cac_cvr_2022", "cac_cpp_2022", "cac_share_without_trial", "cac_acquittal_share",
       "cac_new_share", "caw_cvr_2020", "caw_cpp_2020", "caw_cpp_trend", "disposal_rate_2023", "ftsc_cvr_2025", "trial_days_2024"]
corr, pairs = redundancy(master[NUM])
print("-> total_for_trial and pending_end are duplicates (r > 0.99): pending_end dropped from models.")
corr_heatmap(corr, "Pearson correlation among pendency indicators (|r| >= 0.4 labelled)", fig_path("t2_03_correlation_heatmap.png"), NOTE)
master["cac_pendency_band"] = pd.cut(master.cac_cpp_2022, [0, 90, 95, 100], labels=["<=90%", "90-95%", ">95%"])
ct = pd.crosstab(master.region, master.cac_pendency_band); print(ct.to_string())
keep("pairs", pairs.head(8).reset_index(drop=True)); keep("chi_region", chi_square(ct, "Region x pendency band")); keep("ct_region", ct)

section("3f. LEAKAGE-FREE scikit-learn PIPELINE")
master["high_cac_pendency"] = (master.cac_cpp_2022 > master.cac_cpp_2022.median()).astype(int)
FEATS = ["caw_cpp_2020", "caw_cvr_2020", "caw_cpp_trend", "cac_cvr_2022", "cac_share_without_trial", "cac_new_share",
         "disposal_rate_2023", "trial_days_2024", "cac_total_for_trial"]
X = master[FEATS].assign(cac_total_for_trial=np.log1p(master.cac_total_for_trial)); y = master.high_cac_pendency.values
print(f"target: CAC pendency 2022 > median ({master.cac_cpp_2022.median():.1f}%), classes {np.bincount(y)}")
cv = RepeatedStratifiedKFold(n_splits=4, n_repeats=10, random_state=SEED)
pipe = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", RobustScaler()),
                 ("clf", LogisticRegression(C=0.5, max_iter=2000))])
tree = Pipeline([("impute", SimpleImputer(strategy="median")), ("clf", DecisionTreeClassifier(max_depth=2, random_state=SEED))])
leak = leakage_comparison(X, y, pipe, X.assign(pending_ratio=master.cac_pending_end / master.cac_total_for_trial), cv,
                          extra=[("Leakage-free Pipeline - decision tree (depth 2)", tree, X)])
coef = pd.Series(pipe.fit(X, y).named_steps["clf"].coef_[0], index=FEATS).sort_values()
print("log-odds coefficients (robust-scaled):\n", coef.round(3).to_string())
keep("leakage", leak.set_index("setup")); keep("coef", coef)

# ======================================================================================
section("4a. OUTLIER-ROBUST NORMALISATION (median / IQR) vs Z-score")
x = master.cac_total_for_trial
cmp_ = pd.DataFrame({"raw": x, "z_score": StandardScaler().fit_transform(x.to_frame()).ravel(),
                     "robust": RobustScaler().fit_transform(x.to_frame()).ravel()}).sort_values("raw").round(2)
print(f"mean {x.mean():,.0f}, SD {x.std(ddof=0):,.0f} | median {x.median():,.0f}, IQR {x.quantile(.75) - x.quantile(.25):,.0f}")
print(cmp_.iloc[[0, 8, 17, 26, -3, -2, -1]].to_string()); keep("scaling", cmp_.iloc[[0, 8, 17, 26, -3, -2, -1]])

section("4b. DIMENSIONALITY REDUCTION - PCA")
PF = ["caw_cpp_2020", "caw_cvr_2020", "cac_cvr_2022", "cac_cpp_2022", "cac_share_without_trial", "cac_acquittal_share",
      "cac_new_share", "cac_total_for_trial"]
Xp = master[PF].assign(cac_total_for_trial=np.log1p(master.cac_total_for_trial))
Z = RobustScaler().fit_transform(KNNImputer(n_neighbors=5).fit_transform(Xp))
pca = PCA(random_state=SEED).fit(Z)
ev = pd.Series(pca.explained_variance_ratio_, index=[f"PC{i+1}" for i in range(len(PF))])
load = pd.DataFrame(pca.components_[:2].T, index=PF, columns=["PC1", "PC2"])
print("explained variance %:", (ev * 100).round(1).to_dict(), f"-> {int(np.searchsorted(ev.cumsum(), .9) + 1)} PCs keep 90%")
print(load.round(2).to_string())
pca_figure(ev, pca.transform(Z)[:, :2], load, master.index, master.region.values, fig_path("t2_04_pca.png"), NOTE)
keep("pca_ev", ev); keep("pca_load", load)

section("4c. HAAR WAVELETS - compressing pendency-age profiles (6 bands padded to 8)")
heads["women_child_related"] = heads.crime_head.isin([
    "Dowry Deaths", "Assault on Women with Intent to Outrage her Modesty", "Rape", "Attempt to Commit Rape",
    "Cruelty by Husband or his Relatives", "Insult to the Modesty of Women", "Kidnapping and Abduction",
    "Human Trafficking", "Selling of Minors for Prostitution", "Buying of Minors for Prostitution"])
prof = heads.set_index("crime_head")[BANDS].div(heads.set_index("crime_head").pending, axis=0)
haar_tab, rec = haar_compress(prof, keeps=(2, 3, 4, 8), store=4)
fig, axes = plt.subplots(1, 3, figsize=(10, 2.8), sharey=True)
for ax, h in zip(axes, ["Rape", "Cruelty by Husband or his Relatives", "Murder"]):
    ax.plot(BAND_LAB, prof.loc[h] * 100, color=PALETTE[0], marker="o", ms=5, label="original")
    ax.plot(BAND_LAB, rec[h] * 100, color=PALETTE[1], ls="--", marker="s", ms=4, label="Haar, 4 of 8 coefficients")
    ax.set_title(h.replace(" or his Relatives", "/relatives"), fontsize=9); ax.tick_params(axis="x", rotation=45)
axes[0].yaxis.set_major_formatter(PercentFormatter()); axes[0].set_ylabel("share of pending cases")
fig.subplots_adjust(top=0.78); fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncol=2, fontsize=7.5)
savefig(fig, fig_path("t2_05_haar_wavelet.png"), NOTE); keep("haar", haar_tab.set_index("coefficients_kept"))

section("4d. NUMEROSITY - parametric (log-log) regression")
lx, ly = np.log(master[["cac_total_for_trial"]]), np.log(master.cac_pending_end)
lr = LinearRegression().fit(lx, ly)
yrs = panel.groupby("year").caw_cpp.mean()
slope = LinearRegression().fit(yrs.index.values.reshape(-1, 1), yrs).coef_[0]
print(f"log(pending) = {lr.intercept_:.3f} + {lr.coef_[0]:.4f} log(total for trial), R^2 = {lr.score(lx, ly):.4f}"
      f"  (36 rows -> 2 parameters); mean State CAW pendency rises {slope:.2f} pp per year")
keep("regression", {"intercept": lr.intercept_, "slope": lr.coef_[0], "r2": lr.score(lx, ly), "cpp_trend_pp_per_year": slope})

section("4e. NUMEROSITY - k-Means prototypes")
base = master[master.cac_total_for_trial >= 500]
print("small-base units excluded (< 500 cases for trial):", sorted(set(master.index) - set(base.index)))
KF = ["cac_cpp_2022", "cac_cvr_2022", "caw_cpp_2020", "caw_cvr_2020", "cac_share_without_trial"]
lab, proto, sil = kmeans_typology(pd.DataFrame(KNNImputer(n_neighbors=5).fit_transform(base[KF]), index=base.index, columns=KF))
keep("kmeans", proto); keep("silhouette", {str(k): v for k, v in sil.items()})

section("4f. NUMEROSITY - stratified sampling by region")
keep("sampling", stratified_vs_srs(panel.dropna(subset=["caw_cpp"]), "region", "caw_cpp"))

section("4g. SUPERVISED (ENTROPY) DISCRETISATION")
disc = {}
for col, bins in [("trial_days_2024", 3), ("caw_cpp_2020", 2)]:
    dd = master[[col, "high_cac_pendency"]].dropna()
    cuts = entropy_split_points(dd[col], dd.high_cac_pendency, max_bins=bins)
    tab = pd.crosstab(pd.cut(dd[col], [-np.inf] + cuts + [np.inf]), dd.high_cac_pendency)
    print(f"{col}: cut points {np.round(cuts, 1)}\n{tab.to_string()}")
    disc[col] = {"cuts": [round(c, 1) for c in cuts], "table": tab.astype(int).values.tolist(),
                 "intervals": [str(i) for i in tab.index]}
keep("discretisation", disc)

section("4h. OLAP CUBES")
cube = panel.dropna(subset=["caw_cpp"])
roll = cube.pivot_table(index="region", columns="year", values="caw_cpp").reindex(REGION_ORDER).round(1)
print("ROLL-UP State -> Region (mean CPP):\n", roll.to_string())
print("ROLL-UP Region -> All-India:", cube.groupby("year").caw_cpp.mean().round(1).to_dict())
drill = cube[cube.region == "East"].pivot_table(index="state", columns="year", values="caw_cpp")
print("DRILL-DOWN East -> States:\n", drill.to_string())
slice20 = cube[cube.year == 2020].nlargest(5, "caw_cpp")[["state", "region", "caw_cpp", "caw_cvr"]]
print("SLICE year = 2020 (top 5):\n", slice20.to_string(index=False))
dice = cube[cube.region.isin(["North", "Central"]) & cube.year.isin([2019, 2020])].pivot_table(
    index="state", columns="year", values=["caw_cpp", "caw_cvr"]).round(1)
print("DICE region in {North, Central} and year in {2019, 2020}:\n", dice.to_string())
pivot = cube.pivot_table(index="year", columns="region", values="caw_cvr")[REGION_ORDER].round(1)
print("PIVOT year x region (mean conviction rate):\n", pivot.to_string())
grp, cur = {}, []                                    # crime-head -> crime-group hierarchy for cube 2
for _, r in s4.iterrows():
    if "(Total)" in str(r.sl):
        grp.update({h: r.sl.replace(" (Total)", "").replace("(Total)", "") for h in cur}); cur = []
    elif "Total" not in str(r.sl):
        cur.append(r.crime_head)
heads["group"] = heads.crime_head.map(grp).fillna("Other IPC crimes")
age_cube = heads.melt(id_vars=["group", "crime_head", "women_child_related"], value_vars=BANDS, var_name="age_band", value_name="cases")
roll2 = age_cube.pivot_table(index="group", columns="age_band", values="cases", aggfunc="sum")[BANDS]
print("CUBE 2 ROLL-UP crime head -> group x age band:\n", roll2.to_string())
sl10 = age_cube[(age_cube.age_band == "y10plus") & age_cube.women_child_related].sort_values("cases", ascending=False)
print("CUBE 2 SLICE age > 10 years, women/child-related heads:\n", sl10[["crime_head", "cases"]].to_string(index=False))
for k_, v_ in dict(olap_rollup=roll, olap_drill=drill, olap_pivot=pivot, olap_roll2=roll2).items():
    keep(k_, v_)
keep("olap_slice", slice20.set_index("state")); keep("olap_slice10", sl10.set_index("crime_head")[["cases"]])
age_cube.to_csv(os.path.join(PROCESSED, "topic2_pendency_age_cube.csv"), index=False)

# ======================================================================================
section("5a. DISTRIBUTIONS - histogram, ECDF, box, violin")
YEARS = [2016, 2017, 2018, 2019, 2020]
print(cube.groupby("year").caw_cpp.describe()[["count", "mean", "50%", "std", "min", "max"]].round(2).to_string())
distribution_panels({y_: cube.loc[cube.year == y_, "caw_cpp"] for y_ in YEARS}, "court pendency % (CAW)",
                    fig_path("t2_06_distributions.png"), NOTE)
keep("describe", cube.groupby("year").caw_cpp.describe()[["count", "mean", "50%", "std", "min", "max"]].round(2))

section("5b. HYPOTHESIS TESTS")
H = {"H1": anova([cube.loc[cube.year == y_, "caw_cpp"] for y_ in YEARS], "H1 CAW pendency ~ year")}
both = cube.pivot(index="state", columns="year", values="caw_cpp")[[2016, 2020]].dropna()
H["H1"].update(wilcoxon_p=float(stats.wilcoxon(both[2016], both[2020]).pvalue), median_change=float(np.median(both[2020] - both[2016])))
print(f"   paired Wilcoxon 2016 vs 2020: p = {H['H1']['wilcoxon_p']:.2e}, median change {H['H1']['median_change']:+.1f} pp")
H["H2"] = anova([master.loc[master.region == r, "cac_cpp_2022"] for r in REGION_ORDER], "H2 CAC pendency 2022 ~ region")
h3 = master[["disposal_rate_2023", "trial_days_2024"]].dropna()
r3, p3 = stats.pearsonr(h3.disposal_rate_2023, h3.trial_days_2024)
H["H3"] = {"r": float(r3), "p": float(p3), "n": len(h3), "spearman_p": float(stats.spearmanr(h3.disposal_rate_2023, h3.trial_days_2024).pvalue)}
print(f"H3 Pearson r = {r3:.3f}, p = {p3:.3f}, n = {len(h3)}; Spearman p = {H['H3']['spearman_p']:.3f}")
agg = heads.groupby("women_child_related")[BANDS].sum()
H["H4"] = chi_square(agg, "H4 relatedness x age band")
old = (agg[["y3_5", "y5_10", "y10plus"]].sum(axis=1) / agg.sum(axis=1) * 100).round(1)
H["H4"].update(old_related=float(old[True]), old_other=float(old[False]))
print(f"   older than 3 years: women/child-related {old[True]}% vs other {old[False]}%")
print(master.groupby("region").cac_cpp_2022.agg(["count", "mean", "median", "std"]).reindex(REGION_ORDER).round(2).to_string())
keep("hypotheses", H); keep("region_stats", master.groupby("region").cac_cpp_2022.agg(["count", "mean", "median"]).reindex(REGION_ORDER).round(2))

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1.3, 1]})
region_strip(axes[0], master.cac_cpp_2022.values, master.region.values, "pendency % (CAC, 2022)",
             f"Stratified by region - ANOVA F={H['H2']['F']:.2f}, p={H['H2']['p']:.3f}")
ax = axes[1]
ax.scatter(h3.disposal_rate_2023, h3.trial_days_2024, s=30, color=PALETTE[0], edgecolor="white", lw=0.8)
b_, a_ = np.polyfit(h3.disposal_rate_2023, h3.trial_days_2024, 1); xx = np.linspace(h3.disposal_rate_2023.min(), h3.disposal_rate_2023.max(), 10)
ax.plot(xx, a_ + b_ * xx, color=PALETTE[1], lw=1.5)
lab_st = h3.index[(h3.trial_days_2024 > 1200) | (h3.disposal_rate_2023 < 20)]
place_labels(ax, h3.loc[lab_st, "disposal_rate_2023"], h3.loc[lab_st, "trial_days_2024"], list(lab_st), fontsize=6.8, extra_xy=h3.values)
ax.set_xlabel("FTSC cumulative disposal rate, Oct-2023 (%)"); ax.set_ylabel("avg FTSC trial time 2024 (days)")
ax.set_title(f"H3: r = {r3:.2f} (p = {p3:.3f})")
savefig(fig, fig_path("t2_07_anova_region_and_h3.png"), NOTE)

section("5c. PENDENCY AGE PROFILE & BOTTLENECKS")
SEL = ["Rape", "Attempt to Commit Rape", "Assault on Women with Intent to Outrage her Modesty", "Cruelty by Husband or his Relatives",
       "Dowry Deaths", "Kidnapping and Abduction", "Insult to the Modesty of Women"]
pp = prof.loc[SEL] * 100
allipc = s4[s4.sl.astype(str).str.contains("Total Cognizable")].iloc[0]
pp.loc["ALL cognizable IPC"] = allipc[BANDS].astype(float).values / float(allipc.pending) * 100
print(pp.round(1).to_string()); keep("age_profile", pp.round(1))
fig, ax = plt.subplots(figsize=(9, 3.8)); left = np.zeros(len(pp))
SHORT = {"Assault on Women with Intent to Outrage her Modesty": "Assault on women (modesty)",
         "Cruelty by Husband or his Relatives": "Cruelty by husband/relatives", "Insult to the Modesty of Women": "Insult to modesty of women"}
for j, (bd, lb) in enumerate(zip(BANDS, BAND_LAB)):
    ax.barh([SHORT.get(n, n) for n in pp.index], pp[bd], left=left, color=SEQ_BLUE[1 + j], edgecolor="white", lw=1.2, label=lb, height=0.65)
    for i, (l, w) in enumerate(zip(left, pp[bd])):
        if w > 7:
            ax.text(l + w / 2, i, f"{w:.0f}", ha="center", va="center", fontsize=6.5, color="white" if j >= 3 else INK)
    left += pp[bd].values
ax.invert_yaxis(); ax.xaxis.set_major_formatter(PercentFormatter()); ax.set_xlim(0, 100)
ax.legend(ncol=6, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=7, handlelength=1.2)
ax.set_title("How long have cases been pending trial? (share of pending cases, 2020)", pad=22)
savefig(fig, fig_path("t2_08_pendency_age_profile.png"), NOTE)
tot = ai
funnel = pd.Series({"Total cases for trial": tot.total_for_trial, "Disposed by courts": tot.disposed_by_court,
                    "Trials completed": tot.trials_completed, "Convicted": tot.convicted, "Acquitted": tot.acquitted,
                    "Discharged": tot.discharged, "Pending at year end": tot.pending_end}).astype(int)
print(funnel.to_string()); years_to_clear = tot.pending_end / tot.disposed_by_court
master["years_to_clear"] = master.cac_pending_end / (master.cac_total_for_trial - master.cac_pending_end).replace(0, np.nan)
ytc = master.loc[master.cac_total_for_trial >= 500, "years_to_clear"].sort_values(ascending=False).head(8).round(1)
poc = s3[s3.unit.str.startswith("Protection of Children")].iloc[0]
print(f"years to clear at 2022 pace: {years_to_clear:.1f} (All-India); worst States:\n{ytc.to_string()}")
print(f"POCSO: {int(poc.pending_end):,} pending, CVR {poc.cvr}%, CPP {poc.cpp}%, acquitted {int(poc.acquitted):,} vs convicted {int(poc.convicted):,}")
keep("funnel", funnel); keep("years_to_clear", ytc)
keep("pocso", {"pending": int(poc.pending_end), "cvr": float(poc.cvr), "cpp": float(poc.cpp), "acquitted": int(poc.acquitted), "convicted": int(poc.convicted)})

section("5d. EXECUTIVE DASHBOARD")
caw = s1[s1.sl.astype(str).str.contains("All India")].iloc[0]
fig = plt.figure(figsize=(13, 7.8)); gs = fig.add_gridspec(3, 4, height_ratios=[0.32, 1, 1], hspace=0.6, wspace=0.45)
kpi_row(fig, gs[0, :].subgridspec(1, 4), [
    (f"{caw['2020 - CPP']:.1f}%", "CAW cases pending trial\n(court pendency, 2020)"),
    (f"{int(tot.pending_end):,}", "children's cases pending\ntrial at end-2022"),
    (f"{years_to_clear:.0f} yrs", "to clear CAC backlog at\n2022 pace (no new cases)"),
    (f"{int(s6.loc[s6.sl == 'Total', 'ftsc_pending_2025'].iloc[0]):,}", "cases pending in 774 FTSCs\n(31-Dec-2025)")])
for k_, (col, colr, ttl, lim) in enumerate([("CPP", PALETTE[7], "CAW pendency %, All-India", (85, 100)),
                                             ("CVR", PALETTE[0], "CAW conviction rate %, All-India", (0, 40))]):
    ax = fig.add_subplot(gs[1, k_]); vals = [caw[f"{y_} - {col}"] for y_ in YEARS]
    ax.plot(YEARS, vals, color=colr, marker="o", ms=4); ax.set_ylim(*lim); ax.set_title(ttl)
    ax.set_xticks(YEARS, [str(y_)[2:] for y_ in YEARS])
    for y_, v_ in [(YEARS[0], vals[0]), (YEARS[-1], vals[-1])]:
        ax.annotate(f"{v_}", (y_, v_), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=7)
top = master.ftsc_pending_2025.dropna().sort_values().tail(10)
hbar(fig.add_subplot(gs[1, 2:]), top.index, top.values, lambda v: f"{int(v):,}", "FTSC backlog, top 10 States (Dec-2025)")
ax = fig.add_subplot(gs[2, 0:2]); xb = np.arange(len(BAND_LAB))
ax.bar(xb - 0.2, pp.loc["Rape"], 0.38, color=PALETTE[7], label="Rape")
ax.bar(xb + 0.2, pp.loc["ALL cognizable IPC"], 0.38, color="#b5b5b5", label="All IPC")
ax.set_xticks(xb, BAND_LAB); ax.yaxis.set_major_formatter(PercentFormatter()); ax.legend(fontsize=7); ax.set_title("Age of pending trials (2020)")
region_strip(fig.add_subplot(gs[2, 2]), master.cac_cpp_2022.values, master.region.values, "", "CAC pendency % by region", short=True, size=12)
ax = fig.add_subplot(gs[2, 3]); ax.scatter(h3.disposal_rate_2023, h3.trial_days_2024, s=14, color=PALETTE[0], edgecolor="white", lw=0.5)
ax.plot(xx, a_ + b_ * xx, color=PALETTE[1], lw=1.2); ax.set_title(f"FTSC speed: r = {r3:.2f}")
ax.set_xlabel("FTSC disposal rate %", fontsize=7); ax.set_ylabel("trial days", fontsize=7)
fig.suptitle("Pendency of Crimes against Women & Children - Executive Dashboard", x=0.01, ha="left", fontsize=14, fontweight="bold", color=INK)
savefig(fig, fig_path("t2_09_executive_dashboard.png"), NOTE)

# ======================================================================================
section("6. KEY NUMBERS")
KEY = {"caw_cpp_2016": caw["2016 - CPP"], "caw_cpp_2020": caw["2020 - CPP"], "caw_cvr_2016": caw["2016 - CVR"],
       "caw_cvr_2020": caw["2020 - CVR"], "cac_total_for_trial": int(tot.total_for_trial), "cac_disposed": int(tot.disposed_by_court),
       "cac_pending": int(tot.pending_end), "cac_cpp": float(tot.cpp), "years_to_clear": float(years_to_clear),
       "trial_days_min": float(h3.trial_days_2024.min()), "trial_days_max": float(h3.trial_days_2024.max())}
print(json.dumps(KEY, indent=1, default=float)); keep("key", KEY)
master.round(3).to_csv(os.path.join(PROCESSED, "topic2_state_master.csv")); panel.to_csv(os.path.join(PROCESSED, "topic2_caw_panel_long.csv"), index=False)
dump_results(OUT)
