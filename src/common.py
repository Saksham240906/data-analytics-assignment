"""
common.py - Shared utilities for both topics.


Contents
--------
1. Reproducibility  : one global random seed (SEED)
2. Console tee      : everything printed is also saved to outputs/<topic>/console_output.txt
                      (so the console output can be printed in the hardcopy report)
3. Entity resolution: canonical State/UT names + MHA Zonal-Council region map
4. Tufte-style matplotlib theme (high data-ink ratio, recessive axes, direct labels)
5. Helper statistics: ECDF, Z-score / Tukey IQR fences, a hand-written Haar wavelet
   transform (PyWavelets is not required) and an entropy-based supervised discretiser.
"""
from __future__ import annotations

import os
import re
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                     # headless rendering (no display needed)
import matplotlib.pyplot as plt

# --------------------------------------------------------------------------------------
# 1. Reproducibility
# --------------------------------------------------------------------------------------
SEED = 12413029
np.random.seed(SEED)
RNG = np.random.default_rng(SEED)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
PROCESSED = os.path.join(ROOT, "data", "processed")
OUTPUTS = os.path.join(ROOT, "outputs")


# --------------------------------------------------------------------------------------
# 2. Console tee  (prints to screen AND to a text file for the printed report)
# --------------------------------------------------------------------------------------
LOG_WIDTH = 120          # console lines are wrapped to this width so they fit the printed A4 report


class Tee:
    """Duplicate stdout into a log file, wrapping over-long lines to LOG_WIDTH characters."""

    def __init__(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.file = open(path, "w", encoding="utf-8")
        self.stdout = sys.stdout
        self.buf = ""

    def _emit(self, line):
        import textwrap
        if len(line) > LOG_WIDTH:
            indent = " " * (len(line) - len(line.lstrip()))
            line = textwrap.fill(line, width=LOG_WIDTH, subsequent_indent=indent + "    ",
                                 break_long_words=True, break_on_hyphens=False)
        self.stdout.write(line + "\n")
        self.file.write(line + "\n")

    def write(self, msg):
        self.buf += msg
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            self._emit(line)

    def flush(self):
        self.stdout.flush()
        self.file.flush()


def section(title: str) -> None:
    """Pretty section banner in the console log."""
    bar = "=" * 88
    print(f"\n{bar}\n{title}\n{bar}")


pd.set_option("display.width", 118)
# Wide DataFrames are printed in column blocks no wider than the printed page.
_df_to_string = pd.DataFrame.to_string
def _to_string_fit(self, *args, **kw):
    kw.setdefault("line_width", 118)
    return _df_to_string(self, *args, **kw)
pd.DataFrame.to_string = _to_string_fit
pd.set_option("display.max_columns", 30)
pd.set_option("display.precision", 3)


# --------------------------------------------------------------------------------------
# 3. Entity resolution - State / UT names and regions
# --------------------------------------------------------------------------------------
# The same State/UT is spelt differently across NCRB tables and Parliament answers
# ("Tamilnadu" vs "Tamil Nadu", "Jammu & Kashmir" vs "Jammu and Kashmir", ...).
# Every source is mapped onto ONE canonical key before any join (schema integration).
ALIASES = {
    "tamilnadu": "Tamil Nadu",
    "jammu & kashmir": "Jammu and Kashmir",
    "jammu and kashmir": "Jammu and Kashmir",
    "andaman & nicobar islands": "Andaman and Nicobar Islands",
    "andaman and nicobar islands": "Andaman and Nicobar Islands",
    "a & n islands": "Andaman and Nicobar Islands",
    "dadra & nagar haveli": "Dadra and Nagar Haveli and Daman and Diu",
    "daman & diu": "Dadra and Nagar Haveli and Daman and Diu",
    "dadra and nagar haveli and daman and diu": "Dadra and Nagar Haveli and Daman and Diu",
    "delhi ut": "Delhi",
    "nct of delhi": "Delhi",
    "orissa": "Odisha",
    "pondicherry": "Puducherry",
}

# Regions follow the Ministry of Home Affairs Zonal Councils (island UTs grouped with South,
# Ladakh with North, Uttarakhand with Central as per the Central Zonal Council).
REGION = {
    "Chandigarh": "North", "Delhi": "North", "Haryana": "North", "Himachal Pradesh": "North",
    "Jammu and Kashmir": "North", "Ladakh": "North", "Punjab": "North", "Rajasthan": "North",
    "Chhattisgarh": "Central", "Madhya Pradesh": "Central", "Uttar Pradesh": "Central",
    "Uttarakhand": "Central",
    "Bihar": "East", "Jharkhand": "East", "Odisha": "East", "West Bengal": "East",
    "Arunachal Pradesh": "North-East", "Assam": "North-East", "Manipur": "North-East",
    "Meghalaya": "North-East", "Mizoram": "North-East", "Nagaland": "North-East",
    "Sikkim": "North-East", "Tripura": "North-East",
    "Goa": "West", "Gujarat": "West", "Maharashtra": "West",
    "Dadra and Nagar Haveli and Daman and Diu": "West",
    "Andhra Pradesh": "South", "Karnataka": "South", "Kerala": "South", "Tamil Nadu": "South",
    "Telangana": "South", "Puducherry": "South", "Lakshadweep": "South",
    "Andaman and Nicobar Islands": "South",
}
UTS = {"Andaman and Nicobar Islands", "Chandigarh", "Dadra and Nagar Haveli and Daman and Diu",
       "Delhi", "Jammu and Kashmir", "Ladakh", "Lakshadweep", "Puducherry"}


def canon_state(name: str) -> str:
    """Return the canonical State/UT name (entity resolution)."""
    s = re.sub(r"\s+", " ", str(name)).strip()
    key = s.lower()
    if key in ALIASES:
        return ALIASES[key]
    return s.title().replace(" And ", " and ")


def drop_total_rows(df: pd.DataFrame, sl_col: str) -> pd.DataFrame:
    """NCRB tables embed sub-total rows ('Total State (S)', 'Total All India' ...).
    They are removed from the unit-level data (they are kept separately for auditing)."""
    mask = df[sl_col].astype(str).str.contains("total", case=False)
    return df.loc[~mask].copy()


# --------------------------------------------------------------------------------------
# 4. Tufte-style theme
# --------------------------------------------------------------------------------------
# Validated categorical palette (fixed order, never cycled) - see dataviz reference palette.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK = "#191919"
INK2 = "#666666"
GRID = "#e6e6e6"
SEQ_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
REGION_ORDER = ["North", "Central", "East", "North-East", "West", "South"]
REGION_COLOR = dict(zip(REGION_ORDER, PALETTE[:6]))


def tufte_style() -> None:
    """Maximise data-ink: no top/right spines, thin light axes, no chart junk.
    Uses Fira Sans when it is installed (falls back to DejaVu Sans elsewhere)."""
    import glob
    from matplotlib import font_manager
    for f in glob.glob("/usr/share/fonts/truetype/google-fonts/ofl/firasans/FiraSans-*.ttf"):
        font_manager.fontManager.addfont(f)
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 300,            # high-resolution exports
        "font.family": ["Fira Sans", "DejaVu Sans"], "font.size": 9,
        "axes.edgecolor": INK2, "axes.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelcolor": INK2, "axes.labelsize": 8.5,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.6,
        "legend.frameon": False, "legend.fontsize": 8,
        "axes.prop_cycle": matplotlib.cycler(color=PALETTE),
        "lines.linewidth": 2.0,
    })


def savefig(fig, path: str, note: str | None = None) -> str:
    """Save a figure at 300 dpi (PNG) with an optional source note at the bottom."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if note:
        # place the note BELOW the lowest drawn element (labels, legends) so it never overlaps
        renderer = fig.canvas.get_renderer()
        bb = fig.get_tightbbox(renderer)                     # inches
        W, H = fig.get_figwidth(), fig.get_figheight()
        fig.text(bb.x0 / W, (bb.y0 - 0.08) / H, note, fontsize=6.5, color=INK2, ha="left", va="top")
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [figure saved] {os.path.relpath(path, ROOT)}")
    return path


# --------------------------------------------------------------------------------------
# 5. Helper statistics
# --------------------------------------------------------------------------------------
def ecdf(x):
    """Empirical cumulative distribution function -> (sorted x, F(x))."""
    x = np.sort(np.asarray(x, dtype=float))
    return x, np.arange(1, len(x) + 1) / len(x)


def zscore_outliers(s: pd.Series, thr: float = 3.0) -> pd.Series:
    """|z| > thr  -> outlier  (z = (x - mean) / std)."""
    z = (s - s.mean()) / s.std(ddof=0)
    return z.abs() > thr


def tukey_fences(s: pd.Series, k: float = 1.5):
    """Tukey IQR fences: [Q1 - k*IQR, Q3 + k*IQR]. Returns (low, high, mask)."""
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - k * iqr, q3 + k * iqr
    return lo, hi, (s < lo) | (s > hi)


def haar_dwt(x):
    """Full multilevel Haar discrete wavelet transform (orthonormal, length must be 2^k).
    Returns coefficient vector [approx | details(coarse -> fine)]."""
    x = np.asarray(x, dtype=float).copy()
    n = len(x)
    assert n & (n - 1) == 0, "length must be a power of 2"
    out = x.copy()
    length = n
    while length > 1:
        half = length // 2
        a = (out[0:length:2] + out[1:length:2]) / np.sqrt(2)   # averages (low-pass)
        d = (out[0:length:2] - out[1:length:2]) / np.sqrt(2)   # differences (high-pass)
        out[:half], out[half:length] = a, d
        length = half
    return out


def haar_idwt(c):
    """Inverse of haar_dwt."""
    c = np.asarray(c, dtype=float).copy()
    n = len(c)
    length = 1
    while length < n:
        a, d = c[:length].copy(), c[length:2 * length].copy()
        rec = np.empty(2 * length)
        rec[0::2] = (a + d) / np.sqrt(2)
        rec[1::2] = (a - d) / np.sqrt(2)
        c[:2 * length] = rec
        length *= 2
    return c


def pad_pow2(x):
    """Zero-pad a vector up to the next power of two (needed by the Haar transform)."""
    n = 1
    while n < len(x):
        n *= 2
    return np.concatenate([np.asarray(x, float), np.zeros(n - len(x))])


def entropy(y):
    _, c = np.unique(y, return_counts=True)
    p = c / c.sum()
    return -(p * np.log2(p)).sum()


def entropy_split_points(x, y, max_bins: int = 3):
    """Supervised (entropy / information-gain) discretisation, top-down.
    Greedily picks the cut that maximises information gain w.r.t. the class label y,
    recursing until `max_bins` intervals exist. Returns sorted cut points."""
    x, y = np.asarray(x, float), np.asarray(y)
    cuts = []

    def best_cut(idx):
        xs, ys = x[idx], y[idx]
        order = np.argsort(xs)
        xs, ys = xs[order], ys[order]
        base, best = entropy(ys), (0, None)
        for i in range(1, len(xs)):
            if xs[i] == xs[i - 1]:
                continue
            left, right = ys[:i], ys[i:]
            gain = base - (len(left) * entropy(left) + len(right) * entropy(right)) / len(ys)
            if gain > best[0]:
                best = (gain, (xs[i] + xs[i - 1]) / 2)
        return best

    segments = [np.arange(len(x))]
    while len(cuts) < max_bins - 1:
        cands = [(best_cut(seg), k) for k, seg in enumerate(segments) if len(seg) > 3]
        cands = [c for c in cands if c[0][1] is not None]
        if not cands:
            break
        (gain, cut), k = max(cands, key=lambda c: c[0][0])
        seg = segments.pop(k)
        segments += [seg[x[seg] <= cut], seg[x[seg] > cut]]
        cuts.append(cut)
    return sorted(cuts)


def write_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)
    print(f"  [json saved] {os.path.relpath(path, ROOT)}")


# --------------------------------------------------------------------------------------
# 6. Collision-free labelling & shared PCA figure
# --------------------------------------------------------------------------------------
def place_labels(ax, xs, ys, labels, fontsize=7, color=INK, avoid_points=True, extra_xy=None, radius=6, extra_radius=5):
    """Greedy, collision-free text labels for scatter points.
    For each point, candidate offsets are tried at increasing distance and in 8 directions;
    a candidate is accepted only if its text box overlaps no previously placed label, no
    data marker and stays inside the axes. A thin leader line is drawn for distant labels."""
    from matplotlib.transforms import Bbox
    fig = ax.figure
    ax.set_xlim(ax.get_xlim()); ax.set_ylim(ax.get_ylim())      # freeze limits
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    axbox = ax.get_window_extent(r)
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    disp = ax.transData.transform(np.c_[xs, ys])
    pt_boxes = [Bbox.from_extents(px - radius, py - radius, px + radius, py + radius) for px, py in disp]
    if extra_xy is not None and len(extra_xy):                 # other obstacles (e.g. arrow shafts)
        ex = ax.transData.transform(np.asarray(extra_xy, float))
        obstacles = [Bbox.from_extents(px - extra_radius, py - extra_radius, px + extra_radius, py + extra_radius)
                     for px, py in ex]
    else:
        obstacles = []
    placed = []
    dirs = [(1, 1), (1, -1), (-1, 1), (-1, -1), (0, 1), (0, -1), (1, 0), (-1, 0)]
    for i, (x, y, lab) in enumerate(zip(xs, ys, labels)):
        ok = False
        for dist in (5, 11, 18, 27, 38, 52):
            for dx, dy in dirs:
                ha = "left" if dx > 0 else ("right" if dx < 0 else "center")
                va = "bottom" if dy > 0 else ("top" if dy < 0 else "center")
                arrow = dict(arrowstyle="-", color=INK2, lw=0.4) if dist >= 11 else None
                ann = ax.annotate(lab, (x, y), xytext=(dx * dist, dy * dist), textcoords="offset points",
                                  ha=ha, va=va, fontsize=fontsize, color=color, arrowprops=arrow, zorder=5)
                bb = ann.get_window_extent(r).expanded(1.04, 1.12)
                inside = (bb.x0 >= axbox.x0 and bb.x1 <= axbox.x1 and bb.y0 >= axbox.y0 and bb.y1 <= axbox.y1)
                clash = any(bb.overlaps(p) for p in placed) or \
                    (avoid_points and any(bb.overlaps(p) for j, p in enumerate(pt_boxes) if j != i)) or \
                    any(bb.overlaps(o) for o in obstacles)
                if inside and not clash:
                    placed.append(bb); ok = True
                    break
                ann.remove()
            if ok:
                break
        if not ok:                                   # last resort: smallest offset, still inside axes
            ann = ax.annotate(lab, (x, y), xytext=(4, 4), textcoords="offset points", fontsize=fontsize, color=color)
            placed.append(ann.get_window_extent(r))


def pca_figure(ev, scores, load, index, regions, path, note, n_labels=8):
    """Three-panel PCA figure: scree | State scores (coloured by region) | loading vectors.
    Loadings are drawn in their own panel so arrows never cross the State labels."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), gridspec_kw={"width_ratios": [0.8, 1.3, 1.0]})
    ax = axes[0]
    ax.bar(ev.index, ev.values * 100, color=PALETTE[0], width=0.6)
    ax.plot(ev.index, ev.cumsum() * 100, color=INK, lw=1.2, marker="o", ms=4)
    ax.axhline(90, color=INK2, ls=":", lw=1)
    ax.text(len(ev) - 1, 92, "90%", ha="right", fontsize=7, color=INK2)
    ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter()); ax.set_ylim(0, 105)
    ax.tick_params(axis="x", labelsize=7)
    ax.set_title("Scree: variance explained", pad=16)
    ax = axes[1]
    for reg in REGION_ORDER:
        m = (np.asarray(regions) == reg)
        ax.scatter(scores[m, 0], scores[m, 1], s=30, color=REGION_COLOR[reg], label=reg, edgecolor="white", lw=0.7, zorder=3)
    ax.axhline(0, color=GRID, lw=0.8, zorder=0); ax.axvline(0, color=GRID, lw=0.8, zorder=0)
    pad = 0.15 * np.ptp(scores[:, :2], axis=0)
    ax.set_xlim(scores[:, 0].min() - pad[0], scores[:, 0].max() + pad[0])
    ax.set_ylim(scores[:, 1].min() - pad[1], scores[:, 1].max() + pad[1])
    dist = np.hypot(scores[:, 0], scores[:, 1])
    idx = np.argsort(dist)[::-1][:n_labels]
    short = [str(index[i]).replace("Dadra and Nagar Haveli and Daman and Diu", "DNH & DD")
             .replace(" (incl. Ladakh)", " + Ladakh") for i in idx]
    place_labels(ax, scores[idx, 0], scores[idx, 1], short, fontsize=6.8, extra_xy=scores[:, :2])
    ax.set_xlabel(f"PC1 ({ev.iloc[0]*100:.0f}%)"); ax.set_ylabel(f"PC2 ({ev.iloc[1]*100:.0f}%)")
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=6, handletextpad=0.1,
              columnspacing=0.8)
    ax.set_title("State/UT scores (8 most extreme labelled)", pad=16)
    ax = axes[2]
    order = load.PC1.sort_values().index
    yy = np.arange(len(order))
    ax.hlines(yy, load.loc[order, ["PC1", "PC2"]].min(axis=1), load.loc[order, ["PC1", "PC2"]].max(axis=1),
              color=GRID, lw=2, zorder=1)
    ax.scatter(load.loc[order, "PC1"], yy, s=34, color=PALETTE[0], label="PC1", zorder=3, edgecolor="white", lw=0.6)
    ax.scatter(load.loc[order, "PC2"], yy, s=34, color=PALETTE[1], marker="D", label="PC2", zorder=3,
               edgecolor="white", lw=0.6)
    ax.axvline(0, color=INK2, lw=0.6)
    ax.set_yticks(yy, [f.replace("_", " ") for f in order], fontsize=7)
    lim = np.abs(load.values).max() * 1.15
    ax.set_xlim(-lim, lim); ax.set_xlabel("loading")
    ax.legend(fontsize=7, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, borderaxespad=0.2)
    ax.set_title("Variable loadings", pad=16)
    fig.subplots_adjust(wspace=0.62)
    return savefig(fig, path, note)


def vline_xy(ax, x, n=40):
    """Sample points along a vertical reference line (used as label obstacles)."""
    lo, hi = ax.get_ylim()
    return [(x, y) for y in np.linspace(lo, hi, n)]


# --------------------------------------------------------------------------------------
# 7. Shared analysis & chart helpers (used identically by both topics)
# --------------------------------------------------------------------------------------
RESULTS = {}                       # key result tables/scalars -> outputs/<topic>/results.json


def keep(name, obj):
    """Store a result (DataFrame, Series or scalar) for the report builder."""
    if isinstance(obj, pd.DataFrame):
        obj = {"columns": [str(c) for c in obj.columns], "index": [str(i) for i in obj.index],
               "data": obj.astype(object).where(obj.notna(), None).values.tolist()}
    elif isinstance(obj, pd.Series):
        obj = {str(k): (None if pd.isna(v) else v) for k, v in obj.items()}
    RESULTS[name] = obj
    return obj


def dump_results(out_dir):
    write_json(RESULTS, os.path.join(out_dir, "results.json"))


def masking_experiment(M, frac=0.15):
    """Hide `frac` of the KNOWN cells of matrix M (seeded), re-impute them with four methods
    and return RMSE / MAE per method - an honest test of imputation accuracy."""
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
    from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
    from sklearn.linear_model import LinearRegression
    M = np.asarray(M, float).copy()
    known = np.argwhere(~np.isnan(M))
    hide = known[np.random.default_rng(SEED).choice(len(known), int(frac * len(known)), replace=False)]
    truth = M[hide[:, 0], hide[:, 1]].copy()
    M[hide[:, 0], hide[:, 1]] = np.nan
    imps = {"Mean": SimpleImputer(strategy="mean"), "Median": SimpleImputer(strategy="median"),
            "k-NN (k=5)": KNNImputer(n_neighbors=5),
            "Regression (iterative)": IterativeImputer(estimator=LinearRegression(), random_state=SEED, max_iter=20)}
    rows = []
    for name, imp in imps.items():
        pred = imp.fit_transform(M)[hide[:, 0], hide[:, 1]]
        rows.append({"method": name, "RMSE": float(np.sqrt(np.mean((pred - truth) ** 2))),
                     "MAE": float(np.mean(np.abs(pred - truth)))})
    print(f"{len(hide)} of {len(known)} known cells hidden (seeded) and re-imputed:")
    res = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
    print(res.round(3).to_string(index=False))
    return res, imps


def plot_imputation(res, xlabel, title, path, note):
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    y = np.arange(len(res))
    ax.hlines(y, 0, res.RMSE, color=GRID, lw=6)
    ax.plot(res.RMSE, y, "o", color=PALETTE[0], ms=8)
    for yi, v in zip(y, res.RMSE):
        ax.text(v + res.RMSE.max() * 0.04, yi, f"{v:.2f}", va="center", fontsize=8)
    ax.set_xlim(0, res.RMSE.max() * 1.15)
    ax.set_yticks(y, res.method); ax.invert_yaxis()
    ax.set_xlabel(xlabel); ax.set_title(title)
    savefig(fig, path, note)


def outlier_table(series_dict):
    """Z-score (|z|>2, |z|>3) and Tukey-fence outliers for each named Series."""
    rows = []
    for lab, s in series_dict.items():
        s = s.dropna()
        lo, hi, tk = tukey_fences(s)
        rows.append({"variable": lab, "n": len(s), "|z|>3": ", ".join(s.index[zscore_outliers(s, 3)]) or "-",
                     "|z|>2": ", ".join(s.index[zscore_outliers(s, 2)]) or "-",
                     "Tukey fences": f"[{lo:,.1f}, {hi:,.1f}]", "Tukey outliers": ", ".join(s.index[tk]) or "-"})
    df = pd.DataFrame(rows)
    print(df.to_string(index=False, max_colwidth=48))
    return df


def outlier_strip(ax, s, title, xlabel, sd_line=False):
    """1-D jittered strip with Tukey fences (and optional mean + 2 SD); flagged points labelled."""
    s = s.dropna().sort_values()
    lo, hi, tk = tukey_fences(s)
    z = (s - s.mean()) / s.std(ddof=0)
    jit = np.random.uniform(-0.22, 0.22, len(s))
    ax.scatter(s, jit, s=24, color=np.where(tk, PALETTE[7], PALETTE[0]), edgecolor="white", lw=0.7, zorder=3)
    lines = [lo, hi] + ([s.mean() + 2 * s.std(ddof=0)] if sd_line else [])
    for i, v in enumerate(lines):
        ax.axvline(v, color=PALETTE[1] if i == 2 else INK2, ls="--" if i == 2 else ":", lw=1)
    ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_ylim(-0.6, 0.6)
    flag = (tk | ((z.abs() > 2) if sd_line else tk)).values
    obst = list(zip(s.values, jit)) + [p for v in lines for p in vline_xy(ax, v)]
    place_labels(ax, s.values[flag], jit[flag], list(s.index[flag]), fontsize=7, extra_xy=obst)
    leg = "dotted = Tukey fences (1.5 IQR)" + ("; dashed = mean + 2 SD" if sd_line else "") + "; red = beyond a fence"
    ax.set_title(title); ax.set_xlabel(f"{xlabel}\n{leg}", fontsize=7.5)


def redundancy(df):
    """Pearson correlation matrix + list of the most correlated attribute pairs."""
    corr = df.corr(method="pearson")
    pairs = (corr.where(np.triu(np.ones(corr.shape), 1).astype(bool)).stack().rename("r").reset_index()
             .rename(columns={"level_0": "attribute A", "level_1": "attribute B"})
             .assign(abs_r=lambda d: d.r.abs()).sort_values("abs_r", ascending=False).drop(columns="abs_r"))
    print("Most correlated attribute pairs:\n", pairs.head(8).round(3).to_string(index=False))
    return corr, pairs


def corr_heatmap(corr, title, path, note):
    from matplotlib.colors import LinearSegmentedColormap
    div = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f59b9b", "#c42a2b"])
    fig, ax = plt.subplots(figsize=(7.8, 6.4))
    im = ax.imshow(corr.values, cmap=div, vmin=-1, vmax=1)
    lab = [c.replace("_", " ") for c in corr.columns]
    ax.set_xticks(range(len(lab)), lab, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(len(lab)), lab, fontsize=7)
    for i in range(len(lab)):
        for j in range(len(lab)):
            v = corr.values[i, j]
            if i != j and abs(v) >= 0.4:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6, color="white" if abs(v) > 0.7 else INK)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.colorbar(im, ax=ax, shrink=0.6).outline.set_visible(False)
    ax.set_title(title)
    savefig(fig, path, note)


def chi_square(ct, label):
    """Chi-square test of independence with Cramer's V (effect size)."""
    from scipy import stats
    chi2, p, dof, exp = stats.chi2_contingency(ct)
    v = float(np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1))))
    print(f"{label}: chi2 = {chi2:,.2f}, dof = {dof}, p = {p:.3g}, Cramer's V = {v:.3f};"
          f" {(exp < 5).mean()*100:.0f}% of expected counts < 5")
    return {"chi2": float(chi2), "dof": int(dof), "p": float(p), "cramers_v": v, "small_expected_pct": float((exp < 5).mean() * 100)}


def anova(groups, label):
    """One-way ANOVA with eta^2 effect size and its two assumption checks / robust alternative."""
    from scipy import stats
    groups = [np.asarray(g, float) for g in groups if len(g) > 0]
    F, p = stats.f_oneway(*groups)
    allv = np.concatenate(groups)
    eta2 = sum(len(g) * (g.mean() - allv.mean()) ** 2 for g in groups) / ((allv - allv.mean()) ** 2).sum()
    lev, kw = stats.levene(*groups).pvalue, stats.kruskal(*groups).pvalue
    print(f"{label}: F = {F:.3f}, p = {p:.3g}, eta^2 = {eta2:.3f}; Levene p = {lev:.3f}; Kruskal-Wallis p = {kw:.3g}")
    return {"F": float(F), "p": float(p), "eta2": float(eta2), "levene_p": float(lev), "kruskal_p": float(kw)}


def leakage_comparison(X, y, pipe, leaky_X, cv, extra=None):
    """Honest Pipeline CV vs (a) preprocessing fitted before the split and (b) a leaked feature."""
    from sklearn.model_selection import cross_val_score
    from sklearn.base import clone
    steps = pipe.steps
    pre = Pipeline_(steps[:-1]).fit_transform(X)               # WRONG: fitted on every row
    rows = [("Leakage-free Pipeline (preprocessing inside each fold)", cross_val_score(pipe, X, y, cv=cv, scoring="balanced_accuracy"))]
    for name, est, XX in (extra or []):
        rows.append((name, cross_val_score(est, XX, y, cv=cv, scoring="balanced_accuracy")))
    rows += [("LEAKY: imputer/scaler fitted on all rows before CV",
              cross_val_score(clone(steps[-1][1]), pre, y, cv=cv, scoring="balanced_accuracy")),
             ("LEAKY: target-derived feature included", cross_val_score(pipe, leaky_X, y, cv=cv, scoring="balanced_accuracy"))]
    tab = pd.DataFrame({"setup": [r[0] for r in rows], "balanced_accuracy": [r[1].mean() for r in rows],
                        "sd": [r[1].std() for r in rows]})
    print(tab.round(3).to_string(index=False))
    return tab


def Pipeline_(steps):
    from sklearn.pipeline import Pipeline
    from sklearn.base import clone
    return Pipeline([(n, clone(s)) for n, s in steps])


def haar_compress(profiles, keeps=(2, 3, 4, 8), store=4):
    """Haar-DWT each row (zero-padded to 2^k), keep the k largest coefficients, reconstruct.
    Returns a table of energy retained / RMSE per k, and the reconstructions for k = `store`."""
    rows, rec = [], {}
    for k in keeps:
        err, energy = [], []
        for idx, v in profiles.iterrows():
            v = np.asarray(v, float)
            c = haar_dwt(pad_pow2(v))
            if np.allclose(c, 0):
                continue
            ck = np.where(np.abs(c) >= np.sort(np.abs(c))[-k], c, 0)
            r = haar_idwt(ck)[:len(v)]
            err.append(np.sqrt(np.mean((r - v) ** 2))); energy.append((ck ** 2).sum() / (c ** 2).sum())
            if k == store:
                rec[idx] = r
        rows.append({"coefficients_kept": k, "compression": f"{len(pad_pow2(v))/k:.1f}:1",
                     "energy_retained_%": np.mean(energy) * 100, "mean_RMSE": np.mean(err), "max_RMSE": np.max(err)})
    tab = pd.DataFrame(rows)
    print(tab.round(4).to_string(index=False))
    return tab, rec


def kmeans_typology(X, kmin=3, kmax=6):
    """Robust-scale, choose k by silhouette, return labels and cluster-median prototypes."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import RobustScaler
    Z = RobustScaler().fit_transform(X)
    sil = {k: silhouette_score(Z, KMeans(k, n_init=20, random_state=SEED).fit_predict(Z)) for k in range(kmin, kmax + 1)}
    k = max(sil, key=sil.get)
    lab = KMeans(k, n_init=20, random_state=SEED).fit_predict(Z)
    proto = X.groupby(lab).median().round(1)
    proto["n"] = np.bincount(lab)
    proto["members"] = [", ".join(X.index[lab == c]) for c in range(k)]
    print("silhouette by k:", {kk: round(v, 3) for kk, v in sil.items()}, f"-> k = {k}")
    print(proto.to_string(max_colwidth=70))
    return lab, proto, sil


def stratified_vs_srs(df, strata, value, frac=0.4):
    """Proportional stratified sample vs simple random sample of the same size."""
    st = df.groupby(strata).sample(frac=frac, random_state=SEED)
    srs = df.sample(n=len(st), random_state=SEED)
    tab = pd.DataFrame({"population": df[strata].value_counts(normalize=True),
                        "stratified": st[strata].value_counts(normalize=True),
                        "simple_random": srs[strata].value_counts(normalize=True)}).round(3)
    tab.loc["mean of " + value] = [df[value].mean(), st[value].mean(), srs[value].mean()]
    print(f"n = {len(st)} of {len(df)}\n" + tab.round(3).to_string())
    return tab


def region_strip(ax, values, regions, ylabel, title, log=False, short=False, size=18):
    """Dot strip per region with median bar and a light violin (stratification view)."""
    for i, reg in enumerate(REGION_ORDER):
        g = np.asarray(values[np.asarray(regions) == reg], float)
        g = np.log10(1 + g) if log else g
        if len(g) > 1:
            vp = ax.violinplot([g], positions=[i], widths=0.75, showextrema=False)
            for b in vp["bodies"]:
                b.set(facecolor=REGION_COLOR[reg], alpha=0.22, edgecolor="none")
        ax.scatter(np.full(len(g), i) + np.random.uniform(-0.12, 0.12, len(g)), g, s=size,
                   color=REGION_COLOR[reg], edgecolor="white", lw=0.6, zorder=3)
        ax.hlines(np.median(g), i - 0.25, i + 0.25, color=INK, lw=1.5, zorder=4)
    ax.set_xticks(range(6), ["N", "C", "E", "NE", "W", "S"] if short else REGION_ORDER)
    if log:
        log_ticks(ax, "y")
    ax.set_ylabel(ylabel); ax.set_title(title)


TICKV = [0, 10, 100, 1000, 10000]


def log_ticks(ax, which="y"):
    """Ticks at log10(1+v) for round values v, labelled with v."""
    pos, lab = [np.log10(1 + v) for v in TICKV], [f"{v:,}" for v in TICKV]
    (ax.set_yticks if which == "y" else ax.set_xticks)(pos, lab)


def distribution_panels(series_by_year, xlabel, path, note, log=False, hist_years=None):
    """Histogram, ECDF, box and violin plot of one variable across years (2 x 2 panel)."""
    years = list(series_by_year)
    data = [np.log10(1 + s.dropna().values) if log else s.dropna().values for s in series_by_year.values()]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.8)); fig.subplots_adjust(hspace=0.45)
    ax = axes[0, 0]
    hy = hist_years or [years[0], years[-1]]
    edges = np.histogram_bin_edges(np.concatenate(data), bins=10)
    w = (edges[1] - edges[0]) / (len(hy) + 0.5)
    for i, yr in enumerate(hy):
        cnt, _ = np.histogram(data[years.index(yr)], bins=edges)
        ax.bar(edges[:-1] + w * (i + 0.25), cnt, width=w * 0.95, align="edge", color=PALETTE[i], label=str(yr))
    ax.legend(); ax.set_ylabel("States/UTs"); ax.set_xlabel(xlabel); ax.set_title(f"Histogram: {' vs '.join(map(str, hy))}")
    ax = axes[0, 1]
    for i, (yr, d) in enumerate(zip(years, data)):
        x, f = ecdf(d); ax.step(x, f, where="post", color=SEQ_BLUE[2 + i * (4 // max(1, len(years) - 1))], lw=1.6, label=str(yr))
    ax.legend(fontsize=7, loc="upper left"); ax.set_xlabel(xlabel); ax.set_ylabel("F(x)"); ax.set_title("ECDF by year")
    ax = axes[1, 0]
    bp = ax.boxplot(data, tick_labels=[str(y) for y in years], widths=0.45, patch_artist=True, medianprops=dict(color=INK))
    for b in bp["boxes"]:
        b.set(facecolor="#cce3fd", edgecolor=PALETTE[0])
    ax.set_title("Box plot (Tukey whiskers)")
    ax = axes[1, 1]
    vp = ax.violinplot(data, showmedians=True, widths=0.7)
    for b in vp["bodies"]:
        b.set(facecolor=PALETTE[0], alpha=0.35, edgecolor=PALETTE[0])
    for k in ("cbars", "cmins", "cmaxes", "cmedians"):
        vp[k].set(color=INK2, lw=0.8)
    ax.set_xticks(range(1, len(years) + 1), [str(y) for y in years]); ax.set_title("Violin plot (density + median)")
    if log:
        for a in (axes[0, 0], axes[0, 1]):
            log_ticks(a, "x")
        for a in (axes[1, 0], axes[1, 1]):
            log_ticks(a, "y")
    savefig(fig, path, note)


def kpi_row(fig, gs_row, kpis):
    """Headline numbers across the top of a dashboard."""
    for i, (big, small) in enumerate(kpis):
        ax = fig.add_subplot(gs_row[i]); ax.axis("off")
        ax.text(0, 0.55, big, fontsize=22, fontweight="bold", color=INK, transform=ax.transAxes)
        ax.text(0, -0.35, small, fontsize=8.5, color=INK2, transform=ax.transAxes)


def hbar(ax, labels, values, fmt, title, color=PALETTE[0]):
    """Horizontal bars with direct value labels and no x-axis (Tufte)."""
    ax.barh(labels, values, color=color, height=0.6)
    pad = max(values) * 0.01
    for i, v in enumerate(values):
        ax.text(v + pad, i, fmt(v), va="center", fontsize=7)
    ax.set_xticks([]); ax.spines["bottom"].set_visible(False); ax.set_title(title)
