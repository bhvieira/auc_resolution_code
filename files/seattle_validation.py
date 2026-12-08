"""
Empirical validation of the resolution-discrimination envelope on real
meteorological data: NOAA daily surface observations for Seattle (2012-2015),
distributed in the `vega-datasets` repository as `seattle-weather.csv`.

Task: probabilistic forecast of measurable precipitation on the following day.
The sample is balanced to base rate mu = 1/2, since Theorems 2-3 are stated
for mu = 1/2.  Forecasts are out-of-fold (5-fold cross-fitted) L2-regularised
logistic regressions (scikit-learn defaults, C = 1), which turn out close to
calibrated; panel (a) shows their reliability and panel (c) compares the
score-only Gini AUC (empirical law, n^2 normalisation) with the label-based AUC.

A family of forecasters of varying skill is obtained by degrading the
INFORMATION available to the model (feature subsets, additive feature noise,
smaller training sets).  Discrimination cannot be varied by a monotone warp of
the scores: AUC is rank-invariant, so a warp moves a forecaster horizontally in
the (Var(P), AUC) plane -- which is exactly why an over-sharpened forecaster
eventually leaves the feasible region, although its resolution Var(E[Y|P]) and
its AUC are unchanged.  Panel (d) shows that without calibration Var(P) need
not equal the resolution.  The bootstrap intervals resample days with the
fitted forecasts held fixed, so they are illustrative.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["pdf.fonttype"] = 42  # embed TrueType rather than Type 3 fonts
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

RNG = np.random.default_rng(20240513)
CSV = "https://raw.githubusercontent.com/vega/vega-datasets/main/data/seattle-weather.csv"

# ------------------------------------------------------------------ data
df = pd.read_csv("seattle-weather.csv", parse_dates=["date"]).sort_values("date")
df["rain_tomorrow"] = (df["precipitation"].shift(-1) > 0).astype(float)
doy = df["date"].dt.dayofyear.to_numpy()
df["sin_doy"] = np.sin(2 * np.pi * doy / 365.25)
df["cos_doy"] = np.cos(2 * np.pi * doy / 365.25)
df["precip_lag1"] = df["precipitation"].shift(1)
df["dtemp"] = df["temp_max"] - df["temp_min"]
df = df.dropna().reset_index(drop=True)

FEATURES = ["precipitation", "precip_lag1", "temp_max", "temp_min",
            "dtemp", "wind", "sin_doy", "cos_doy"]
X_all, y_all = df[FEATURES].to_numpy(float), df["rain_tomorrow"].to_numpy(float)

pos, neg = np.where(y_all == 1)[0], np.where(y_all == 0)[0]
k = min(len(pos), len(neg))
keep = np.sort(np.concatenate([RNG.choice(pos, k, replace=False),
                               RNG.choice(neg, k, replace=False)]))
X, y = X_all[keep], y_all[keep]
print(f"balanced sample: n = {len(y)}, base rate = {y.mean():.4f}")

# ------------------------------------------------------------ estimators
def emp_auc(p, y):
    """Tie-corrected Mann-Whitney AUC (uses labels)."""
    r = pd.Series(p).rank(method="average").to_numpy()
    n1, n0 = y.sum(), (1 - y).sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def gini_auc(p):
    """Theorem 1: AUC = 1/2 + E|P1-P2| / (4 mu (1-mu)).  Uses SCORES ONLY."""
    mu, ps = p.mean(), np.sort(p)
    i = np.arange(1, len(ps) + 1)
    delta = 2.0 * np.sum((2 * i - len(ps) - 1) * ps) / len(ps) ** 2
    return 0.5 + delta / (4 * mu * (1 - mu))

def reliability(p, y, nbins=10):
    e = np.unique(np.quantile(p, np.linspace(0, 1, nbins + 1)))
    b = np.clip(np.digitize(p, e[1:-1]), 0, len(e) - 2)
    xs, ys = [], []
    for j in range(len(e) - 1):
        m = b == j
        if m.sum() >= 15:
            xs.append(p[m].mean()); ys.append(y[m].mean())
    return np.array(xs), np.array(ys)

def sharpen(p, kappa):
    """Rank-preserving over/under-confidence: odds^kappa.  AUC is unchanged."""
    p = np.clip(p, 1e-9, 1 - 1e-9)
    o = (p / (1 - p)) ** kappa
    return o / (1 + o)

def oof_scores(feat_idx, noise, train_frac, seed):
    rng = np.random.default_rng(seed)
    Xf = X[:, feat_idx].astype(float)
    if noise > 0:
        Xf = Xf + noise * rng.normal(size=Xf.shape) * Xf.std(0, keepdims=True)
    p = np.full(len(y), np.nan)
    for tr, te in KFold(5, shuffle=True, random_state=seed % 2**31).split(Xf):
        if train_frac < 1.0:
            tr = rng.choice(tr, max(40, int(train_frac * len(tr))), replace=False)
        sc = StandardScaler().fit(Xf[tr])
        lr = LogisticRegression(max_iter=2000).fit(sc.transform(Xf[tr]), y[tr])
        p[te] = lr.predict_proba(sc.transform(Xf[te]))[:, 1]
    return p

# ---------------------------------------------- envelope (Theorems 2 and 3)
def auc_upper(v):
    v = np.asarray(v, float)
    return np.where(v <= 1 / 12, 0.5 + (2 / np.sqrt(3)) * np.sqrt(v),
                    5 / 8 + 3 * v - 6 * v ** 2)

def auc_lower(v):
    v = np.asarray(v, float)
    return 0.5 + 4 * v / (1 + 4 * v)

def delta_upper_mu(mu, v):
    """Maximal Gini mean difference at arbitrary (mu, v): clipped-linear-CDF law."""
    n = 1.0 - mu
    if v <= min(mu, n) ** 2 / 3 + 1e-12:                    # regime A: no atoms
        return (2 / np.sqrt(3)) * np.sqrt(v)
    if mu ** 2 / 3 <= v <= mu * (2 - 3 * mu) / 3 + 1e-12:   # regime B: atom at 0
        return 2 * mu * (mu ** 2 + 9 * v) / (9 * (mu ** 2 + v))
    if n ** 2 / 3 <= v <= n * (2 - 3 * n) / 3 + 1e-12:      # regime B': atom at 1
        return 2 * n * (n ** 2 + 9 * v) / (9 * (n ** 2 + v))
    return (2 * mu - 8 * mu ** 2 + 12 * mu ** 3 - 6 * mu ** 4  # regime C
            + 12 * mu * v - 12 * mu ** 2 * v - 6 * v ** 2)

def auc_upper_mu(mu, v):
    """Exact upper boundary A^+(mu, v) evaluated at the forecaster's own mean score."""
    return 0.5 + delta_upper_mu(mu, v) / (4 * mu * (1 - mu))

def auc_lower_mu(mu, v):
    """Exact lower boundary A^-(mu, v): asymmetric boundary two-point law."""
    m = max(mu, 1 - mu)
    return 0.5 + (2 * v * m / (m ** 2 + v)) / (4 * mu * (1 - mu))

# -------------------------------------------------- family of forecasters
full = np.arange(len(FEATURES))
configs = [(full, s, f) for s in (0.0, 0.5, 1.0, 2.0, 3.5, 6.0) for f in (1.0, 0.3)]
for drop in range(1, 7):
    for rep in range(4):
        configs.append((np.sort(RNG.choice(full, len(FEATURES) - drop, replace=False)), 0.0, 1.0))

rows = []
scores = {}
for j, (mask, noise, frac) in enumerate(configs):
    p = oof_scores(mask, noise, frac, seed=1000 + j)
    scores[j] = p
    rows.append(dict(j=j, var=p.var(), mu=p.mean(), auc_emp=emp_auc(p, y),
                     auc_gini=gini_auc(p), brier=np.mean((p - y) ** 2)))
res = pd.DataFrame(rows)

# Exact distributional check, valid for EVERY forecaster regardless of its mean
# score: the label-free Gini-AUC is a functional of the empirical score law with
# mean mu_hat and variance v_hat, so it must satisfy the arbitrary-mu upper bound
# A^+(mu_hat, v_hat) identically (Theorem on the upper envelope + AUC-Gini identity).
res["A_plus_mu"] = [auc_upper_mu(m, vv) for m, vv in zip(res.mu, res["var"])]
res["gini_ok_mu"] = res.auc_gini <= res.A_plus_mu + 1e-9
print(f"label-free Gini-AUC <= A^+(mu_hat, v_hat) [exact, arbitrary mu]: "
      f"{res.gini_ok_mu.sum()}/{len(res)} of all forecasters")
lower_margin = res.auc_gini - [auc_lower_mu(m, vv) for m, vv in zip(res.mu, res["var"])]
print(f"label-free Gini-AUC >= A^-(mu_hat, v_hat) [exact, arbitrary mu]: "
      f"{(lower_margin >= -1e-9).sum()}/{len(res)} of all forecasters, "
      f"min margin {lower_margin.min():.5f}")

# The balanced envelope is a statement about mu = 1/2.  Out-of-fold scores can
# drift; keep only forecasters whose mean score is within 0.01 of 1/2.
dropped = res[(res.mu - 0.5).abs() >= 0.01]
res = res[(res.mu - 0.5).abs() < 0.01].reset_index(drop=True)
print(f"kept {len(res)} forecasters with |mu - 1/2| < 0.01 "
      f"(dropped {len(dropped)}: mu = {list(dropped.mu.round(3))})")
for r in dropped.itertuples():
    print(f"  dropped forecaster: mu={r.mu:.4f} var={r.var:.4f} AUC_gini={r.auc_gini:.4f}  "
          f"balanced upper={float(auc_upper(r.var)):.4f}  exact A^+(mu,v)={r.A_plus_mu:.4f}")

# Balanced-envelope check on the retained forecasters (approximate, since mu_hat
# is only within 0.01 of 1/2; in regime A the two upper bounds differ only by the
# normalisation 4 mu(1-mu), which makes the balanced check the stricter one).
res["gini_ok"] = ((res.auc_gini <= auc_upper(res["var"]) + 1e-9) &
                  (res.auc_gini >= auc_lower(res["var"]) - 1e-9))
print(f"label-free Gini-AUC inside balanced envelope: {res.gini_ok.sum()}/{len(res)}")
print(f"min (A^+(mu_hat,v) - A^+(1/2,v)) over retained forecasters: "
      f"{(res.A_plus_mu - auc_upper(res['var'])).min():.2e}  (>= 0: balanced check is stricter)")

# Bootstrap CI for the (label-based) empirical AUC.
def boot_ci(p, y, B=400, seed=0):
    rng = np.random.default_rng(seed)
    a = [emp_auc(p[i], y[i]) for i in
         (rng.integers(0, len(y), len(y)) for _ in range(B))]
    return np.percentile(a, [2.5, 97.5])

ci = np.array([boot_ci(scores[int(r.j)], y, seed=int(r.j)) for r in res.itertuples()])
res["lo"], res["hi"] = ci[:, 0], ci[:, 1]
res["inside"] = ((res.auc_emp <= auc_upper(res["var"])) &
                 (res.auc_emp >= auc_lower(res["var"])))
res["ci_consistent"] = ((res.lo <= auc_upper(res["var"])) &
                        (res.hi >= auc_lower(res["var"])))
print(f"empirical AUC point-estimate inside envelope: {res.inside.sum()}/{len(res)}")
print(f"...consistent with envelope within 95% bootstrap CI: "
      f"{res.ci_consistent.sum()}/{len(res)}")
print(f"max |AUC_emp - AUC_gini| = {(res.auc_emp - res.auc_gini).abs().max():.4f}")
print(f"Gini AUC inside the 95% bootstrap CI of the empirical AUC: "
      f"{((res.lo <= res.auc_gini) & (res.auc_gini <= res.hi)).sum()}/{len(res)}")

p_best = scores[0]
print(f"\nbest forecaster: Var={p_best.var():.5f}  mu={p_best.mean():.5f}  "
      f"AUC={emp_auc(p_best, y):.4f}  upper bound={float(auc_upper(p_best.var())):.4f}")

# over-sharpened (rank-preserving) versions: AUC fixed, Var inflated
kappas = np.array([1.0, 1.25, 1.5, 1.75, 2.0, 2.5])
sharp = pd.DataFrame([dict(kappa=kk, var=(ps := sharpen(p_best, kk)).var(),
                           auc=emp_auc(ps, y), mu=ps.mean()) for kk in kappas])
sharp["violates"] = sharp.auc < auc_lower(sharp["var"]) - 1e-12
print("\nover-sharpening path (rank-preserving, so AUC is constant):")
print(sharp.round(4).to_string(index=False))

# --------------------------------------------------------------- figure
fig, ax = plt.subplots(2, 2, figsize=(11.2, 8.6))
p_over = sharpen(p_best, 2.0)

a = ax[0, 0]
a.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
xs, ys = reliability(p_best, y); a.plot(xs, ys, "o-", color="#0072B2", label="fitted forecast")
xs, ys = reliability(p_over, y); a.plot(xs, ys, "s-", color="#D55E00", label=r"over-sharpened ($\kappa=2$)")
a.set_xlabel("forecast probability"); a.set_ylabel("observed rain frequency")
a.set_title("(a) Reliability of the fitted forecast")
a.legend(fontsize=8); a.grid(alpha=.3)

a = ax[0, 1]
a.hist(p_best, bins=25, color="#009E73", edgecolor="white")
a.axvline(p_best.mean(), color="k", ls="--", lw=1, label=fr"$\hat\mu={p_best.mean():.3f}$")
a.set_xlabel("$p$"); a.set_ylabel("count")
a.set_title(r"(b) Marginal law of $P$, full-information forecaster")
a.legend(fontsize=8)

a = ax[1, 0]
lo, hi = 0.5, 0.85
a.plot([lo, hi], [lo, hi], "k--", lw=1, label="$y=x$ (AUC-Gini identity)")
a.scatter(res.auc_gini, res.auc_emp, c=res["var"], cmap="viridis", s=44,
          edgecolors="k", linewidths=.4, label="forecasters")
a.scatter([gini_auc(p_over)], [emp_auc(p_over, y)], marker="s", s=90, color="#D55E00",
          edgecolors="k", zorder=5, label=r"over-sharpened ($\kappa=2$)")
a.set_xlabel(r"label-free estimate  $\frac{1}{2}+\hat\Delta/(4\hat\mu(1-\hat\mu))$")
a.set_ylabel("empirical Mann-Whitney AUC")
a.set_title("(c) AUC-Gini identity: AUC recovered from scores alone")
a.legend(fontsize=8, loc="upper left"); a.grid(alpha=.3)

a = ax[1, 1]
vg = np.linspace(0, 0.25, 400)
a.fill_between(vg, auc_lower(vg), auc_upper(vg), color="grey", alpha=.13, label="feasible region")
a.plot(vg, auc_upper(vg), "--", color="#1b9e77", lw=2, label="upper envelope")
a.plot(vg, auc_lower(vg), "--", color="#d95f02", lw=2, label="lower envelope")
a.errorbar(res["var"], res.auc_emp, yerr=[res.auc_emp - res.lo, res.hi - res.auc_emp],
           fmt="none", ecolor="0.35", elinewidth=.8, capsize=1.6, zorder=4)
a.scatter(res["var"], res.auc_emp, c=res["var"], cmap="viridis", s=44,
          edgecolors="k", linewidths=.4, zorder=5,
          label="forecasters (95% CI)")
a.plot(sharp["var"], sharp.auc, "s--", color="#D55E00", ms=6, lw=1.2, zorder=6,
       label=r"over-sharpening path ($\kappa\uparrow$)")
a.annotate("rank-preserving warp:\nAUC fixed, Var grows\n" + r"$\Rightarrow$ leaves feasible region",
           xy=(float(sharp["var"].iloc[-1]), float(sharp.auc.iloc[-1])),
           xytext=(0.115, 0.925), fontsize=7.5,
           arrowprops=dict(arrowstyle="->", color="#D55E00", lw=1))
a.set_xlim(-.005, .26); a.set_ylim(.45, 1.02)
a.set_xlabel(r"$\mathrm{Var}(P)$  (= resolution if calibrated)"); a.set_ylabel("AUC")
a.set_title("(d) Real forecasters are consistent with the envelope")
a.legend(fontsize=7.5, loc="lower right"); a.grid(alpha=.3)

fig.suptitle("NOAA daily observations, Seattle 2012-2015: probability of rain tomorrow "
             "(balanced sample, $n=%d$)" % len(y), fontsize=11)
fig.tight_layout(rect=[0, 0, 1, .96])
fig.savefig("manuscript/seattle_validation.pdf")
res.to_csv("seattle_results.csv", index=False)
print("\nfigure written")
