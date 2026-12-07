"""
A calibration test from (Var(P), AUC): implementation and demonstration.

Two levels:
(1) Envelope certificate -- population logic: calibration implies the point
    (Var(P), AUC) lies inside the feasible region R(mu); a point outside
    certifies miscalibration.  At mu = 1/2 this inverts to a closed-form
    bracket for Var(P) given AUC:
        v_min(A) <= Var(P) <= v_max(A),
        v_max(A) = d/(4(1-d)),                      d := AUC - 1/2,
        v_min(A) = 3 d^2/4            if AUC <= 5/6,
                 = 1/4 - sqrt(3-6d)/6 if AUC  > 5/6.
(2) Conditional Monte-Carlo test -- under H0 (calibration) with i.i.d. pairs,
    conditional on the scores p_1..p_n the labels are independent
    Bernoulli(p_i), so the conditional null law of the empirical AUC is
    exactly simulable.  Statistic: D = AUC_emp - AUC_Gini (the identity of
    Theorem 1); two-sided p-value from B resampled label vectors.  Because the
    AUC is undefined for a one-class label vector, the null is additionally
    conditioned on 0 < sum(Y_i) < n and sampled by rejection.  The test is
    finite-sample valid when the score vector is fixed independently of the
    evaluation labels; for cross-fitted scores (as below) it is approximate.

Demonstration: a refit of the full-information Seattle forecaster of
seattle_validation.py (same balanced sample, but a different random assignment
of days to the five folds, so AUC and Var(P) differ slightly), distorted by the
rank-preserving map p -> p^k / (p^k + (1-p)^k).  k = 1 is the (approximately
calibrated) original; k > 1 sharpens; k < 1 shrinks.  AUC is invariant in k.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

RNG = np.random.default_rng(20240513)

# ---------------------------------------------------------------- data (as in seattle_validation.py)
df = pd.read_csv("seattle-weather.csv", parse_dates=["date"]).sort_values("date")
df["rain_tomorrow"] = (df["precipitation"].shift(-1) > 0).astype(float)
doy = df["date"].dt.dayofyear.to_numpy()
df["sin_doy"] = np.sin(2*np.pi*doy/365.25); df["cos_doy"] = np.cos(2*np.pi*doy/365.25)
df["precip_lag1"] = df["precipitation"].shift(1); df["dtemp"] = df["temp_max"]-df["temp_min"]
df = df.dropna().reset_index(drop=True)
FEATURES = ["precipitation","precip_lag1","temp_max","temp_min","dtemp","wind","sin_doy","cos_doy"]
X_all, y_all = df[FEATURES].to_numpy(float), df["rain_tomorrow"].to_numpy(float)
pos, neg = np.where(y_all==1)[0], np.where(y_all==0)[0]
k = min(len(pos), len(neg))
keep = np.sort(np.concatenate([RNG.choice(pos,k,replace=False), RNG.choice(neg,k,replace=False)]))
X, y = X_all[keep], y_all[keep]

p = np.full(len(y), np.nan)
for tr, te in KFold(5, shuffle=True, random_state=0).split(X):
    sc = StandardScaler().fit(X[tr])
    lr = LogisticRegression(max_iter=2000).fit(sc.transform(X[tr]), y[tr])
    p[te] = lr.predict_proba(sc.transform(X[te]))[:, 1]

# ---------------------------------------------------------------- statistics
def emp_auc(p, y):
    r = pd.Series(p).rank(method="average").to_numpy()
    n1, n0 = y.sum(), (1-y).sum()
    return (r[y==1].sum() - n1*(n1+1)/2) / (n1*n0)

def gini_auc(p):
    mu, ps = p.mean(), np.sort(p)
    i = np.arange(1, len(ps)+1)
    delta = 2.0*np.sum((2*i-len(ps)-1)*ps)/len(ps)**2
    return 0.5 + delta/(4*mu*(1-mu))

# ------------------------------------------------- (1) envelope bracket at mu = 1/2
def v_bracket(auc):
    """Feasible [v_min, v_max] for Var(P) given AUC, under calibration at mu=1/2."""
    d = auc - 0.5
    v_max = d/(4*(1-d))
    v_min = 0.75*d**2 if auc <= 5/6 else 0.25 - np.sqrt(3-6*d)/6
    return v_min, v_max

def envelope_verdict(p, y):
    A = emp_auc(p, y); v = p.var()
    lo, hi = v_bracket(A)
    if v < lo:  return A, v, lo, hi, "outside (above upper envelope): underconfident"
    if v > hi:  return A, v, lo, hi, "outside (below lower envelope): overconfident"
    return A, v, lo, hi, "inside"

# ------------------------------------------------- (2) exact conditional MC test
def conditional_calibration_test(p, y, B=4000, seed=1):
    """Conditional Monte-Carlo test of H0: Y_i | p_i ~ Bern(p_i) independently.

    Statistic D = AUC_emp - AUC_Gini (Theorem 1 identity).  Conditional on the
    scores, AUC_Gini is a constant, so the test locates the observed AUC within
    its conditional null distribution.  Because AUC is defined only when both
    classes occur, inference is conditioned on 0 < sum(Y_i) < n and one-class
    draws are rejected (never assigned an artificial statistic value).  The
    test is finite-sample valid when p is fixed independently of y; it is NOT
    exact for a jointly cross-fitted score vector.
    Returns (D_obs, two-sided p-value)."""
    p = np.asarray(p, float); y = np.asarray(y, float)
    if not (0 < y.sum() < len(y)):
        raise ValueError("AUC requires both classes in the observed sample")
    rng = np.random.default_rng(seed)
    A_gini = gini_auc(p)
    D_obs = emp_auc(p, y) - A_gini
    D_null = np.empty(B)
    b = 0
    while b < B:
        y_star = (rng.uniform(size=len(p)) < p).astype(float)
        if not (0 < y_star.sum() < len(p)):
            continue                                   # rejection step
        D_null[b] = emp_auc(p, y_star) - A_gini
        b += 1
    pval = (1 + np.sum(np.abs(D_null) >= abs(D_obs))) / (B + 1)
    return D_obs, pval

def sharpen(p, kappa):
    p = np.clip(p, 1e-9, 1-1e-9)
    o = (p/(1-p))**kappa
    return o/(1+o)

# ---------------------------------------------------------------- demonstration
print(f"{'kappa':>6} {'AUC':>7} {'Var(P)':>8} {'[v_min, v_max]':>18} "
      f"{'envelope':>34} {'D=A_emp-A_gini':>15} {'p-value':>9}")
KAPPAS = [0.60, 0.80, 1.00, 1.25, 1.50, 1.75, 2.00]
for kappa in KAPPAS:
    ps = sharpen(p, kappa)
    A, v, lo, hi, verdict = envelope_verdict(ps, y)
    D, pval = conditional_calibration_test(ps, y, B=4000, seed=7)
    print(f"{kappa:6.2f} {A:7.4f} {v:8.4f}   [{lo:6.4f}, {hi:6.4f}] "
          f"{verdict:>34} {D:15.4f} {pval:9.4f}")

# ------------------------------------------- quantitative certificate on sqrt(REL)
# The escape of sd(P) from [sqrt(v_min), sqrt(v_max)] is a lower bound on sqrt(REL).
# Taking the kappa = 1 forecaster as calibrated, E[Y | P_kappa] = p, so the
# distortion-induced calibration error is sqrt(REL) = ||sharpen(p, kappa) - p||_2.
print(f"\n{'kappa':>6} {'sd(P)':>7} {'[sqrt v_min, sqrt v_max]':>25} {'escape':>7} "
      f"{'induced sqrt(REL)':>18}")
for kappa in KAPPAS:
    ps = sharpen(p, kappa)
    A, v, lo, hi, _ = envelope_verdict(ps, y)
    sd = np.sqrt(v)
    escape = max(np.sqrt(lo) - sd, sd - np.sqrt(hi), 0.0)
    rel = np.sqrt(np.mean((ps - p) ** 2))
    print(f"{kappa:6.2f} {sd:7.4f}       [{np.sqrt(lo):6.4f}, {np.sqrt(hi):6.4f}] "
          f"{escape:7.4f} {rel:18.4f}")
