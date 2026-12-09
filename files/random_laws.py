"""
How the random calibrated score laws of the Monte Carlo (envelope.py) are generated,
step by step, for one realisation at base rate mu = 1/2.

The script replays the random stream of envelope.py (NumPy seed 0, the same draws in the
same order), so the example law is realisation EXAMPLE of that Monte Carlo and the grey
cloud of the last panel is its cloud of laws.
  (a) draw n ~ Unif{5,...,14}, then knots x_1 < ... < x_n and y_1 < ... < y_n, each a sorted
      i.i.d. Unif(0,1) sample; pair them by rank and append (0, 0) and (1, 1)
  (b) join them: the piecewise-linear quantile function Q0, whose mean E[Q0(U)] is the area under it
  (c) the mean m(p) = E[Q0(U)^p] falls continuously from 1 to 0 as p grows, so m(p) = 1/2 has a
      unique root p*, found by Brent's method
  (d) warp: Q_{p*} = Q0^{p*} is again a quantile function, now with mean exactly 1/2
  (e) the score law of P = Q_{p*}(U), U ~ Unif(0,1), drawn as its exact density
  (f) its resolution Var(P) and its AUC = 1/2 + Delta (AUC-Gini identity at mu = 1/2) give one
      point of the Monte Carlo cloud
No labels are drawn: the law is calibrated by construction (Y | P ~ Bernoulli(P)), and the
AUC follows from the scores alone.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["pdf.fonttype"] = 42  # embed TrueType rather than Type 3 fonts
from scipy.optimize import brentq

EXAMPLE = 11                       # realisation of envelope.py to walk through (1-based)
N_REALISATIONS = 6000
LAW = "darkviolet"                 # the example law, as the violet cloud of the Monte Carlo figure
INK = "0.25"                       # knots, Q0 and annotations
UPPER, LOWER = "#1b9e77", "#d95f02"


def draw_knots():
    """One draw of envelope.py: n sorted knots per axis, the corners appended, inner y clipped off 0 and 1."""
    n = np.random.randint(5, 15)
    x = np.sort(np.random.uniform(0, 1, n))
    y = np.sort(np.random.uniform(0, 1, n))
    x = np.insert(x, [0, len(x)], [0.0, 1.0])
    y = np.insert(y, [0, len(y)], [0.0, 1.0])
    y[1:-1] = np.clip(y[1:-1], 1e-7, 1.0 - 1e-7)
    return x, y


def power_moment(x, y, q):
    """Exact E[Q0(U)^q] for the piecewise-linear Q0 through the knots, segment by segment."""
    dx, lo, hi = np.diff(x), y[:-1], y[1:]
    dy = hi - lo
    flat = dy == 0
    with np.errstate(divide="ignore", invalid="ignore"):
        seg = dx * (hi**(q + 1) - lo**(q + 1)) / ((q + 1) * dy)
    seg[flat] = dx[flat] * lo[flat]**q
    return np.sum(seg)


def warp_power(x, y):
    """The power p* with E[Q0(U)^p*] = 1/2, or None where envelope.py rejects the draw."""
    try:
        p = brentq(lambda q: power_moment(x, y, q) - 0.5, 1e-5, 1e5)
    except ValueError:
        return None
    return p if abs(power_moment(x, y, p) - 0.5) <= 1e-8 else None


def resolution_and_auc(x, y, p):
    """Var(P) in closed form and AUC = 1/2 + Delta / (4 mu (1 - mu)), exactly as in envelope.py."""
    mean = power_moment(x, y, p)
    var = power_moment(x, y, 2 * p) - mean**2
    u = np.linspace(0, 1, 200001)
    delta = 2 * np.trapezoid((2 * u - 1) * np.interp(u, x, y)**p, u)  # E|P1 - P2|
    return var, 0.5 + delta / (4 * mean * (1 - mean))


def density_pieces(x, y, p):
    """Exact density of P = Q0(U)^p: Q0(U) is uniform on each [y_i, y_i+1] with mass x_i+1 - x_i,
    and the change of variables t = s^p rescales it by (1/p) t^(1/p - 1).  One (t, f) piece per segment."""
    pieces = []
    for x0, x1, y0, y1 in zip(x[:-1], x[1:], y[:-1], y[1:]):
        if y1 <= y0:
            continue
        t = np.linspace(y0**p, y1**p, 200)
        f = (x1 - x0) / (y1 - y0) * t**(1 / p - 1) / p
        pieces.append((t, f))
    return pieces


# replay the Monte Carlo; keep the example's knots and every kept law's (Var(P), AUC)
np.random.seed(0)
cloud, example = [], None
for k in range(1, N_REALISATIONS + 1):
    x, y = draw_knots()
    p = warp_power(x, y)
    if p is None:
        continue
    cloud.append(resolution_and_auc(x, y, p))
    if k == EXAMPLE:
        example = (x, y, p, cloud[-1])
cloud = np.array(cloud)
x, y, p_star, (v_star, auc_star) = example
n = len(x) - 2
mean_q0 = power_moment(x, y, 1.0)
print(f"kept {len(cloud)} laws; example: n={n}, E[Q0(U)]={mean_q0:.4f}, p*={p_star:.4f}, "
      f"Var(P)={v_star:.4f}, AUC={auc_star:.4f}")

u = np.linspace(0, 1, 2001)
q0 = np.interp(u, x, y)
q_star = q0**p_star

fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.6))
fig.subplots_adjust(hspace=.45, wspace=.3)
ax = axes.ravel()


def unit_square(a, ylabel):
    a.set_xlim(0, 1); a.set_ylim(0, 1); a.set_aspect("equal")
    a.set_xticks([0, .5, 1]); a.set_yticks([0, .5, 1])
    a.set_xlabel(r"$u$"); a.set_ylabel(ylabel)
    a.grid(alpha=.3)


# (a) knots
a = ax[0]
for xi, yi in zip(x[1:-1], y[1:-1]):
    a.plot([xi, xi, 0], [0, yi, yi], color="0.7", lw=.7, ls=":")
a.plot(x[1:-1], np.zeros(n), "|", color=INK, ms=9, mew=1.4, clip_on=False)
a.plot(np.zeros(n), y[1:-1], "_", color=INK, ms=9, mew=1.4, clip_on=False)
a.plot(x[1:-1], y[1:-1], "o", color=INK, ms=5)
a.plot([0, 1], [0, 1], "s", color="white", mec=INK, mew=1.2, ms=6, clip_on=False, zorder=5)
a.text(.04, .96, rf"$n={n}$ sorted Unif$(0,1)$ knots" "\n"
       r"per axis; $i$-th $x$ with $i$-th $y$;" "\n" r"$+$ corners $(0,0)$, $(1,1)$",
       va="top", fontsize=8, color=INK)
unit_square(a, r"$Q_0(u)$")
a.set_title("(a) Draw sorted knots, pair by rank", fontsize=10)

# (b) piecewise-linear quantile function Q0
a = ax[1]
a.fill_between(u, q0, color="0.85", lw=0)
a.plot(u, q0, color=INK, lw=1.6)
a.plot(x, y, "o", color=INK, ms=3.5)
a.text(.97, .06, rf"area $=\mathbb{{E}}[Q_0(U)]={mean_q0:.3f}$", ha="right", fontsize=8.5, color=INK)
unit_square(a, r"$Q_0(u)$")
a.set_title(r"(b) Join them: quantile function $Q_0$", fontsize=10)

# (c) the mean as a function of the power, and its root p*
a = ax[2]
pg = np.logspace(-2, 2, 400)
a.plot(pg, [power_moment(x, y, q) for q in pg], color=INK, lw=1.6)
a.axhline(.5, color=LAW, ls="--", lw=1)
a.plot([1], [mean_q0], "o", color=INK, ms=5)
a.annotate(r"$p=1$: mean of $Q_0$", (1, mean_q0), xytext=(6, -2), textcoords="offset points",
           fontsize=8, color=INK, va="top")
a.plot([p_star], [.5], "o", color=LAW, ms=7, mec="white", mew=.8, zorder=5)
a.annotate(rf"$p^\star={p_star:.3f}$", (p_star, .5), xytext=(-8, 8), textcoords="offset points",
           ha="right", fontsize=9, color=INK)
a.set_xscale("log"); a.set_ylim(0, 1); a.set_yticks([0, .5, 1])
a.set_xlabel(r"power $p$"); a.set_ylabel(r"$\mathbb{E}[Q_0(U)^{\,p}]$")
a.grid(alpha=.3)
a.set_title(r"(c) Solve $\mathbb{E}[Q_0(U)^{\,p}]=\frac{1}{2}$ for $p$", fontsize=10)

# (d) warp
a = ax[3]
a.fill_between(u, q_star, color=LAW, alpha=.15, lw=0)
a.plot(u, q0, color=INK, lw=1.2, ls="--", label=r"$Q_0$")
a.plot(u, q_star, color=LAW, lw=1.8, label=r"$Q_{p^\star}=Q_0^{\,p^\star}$")
a.text(.55, .2, r"area $=\mathbb{E}[P]=\frac{1}{2}$", ha="center", fontsize=8.5, color=INK)
a.legend(loc="upper left", fontsize=8, frameon=False)
unit_square(a, r"$Q(u)$")
a.set_title(r"(d) Warp: $Q_{p^\star}(u)=Q_0(u)^{p^\star}$", fontsize=10)

# (e) the score law
a = ax[4]
pieces = density_pieces(x, y, p_star)
t = np.concatenate([tp for tp, _ in pieces])
f = np.concatenate([fp for _, fp in pieces])
a.fill_between(t, f, color=LAW, alpha=.15, lw=0)
a.plot(t, f, color=LAW, lw=1.4)
a.axvline(.5, color=INK, ls="--", lw=1)
a.text(.97, .97, r"$\mathbb{E}[P]=\frac{1}{2}$ (dashed)" "\n" rf"$\mathrm{{Var}}(P)={v_star:.3f}$",
       transform=a.transAxes, ha="right", va="top", fontsize=8.5, color=INK)
a.set_xlim(0, 1); a.set_ylim(0, 1.3 * f.max()); a.set_xticks([0, .5, 1])
a.set_xlabel("score"); a.set_ylabel(r"density of $P$")
a.grid(alpha=.3)
a.set_title(r"(e) Score law of $P=Q_{p^\star}(U)$", fontsize=10)

# (f) one point of the Monte Carlo
a = ax[5]
vg = np.linspace(0, .25, 400)
a.scatter(cloud[:, 0], cloud[:, 1], s=3, color="0.6", alpha=.25, edgecolors="none",
          label=f"other draws ({len(cloud) - 1:,})")
a.plot(vg, np.where(vg <= 1/12, .5 + 2/np.sqrt(3)*np.sqrt(vg), 5/8 + 3*vg - 6*vg**2),
       "--", color=UPPER, lw=1.6, label="upper envelope")
a.plot(vg, .5 + 4*vg/(1 + 4*vg), "--", color=LOWER, lw=1.6, label="lower envelope")
a.plot([v_star], [auc_star], "o", color=LAW, ms=8, mec="white", mew=1, zorder=5)
a.annotate(rf"$v={v_star:.3f}$" "\n" rf"$\mathrm{{AUC}}=\frac{{1}}{{2}}+\Delta={auc_star:.3f}$",
           (v_star, auc_star), xytext=(.105, .685), fontsize=8.5, color=INK, va="center",
           arrowprops=dict(arrowstyle="-", color=INK, lw=.8, shrinkA=2, shrinkB=5))
a.set_xlim(0, .25); a.set_ylim(.5, 1)
a.set_xlabel(r"resolution $v=\mathrm{Var}(P)$"); a.set_ylabel("AUC")
a.legend(loc="lower right", fontsize=7.5, markerscale=3)
a.grid(alpha=.3)
a.set_title("(f) One point of the Monte Carlo", fontsize=10)

fig.suptitle(rf"Generating one random calibrated score law at $\mu=\frac{{1}}{{2}}$ "
             rf"(realisation {EXAMPLE} of {N_REALISATIONS:,})", fontsize=11)
fig.savefig("manuscript/random_laws.pdf", bbox_inches="tight")
print("written")
