"""
Numerical recovery of the extremal laws by optimising the Monte Carlo knots.

The Monte Carlo of the paper samples calibrated score laws through piecewise-linear
quantile functions Q0 with knots (x_i, y_i), x_1 <= ... <= x_n, y_1 <= ... <= y_n in [0,1],
and corners (0,0), (1,1).  Here the knots are not sampled but optimised: starting from
draws of that same knot distribution, the knots are moved to maximise (resp. minimise)

    Delta = E|P1 - P2| = 2 int_0^1 (2u - 1) Q0(u) du       (AUC = 1/2 + Delta / (4 mu (1 - mu)))

subject to  E[P] = int Q0 = mu  and  Var(P) = int Q0^2 - mu^2 = v.  All three integrals are
exact polynomials in the knots (Q0 is linear on each segment), so there is no quadrature.
Ties between knots are allowed: equal y's give an atom, equal x's a gap in the support, so
the clipped-uniform and the boundary two-point laws are both inside the family.

The optimiser (SLSQP, analytic gradients, random multi-start) is told nothing about the
closed forms; they are only used afterwards, to compare.

Every run is saved to knot_optimisation_runs.npz (starting knots, optimised knots, and the
mean, variance and Delta of every SLSQP iterate), so the tables and the figure are redrawn
from that file without optimising again.

Run from files/:   uv run python knot_optimisation.py            (uses the saved runs if present)
                   uv run python knot_optimisation.py --rerun    (optimise again, about 3 minutes)
"""
import os
import sys
import numpy as np
from scipy.optimize import minimize, brentq

from general_mu import delta_upper, delta_lower

SEED = 0
STARTS = 40                                            # random starts per problem
VS_FIG = [0.03, 0.08, 0.1667, 0.24]                    # columns of the extremal-laws figure
VS_HALF = sorted(set(np.round(np.concatenate((np.linspace(0.01, 0.24, 24), VS_FIG, [1 / 12])), 6)))
MUS_OTHER = (0.3, 0.2, 0.1, 0.7)                       # unbalanced base rates
FRACTIONS = np.array([0.05, 0.2, 0.4, 0.6, 0.8, 0.95])  # of v_max, at the unbalanced base rates
NMAX = 14                                              # largest number of knots drawn
TOL = 1e-8                                             # a run is feasible if both moments are met to TOL
RUNS = "knot_optimisation_runs.npz"
FIGURE = "manuscript/knot_optimisation.pdf"
GRID = np.linspace(0.0, 1.0, 200001)


# ---------------------------------------------------------------- exact integrals of Q0
def integrals(z, n):
    """m1 = int Q0, m2 = int Q0^2, mu1 = int u Q0 for the knots z = (x, y), and their gradients."""
    X = np.concatenate(([0.0], z[:n], [1.0]))
    Y = np.concatenate(([0.0], z[n:], [1.0]))
    a, b, c, d = X[:-1], X[1:], Y[:-1], Y[1:]
    w = b - a
    S = c * (2 * a + b) + d * (a + 2 * b)
    q = c * c + c * d + d * d
    vals = (np.sum(w * (c + d)) / 2, np.sum(w * q) / 3, np.sum(w * S) / 6)

    def grad(da, db, dc, dd):
        gX = np.zeros(n + 2)
        gY = np.zeros(n + 2)
        gX[:-1] += da
        gX[1:] += db
        gY[:-1] += dc
        gY[1:] += dd
        return np.concatenate((gX[1:-1], gY[1:-1]))

    g1 = grad(-(c + d) / 2, (c + d) / 2, w / 2, w / 2)
    g2 = grad(-q / 3, q / 3, w * (2 * c + d) / 3, w * (c + 2 * d) / 3)
    gu = grad((-S + w * (2 * c + d)) / 6, (S + w * (c + 2 * d)) / 6,
              w * (2 * a + b) / 6, w * (a + 2 * b) / 6)
    return vals, (g1, g2, gu)


def stats(z, n):
    """Mean, variance and Gini mean difference of the law with knots z."""
    (m1, m2, mu1), _ = integrals(z, n)
    return m1, m2 - m1 ** 2, 4 * mu1 - 2 * m1


# ---------------------------------------------------------------- the knot distribution
def draw_knots(rng, mu):
    """One draw of the paper's knot distribution, the knot ordinates power-warped to mean mu.

    Warping the ordinates (not the function) keeps Q0 piecewise linear; its mean then ranges
    over ((1 - x_n)/2, 1 - x_1/2) only, so draws that cannot reach mu are redrawn.
    """
    while True:
        n = int(rng.integers(5, NMAX + 1))
        x = np.sort(rng.uniform(0, 1, n))
        y = np.clip(np.sort(rng.uniform(0, 1, n)), 1e-7, 1 - 1e-7)
        X = np.concatenate(([0.0], x, [1.0]))
        Y = np.concatenate(([0.0], y, [1.0]))
        area = lambda p: np.sum(np.diff(X) * (Y[:-1] ** p + Y[1:] ** p)) / 2 - mu
        if area(1e-5) > 0 > area(1e5):
            return n, np.concatenate((x, y ** brentq(area, 1e-5, 1e5)))


# ---------------------------------------------------------------- optimisation
def optimise(z0, n, mu, v, sign):
    """Move the knots to extremise Delta (sign=+1 max, -1 min) at mean mu, variance v.

    Returns the optimised knots and the (mean, variance, Delta) of every iterate.
    """
    D = np.zeros((2 * (n - 1), 2 * n))                 # ordering x_{i+1} >= x_i, y_{i+1} >= y_i
    for i in range(n - 1):
        D[i, i], D[i, i + 1] = -1, 1
        D[n - 1 + i, n + i], D[n - 1 + i, n + i + 1] = -1, 1

    last = {}

    def I(z):                                          # objective and constraints share one evaluation
        key = z.tobytes()
        if last.get("key") != key:
            last["key"], last["val"] = key, integrals(z, n)
        return last["val"]

    def objective(z):
        (m1, _, mu1), (g1, _, gu) = I(z)
        return -sign * (4 * mu1 - 2 * m1), -sign * (4 * gu - 2 * g1)

    cons = [
        {"type": "eq", "fun": lambda z: I(z)[0][0] - mu, "jac": lambda z: I(z)[1][0]},
        {"type": "eq", "fun": lambda z: I(z)[0][1] - mu ** 2 - v, "jac": lambda z: I(z)[1][1]},
        {"type": "ineq", "fun": lambda z: D @ z, "jac": lambda z: D},
    ]
    trace = [stats(z0, n)]
    res = minimize(objective, z0, jac=True, method="SLSQP", bounds=[(0, 1)] * (2 * n),
                   constraints=cons, options={"maxiter": 3000, "ftol": 1e-15},
                   callback=lambda zk: trace.append(stats(zk, n)))
    z = np.clip(res.x, 0, 1)                           # remove round-off violations of the ordering
    z = np.concatenate((np.maximum.accumulate(z[:n]), np.maximum.accumulate(z[n:])))
    return z, np.array(trace)


def problems():
    """Every (mu, v) at which both problems are solved."""
    out = [(0.5, float(v)) for v in VS_HALF]
    for mu in MUS_OTHER:
        out += [(mu, float(v)) for v in np.round(mu * (1 - mu) * FRACTIONS, 6)]
    return out


def compute(path):
    """Solve every problem from STARTS random starts and save all runs."""
    rng = np.random.default_rng(SEED)
    cols = {k: [] for k in ("mu", "v", "sign", "n", "mean", "var", "delta", "trace_len")}
    Z0, Z, traces = [], [], []
    pad = lambda z, n: np.concatenate((z[:n], np.full(NMAX - n, np.nan), z[n:], np.full(NMAX - n, np.nan)))
    for mu, v in problems():
        for sign in (+1, -1):
            for _ in range(STARTS):
                n, z0 = draw_knots(rng, mu)
                z, trace = optimise(z0, n, mu, v, sign)
                m, var, delta = stats(z, n)
                for k, val in zip(cols, (mu, v, sign, n, m, var, delta, len(trace))):
                    cols[k].append(val)
                Z0.append(pad(z0, n))
                Z.append(pad(z, n))
                traces.append(trace)
        print(f"optimised mu={mu}, v={v}", flush=True)
    np.savez_compressed(path, z0=np.array(Z0), z=np.array(Z), trace=np.concatenate(traces),
                        seed=SEED, starts=STARTS, **{k: np.array(val) for k, val in cols.items()})


def load(path):
    """Saved runs as {(mu, v): {+1: runs, -1: runs}}, feasible runs only, best first."""
    with np.load(path) as f:
        d = {k: f[k] for k in f.files}                 # read each array once
    ends = np.cumsum(d["trace_len"])
    out = {}
    for i in range(len(d["mu"])):
        n, sign = int(d["n"][i]), int(d["sign"][i])
        unpad = lambda Zp: np.concatenate((Zp[:n], Zp[NMAX:NMAX + n]))
        run = dict(n=n, z0=unpad(d["z0"][i]), z=unpad(d["z"][i]), mean=float(d["mean"][i]),
                   var=float(d["var"][i]), delta=float(d["delta"][i]),
                   trace=d["trace"][ends[i] - d["trace_len"][i]:ends[i]])
        key = (float(d["mu"][i]), float(d["v"][i]))
        if abs(run["mean"] - key[0]) < TOL and abs(run["var"] - key[1]) < TOL:
            out.setdefault(key, {+1: [], -1: []})[sign].append(run)
    for both in out.values():
        for sign, runs in both.items():
            runs.sort(key=lambda r: -sign * r["delta"])
    return out


# ---------------------------------------------------------------- closed-form extremal laws
def q_upper(mu, v, u=GRID):
    """Quantile function of the clipped-uniform maximiser (Theorem: upper envelope)."""
    if mu > 0.5:
        return 1 - q_upper(1 - mu, v, 1 - u)
    if v <= mu ** 2 / 3:                               # (A) no atoms
        s = np.sqrt(3 * v)
        return mu - s + 2 * s * u
    if v <= mu * (2 - 3 * mu) / 3:                     # (B) atom at 0
        a0 = (v - mu ** 2 / 3) / (mu ** 2 + v)
        c = 3 * (mu ** 2 + v) / (2 * mu)
        return np.clip(c * (u - a0) / (1 - a0), 0, None)
    s = 6 * (mu * (1 - mu) - v)                        # (C) atoms at 0 and 1
    a0 = 1 - mu - s / 2
    return np.clip((u - a0) / s, 0, 1)


def q_lower(mu, v, u=GRID):
    """Quantile functions of the boundary two-point minimiser(s)."""
    out = []
    if mu >= 0.5:                                      # atom at 0, other atom above the mean
        out.append(np.where(u < v / (mu ** 2 + v), 0.0, mu + v / mu))
    if mu <= 0.5:                                      # atom at 1, other atom below the mean
        n = 1 - mu
        out.append(np.where(u > 1 - v / (n ** 2 + v), 1.0, mu - v / n))
    return out


def quantile(z, n, u=GRID):
    X = np.concatenate(([0.0], z[:n], [1.0]))
    Y = np.concatenate(([0.0], z[n:], [1.0]))
    return np.interp(u, X, Y)


def w1(q1, q2):
    """Wasserstein-1 distance between two laws, int |Q1 - Q2| du."""
    return np.trapezoid(np.abs(q1 - q2), GRID)


def atoms(q, tol=1e-6):
    """Masses a law with quantile function q puts within tol of 0 and of 1."""
    return np.mean(q < tol), np.mean(q > 1 - tol)


# ---------------------------------------------------------------- tables
def report(runs):
    worst = dict(up=0.0, lo=0.0, w1=0.0, spread=0.0, atom=0.0, hit=STARTS, pairs=0)
    for mu in dict.fromkeys(mu for mu, _ in runs):
        k = 4 * mu * (1 - mu)
        print(f"\nmu = {mu}   ({STARTS} starts per problem; AUC gap = closed form - numerical)")
        print("      v | AUC+ closed  AUC+ knots       gap    W1 to law  atoms at 0,1 (closed) | "
              "AUC- closed  AUC- knots       gap    W1 to law  hit")
        for (m, v), both in runs.items():
            if m != mu:
                continue
            up, lo = both[+1], both[-1]
            bu, bl = up[0], lo[0]
            A_up, A_lo = 0.5 + delta_upper(mu, v) / k, 0.5 + delta_lower(mu, v) / k
            a_up, a_lo = 0.5 + bu["delta"] / k, 0.5 + bl["delta"] / k
            qu = quantile(bu["z"], bu["n"])
            d_up = w1(qu, q_upper(mu, v))
            d_lo = min(w1(quantile(bl["z"], bl["n"]), q) for q in q_lower(mu, v))
            (a0, a1), (t0, t1) = atoms(qu), atoms(q_upper(mu, v))
            hit = sum(abs(r["delta"] - bl["delta"]) / k < 1e-6 for r in lo)
            spread = max(abs(r["delta"] - bu["delta"]) for r in up) / k
            print(f"{v:7.4f} | {A_up:.8f}  {a_up:.8f}  {A_up - a_up:9.1e}  {d_up:9.1e}  "
                  f"{a0:.4f},{a1:.4f} ({t0:.4f},{t1:.4f}) | "
                  f"{A_lo:.8f}  {a_lo:.8f}  {A_lo - a_lo:9.1e}  {d_lo:9.1e}  {hit}/{len(lo)}  "
                  f"[max: {len(up)}/{STARTS} feasible, spread {spread:.1e}]")
            worst.update(up=max(worst["up"], abs(A_up - a_up)), lo=max(worst["lo"], abs(A_lo - a_lo)),
                         w1=max(worst["w1"], d_up, d_lo), spread=max(worst["spread"], spread),
                         atom=max(worst["atom"], abs(a0 - t0), abs(a1 - t1)),
                         hit=min(worst["hit"], hit), pairs=worst["pairs"] + 1)
    print(f"\nover all {worst['pairs']} pairs (mu, v):  max |AUC gap| upper {worst['up']:.1e}, lower {worst['lo']:.1e};  "
          f"max W1 to the closed-form law {worst['w1']:.1e};  max atom-mass error {worst['atom']:.1e};\n"
          f"  maximisation: spread of AUC over all starts at most {worst['spread']:.1e};  "
          f"minimisation: at least {worst['hit']} of {STARTS} starts reach the minimum")


# ---------------------------------------------------------------- figure
def figure(path, runs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.legend_handler import HandlerTuple
    plt.rcParams["pdf.fonttype"] = 42  # embed TrueType rather than Type 3 fonts
    UP, LO = "#1b9e77", "#d95f02"
    half = {v: both for (mu, v), both in runs.items() if mu == 0.5}
    fig = plt.figure(figsize=(12.5, 5.4))
    gs = fig.add_gridspec(2, 6, width_ratios=[1, 1, 1, 1, 0.05, 1.7], hspace=0.34, wspace=0.34)
    panels = []
    for j, v in enumerate(VS_FIG):
        for i, (sign, col, qstar, name) in enumerate(
                [(+1, UP, [q_upper(0.5, v)], "max AUC"), (-1, LO, q_lower(0.5, v), "min AUC")]):
            ax = fig.add_subplot(gs[i, j])
            panels.append(ax)
            best = half[v][sign][0]
            for run in half[v][sign][:12]:                              # where the runs started
                ax.plot(GRID[::200], quantile(run["z0"], run["n"])[::200], color="0.8", lw=0.6)
            qb = quantile(best["z"], best["n"])
            qs = min(qstar, key=lambda q: w1(qb, q))
            ax.plot(GRID, qs, color="k", lw=3.0, alpha=0.25)
            X = np.concatenate(([0.0], best["z"][:best["n"]], [1.0]))
            Y = np.concatenate(([0.0], best["z"][best["n"]:], [1.0]))
            ax.plot(X, Y, "o", color=col, ms=3.4)
            ax.set_title(f"{name}, $v={v:g}$", fontsize=9.5)
            ax.set_xlim(-0.03, 1.03)
            ax.set_ylim(-0.03, 1.03)
            ax.tick_params(labelsize=8)
            if i == 1:
                ax.set_xlabel("$u$", fontsize=9)
            if j == 0:
                ax.set_ylabel("quantile function $Q_0(u)$", fontsize=9)
    handles = [Line2D([], [], color="0.8", lw=0.8),
               Line2D([], [], color="k", lw=3.0, alpha=0.25),
               (Line2D([], [], color=UP, marker="o", ms=4, ls=""), Line2D([], [], color=LO, marker="o", ms=4, ls=""))]
    labels = [f"starting draws (12 of {STARTS} shown)", "closed-form extremal law", "optimised knots (best start)"]
    boxes = [ax.get_position() for ax in panels]
    fig.legend(handles, labels, handler_map={tuple: HandlerTuple(ndivide=None)}, loc="upper center", ncol=3,
               fontsize=9, frameon=False,
               bbox_to_anchor=((min(b.x0 for b in boxes) + max(b.x1 for b in boxes)) / 2, 0.035))

    ax = fig.add_subplot(gs[:, 5])
    vg = np.linspace(1e-6, 0.25, 500)
    ax.plot(vg, [0.5 + delta_upper(0.5, v) for v in vg], color=UP, lw=1.5, label="upper envelope (closed form)")
    ax.plot(vg, [0.5 + delta_lower(0.5, v) for v in vg], color=LO, lw=1.5, label="lower envelope (closed form)")
    for both in half.values():
        for run in both[-1]:                                            # every local minimum found
            ax.plot(run["var"], 0.5 + run["delta"], ".", color="0.6", ms=3, zorder=2)
    ax.plot([], [], ".", color="0.6", ms=3, label="min AUC, all starts")
    ax.plot(list(half), [0.5 + both[+1][0]["delta"] for both in half.values()], "o",
            mfc="none", mec="k", ms=6, label="optimised knots, best start", zorder=3)
    ax.plot(list(half), [0.5 + both[-1][0]["delta"] for both in half.values()], "o",
            mfc="none", mec="k", ms=6, zorder=3)
    ax.set_xlabel("resolution $v$")
    ax.set_ylabel("AUC")
    ax.set_title(r"Optimised knots against the envelope, $\mu=\frac{1}{2}$", fontsize=10)
    ax.grid(alpha=0.3, linewidth=0.6)
    ax.legend(fontsize=7.5, loc="lower right")
    fig.savefig(path, bbox_inches="tight")
    print("figure written to", path)


if __name__ == "__main__":
    if "--rerun" in sys.argv or not os.path.exists(RUNS):
        compute(RUNS)
    runs = load(RUNS)
    report(runs)
    figure(FIGURE, runs)
