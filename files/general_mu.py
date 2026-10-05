"""
Generalised resolution-discrimination envelope for arbitrary base rate mu.

Upper envelope (Theorem: maximiser has CDF F*(x) = clip(alpha + beta x, 0, 1),
i.e. a uniform core with possible atoms at 0 and/or 1).  Three regimes:
  A  no atoms          v <= min(mu,1-mu)^2 / 3
  B  atom at 0 only    mu^2/3 <= v <= mu(2-3mu)/3          (B' = mirror, atom at 1)
  C  atoms at 0 and 1  otherwise
Lower envelope: asymmetric boundary two-point law, one atom pinned at the
boundary farther from the mean.  Both reduce to the mu = 1/2 formulas of the main text.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["pdf.fonttype"] = 42  # embed TrueType rather than Type 3 fonts


def delta_upper(mu, v):
    """Maximal Gini mean difference at (mu, v)."""
    n = 1.0 - mu
    if v <= min(mu, n) ** 2 / 3 + 1e-12:                       # regime A
        return (2 / np.sqrt(3)) * np.sqrt(v)
    if mu ** 2 / 3 <= v <= mu * (2 - 3 * mu) / 3 + 1e-12:      # regime B  (atom at 0)
        return 2 * mu * (mu ** 2 + 9 * v) / (9 * (mu ** 2 + v))
    if n ** 2 / 3 <= v <= n * (2 - 3 * n) / 3 + 1e-12:         # regime B' (atom at 1)
        return 2 * n * (n ** 2 + 9 * v) / (9 * (n ** 2 + v))
    return (2 * mu - 8 * mu ** 2 + 12 * mu ** 3 - 6 * mu ** 4  # regime C
            + 12 * mu * v - 12 * mu ** 2 * v - 6 * v ** 2)


def delta_lower(mu, v):
    """Minimal Gini mean difference at (mu, v): asymmetric boundary two-point law."""
    m = max(mu, 1 - mu)
    return 2 * v * m / (m ** 2 + v)


def auc(mu, delta):
    """AUC-Gini identity."""
    return 0.5 + delta / (4 * mu * (1 - mu))


if __name__ == "__main__":
    mus = [0.5, 0.3, 0.2, 0.1]
    cols = ["#4C4C9D", "#1B9E77", "#D95F02", "#C0392B"]

    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    for mu, c in zip(mus, cols):
        vmax = mu * (1 - mu)
        vg = np.linspace(1e-9, vmax, 800)
        up = np.array([auc(mu, delta_upper(mu, v)) for v in vg])
        lo = np.array([auc(mu, delta_lower(mu, v)) for v in vg])
        ax.fill_between(vg, lo, up, color=c, alpha=0.42, linewidth=0,
                        label=rf"$\mu={mu}$")

    ax.set_xlabel(r"$\mathrm{Var}(P)$   (resolution)")
    ax.set_ylabel("AUC")
    ax.set_xlim(0, 0.25)
    ax.set_ylim(0.5, 1.0)
    ax.grid(alpha=0.3, linewidth=0.6)
    ax.set_axisbelow(True)
    leg = ax.legend(title="base rate", loc="lower right", frameon=True, fontsize=9)
    leg.get_title().set_fontsize(9)
    ax.set_title("Feasible region of (resolution, AUC) for calibrated scores,\n"
                 "as the base rate varies", fontsize=11)
    fig.tight_layout()
    fig.savefig("manuscript/general_mu_envelope.pdf")
    print("written")
