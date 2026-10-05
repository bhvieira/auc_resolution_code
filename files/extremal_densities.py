"""
Class-conditional score distributions of the extremal laws at base rate mu = 1/2.

For a calibrated model, Bayes' rule gives
    f_{P|Y=1}(p) = (p / mu) f_P(p),   f_{P|Y=0}(p) = ((1-p)/(1-mu)) f_P(p).
Hence the mixture-weighted halves reconstruct the marginal exactly:
    mu f_{P|Y=1}(p) + (1-mu) f_{P|Y=0}(p) = [p + (1-p)] f_P(p) = f_P(p).
At mu = 1/2 this reads  (1/2) f_{P|Y=1} + (1/2) f_{P|Y=0} = f_P.

We discretise each extremal law onto a common grid and plot, for every score bin,
the probability MASS split into its Y=0 (blue) and Y=1 (orange) shares stacked on
top of one another.  The full bar height is the marginal probability of that bin,
so the visible orange fraction rising linearly from 0 to 1 across the score axis is
a direct picture of calibration: in a bin at score p, a fraction p of the mass has
Y=1.  Top row: AUC-maximising law (clipped uniform).  Bottom: AUC-minimising law
(boundary two-point).  Columns: increasing Var(P).
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

C0, C1 = "#4C72B0", "#DD8452"      # Y = 0 (no rain) , Y = 1 (rain)
VS = [0.03, 0.08, 0.1667, 0.24]
NB = 40
GRID = np.linspace(0, 1, NB + 1)
CTR = 0.5 * (GRID[:-1] + GRID[1:])
W = 1.0 / NB

def upper_mass(v):
    """Marginal probability mass per bin for the clipped-uniform maximiser."""
    m = np.zeros(NB)
    if v <= 1/12:
        a, b = 0.5 - np.sqrt(3*v), 0.5 + np.sqrt(3*v)
        for i in range(NB):
            lo, hi = max(GRID[i], a), min(GRID[i+1], b)
            if hi > lo:
                m[i] = (hi - lo) / (b - a)
    else:
        atom = (12*v - 1) / 4
        m[:] = (1 - 2*atom) * W          # uniform on [0,1]
        m[0] += atom                     # atom at 0
        m[-1] += atom                    # atom at 1
    return m

def lower_stems(v):
    """Exact atom locations and masses for the boundary two-point minimiser."""
    q, b = 4*v/(1+4*v), 0.5 + 2*v
    return np.array([0.0, b]), np.array([q, 1 - q])

def auc_upper(v):
    return 0.5 + ((1/8 + 3*v - 6*v**2) if v > 1/12 else (2/np.sqrt(3))*np.sqrt(v))
def auc_lower(v):
    return 0.5 + 4*v/(1+4*v)

def panel_bars(ax, mass, title, ymax):
    m1 = CTR * mass
    m0 = (1 - CTR) * mass
    ax.bar(CTR, m0, width=W*0.92, color=C0, alpha=.9, linewidth=0)
    ax.bar(CTR, m1, width=W*0.92, bottom=m0, color=C1, alpha=.9, linewidth=0)
    ax.set_title(title, fontsize=9)
    ax.set_xlim(-.03, 1.03); ax.set_ylim(0, ymax)
    ax.set_xticks([0, .5, 1]); ax.tick_params(labelsize=8)

def panel_stems(ax, locs, masses, title):
    bw = 0.045
    for loc, mass in zip(locs, masses):
        m1 = loc * mass; m0 = (1 - loc) * mass
        ax.bar(loc, m0, width=bw, color=C0, alpha=.9, linewidth=0)
        ax.bar(loc, m1, width=bw, bottom=m0, color=C1, alpha=.9, linewidth=0)
    ax.set_title(title, fontsize=9)
    ax.set_xlim(-.03, 1.03); ax.set_ylim(0, 1.05)
    ax.set_xticks([0, .5, 1]); ax.tick_params(labelsize=8)

fig, axes = plt.subplots(2, len(VS), figsize=(12, 5.2))
fig.subplots_adjust(hspace=.42, wspace=.28)

for j, v in enumerate(VS):
    mu_mass = upper_mass(v)
    ymax = max(0.12, mu_mass.max()*1.15)
    panel_bars(axes[0, j], mu_mass,
               rf"$\mathrm{{Var}}(P)={v:.3g}$,  AUC$={auc_upper(v):.3f}$", ymax)
    locs, masses = lower_stems(v)
    panel_stems(axes[1, j], locs, masses, rf"AUC$={auc_lower(v):.3f}$")

axes[0, 0].set_ylabel("max-AUC law\n(clipped uniform)", fontsize=9)
axes[1, 0].set_ylabel("min-AUC law\n(boundary two-point)", fontsize=9)
for j in range(len(VS)):
    axes[1, j].set_xlabel("score $p$", fontsize=9)

handles = [Patch(fc=C0, alpha=.9, label=r"mass with $Y=0$  (no rain)"),
           Patch(fc=C1, alpha=.9, label=r"mass with $Y=1$  (rain)")]
fig.legend(handles=handles, loc="upper center", ncol=2, fontsize=9,
           frameon=False, bbox_to_anchor=(0.5, 1.005))
fig.suptitle(r"Extremal calibrated score distributions at $\mu=1/2$:  in each score bin, "
             r"the $Y{=}1$ fraction equals $p$ (calibration)",
             y=1.055, fontsize=11)
fig.savefig("extremal_densities.png", dpi=170, bbox_inches="tight")
print("written")
