"""
Class-conditional score distributions of the extremal laws at base rate mu = 1/2.

For a calibrated model, Bayes' rule gives
    f_{P|Y=1}(p) = (p / mu) f_P(p),   f_{P|Y=0}(p) = ((1-p)/(1-mu)) f_P(p).
Hence the mixture-weighted halves reconstruct the marginal exactly:
    mu f_{P|Y=1}(p) + (1-mu) f_{P|Y=0}(p) = [p + (1-p)] f_P(p) = f_P(p).
At mu = 1/2 this reads  (1/2) f_{P|Y=1} + (1/2) f_{P|Y=0} = f_P.

Both extremal laws are mixtures of a uniform density and point masses, so the
split is drawn exactly, with no binning.  On the uniform part the Y=1 share
p f_P(p) is linear in p, so the Y=0 (blue) and Y=1 (orange) regions are two
trapezoids stacked under the flat marginal density, separated by the straight
line (1-p) f_P(p): the orange fraction rising linearly from 0 to 1 across the
score axis is a direct picture of calibration.  A point mass m at score p is a
stem of height m, split in the same ratio (1-p) : p.  Top row: AUC-maximising
law (clipped uniform).  Bottom: AUC-minimising law (boundary two-point).
Columns: increasing Var(P).
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
plt.rcParams["pdf.fonttype"] = 42  # embed TrueType rather than Type 3 fonts

C0, C1 = "#4C72B0", "#DD8452"      # Y = 0 (no rain) , Y = 1 (rain)
INK = "0.25"                       # atom labels and legend marker
VS = [0.03, 0.08, 0.1667, 0.24]

def upper_law(v):
    """Clipped-uniform maximiser: support [a, b], density height h, atom mass at 0 and at 1."""
    if v <= 1/12:
        s = np.sqrt(3*v)
        return 0.5 - s, 0.5 + s, 1 / (2*s), 0.0
    atom = (12*v - 1) / 4
    return 0.0, 1.0, 1 - 2*atom, atom

def lower_stems(v):
    """Exact atom locations and masses for the boundary two-point minimiser."""
    q, b = 4*v/(1+4*v), 0.5 + 2*v
    return np.array([0.0, b]), np.array([q, 1 - q])

def auc_upper(v):
    return 0.5 + ((1/8 + 3*v - 6*v**2) if v > 1/12 else (2/np.sqrt(3))*np.sqrt(v))
def auc_lower(v):
    return 0.5 + 4*v/(1+4*v)

def draw_uniform(ax, a, b, h):
    """Density h on [a, b] as two trapezoids: Y=0 share (1-p)h below, Y=1 share p h above."""
    xs = [a, b, b, a]
    ax.fill(xs, [0, 0, (1-b)*h, (1-a)*h], color=C0, lw=0)
    ax.fill(xs, [(1-a)*h, (1-b)*h, h, h], color=C1, lw=0)
    ax.plot([a, b], [(1-a)*h, (1-b)*h], color="white", lw=0.6, solid_capstyle="butt")

def draw_atom(ax, p, m):
    """Point mass m at score p: a stem whose Y=0 / Y=1 segments have lengths (1-p)m and p m."""
    kw = dict(lw=3.2, solid_capstyle="butt")
    ax.plot([p, p], [0, m], color="white", lw=5, solid_capstyle="butt")  # halo over the density
    ax.plot([p, p], [0, (1-p)*m], color=C0, **kw)
    ax.plot([p, p], [(1-p)*m, m], color=C1, **kw)
    ax.plot(p, m, "o", ms=5.5, color=C1 if p > 0 else C0, mec="white", mew=0.8)
    side = 1 if p < 0.5 else -1                  # label on the inward side of the stem
    ax.annotate(f"{m:.2f}", (p, m), xytext=(5*side, 0), textcoords="offset points",
                ha="left" if side > 0 else "right", va="center", fontsize=7.5, color=INK,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))

def style(ax, title):
    ax.set_title(title, fontsize=9)
    ax.set_xlim(-.05, 1.05)
    ax.set_xticks([0, .5, 1]); ax.tick_params(labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)

def label_atoms(ax, ps):
    """Keep the 0 / 0.5 / 1 tick marks unlabelled and put the score labels, each with a tick, at the atoms."""
    ax.set_xticklabels([])
    ax.xaxis.remove_overlapping_locs = False     # else the atom at 0 is dropped under the major tick
    ax.set_xticks(ps, [f"{p:.2g}" for p in ps], minor=True)
    rc = plt.rcParams                            # atom ticks drawn like the major ticks
    ax.tick_params(axis="x", which="minor", labelsize=8, length=rc["xtick.major.size"],
                   width=rc["xtick.major.width"], pad=rc["xtick.major.pad"])

fig, axes = plt.subplots(2, len(VS), figsize=(12, 5.2), sharey="row")
fig.subplots_adjust(hspace=.42, wspace=.12)

for j, v in enumerate(VS):
    ax = axes[0, j]
    a, b, h, atom = upper_law(v)
    draw_uniform(ax, a, b, h)
    if atom > 0:
        draw_atom(ax, 0.0, atom); draw_atom(ax, 1.0, atom)
    style(ax, rf"resolution $v={v:.3g}$,  AUC$={auc_upper(v):.3f}$")

    ax = axes[1, j]
    ps, ms = lower_stems(v)
    for p, m in zip(ps, ms):
        draw_atom(ax, p, m)
    style(ax, rf"AUC$={auc_lower(v):.3f}$")
    label_atoms(ax, ps)

axes[0, 0].set_ylim(0, 1.9)
axes[1, 0].set_ylim(0, 1.05)
axes[0, 0].set_ylabel("max-AUC law (clipped uniform)\ndensity; stems: point mass", fontsize=9)
axes[1, 0].set_ylabel("min-AUC law (boundary two-point)\npoint mass", fontsize=9)
for j in range(len(VS)):
    axes[1, j].set_xlabel("score $p$", fontsize=9)

handles = [Patch(fc=C0, label=r"$Y=0$  (no rain)"),
           Patch(fc=C1, label=r"$Y=1$  (rain)"),
           Line2D([], [], color=INK, lw=1.5, marker="o", ms=5, mfc=INK, mec="white",
                  label="point mass (stem height = probability)")]
fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=9,
           frameon=False, bbox_to_anchor=(0.5, 1.005))
fig.suptitle(r"Extremal laws of $\mathbb{E}[Y\mid P]$ at $\mu=1/2$, drawn as calibrated forecasts:  at every score $p$, "
             r"the $Y{=}1$ fraction equals $p$ (calibration)",
             y=1.055, fontsize=11)
fig.savefig("manuscript/extremal_densities.pdf", bbox_inches="tight")
print("written")
