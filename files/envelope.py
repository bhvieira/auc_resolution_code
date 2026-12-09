import matplotlib
matplotlib.use("Agg")
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple
plt.rcParams["pdf.fonttype"] = 42  # embed TrueType rather than Type 3 fonts
from scipy.interpolate import interp1d
from scipy.optimize import brentq

np.random.seed(0)

def generate_random_inverse_cdf(n_knots=10):
    x = np.sort(np.random.uniform(0, 1, n_knots))
    y = np.sort(np.random.uniform(0, 1, n_knots))
    x = np.insert(x, [0, len(x)], [0.0, 1.0])
    y = np.insert(y, [0, len(y)], [0.0, 1.0])
    dx = np.diff(x)

    def area_objective(p):
        y_warped = y ** p
        mean_p = np.sum(dx * (y_warped[:-1] + y_warped[1:]) / 2.0)
        return mean_p - 0.5

    try:
        best_p = brentq(area_objective, 1e-5, 1e5)
        y = y ** best_p
    except ValueError:
        pass
    return interp1d(x, y, kind='linear'), x, y

aucs = []
variances = []
n_realizations = 6000

for _ in range(n_realizations):
    random_knots = np.random.randint(5, 15)
    x = np.sort(np.random.uniform(0, 1, random_knots))
    y = np.sort(np.random.uniform(0, 1, random_knots))
    x = np.insert(x, [0, len(x)], [0.0, 1.0])
    y = np.insert(y, [0, len(y)], [0.0, 1.0])
    y[1:-1] = np.clip(y[1:-1], 1e-7, 1.0 - 1e-7)

    dx = np.diff(x)
    y_low = y[:-1]
    y_high = y[1:]
    dy = y_high - y_low
    flat_mask = dy == 0

    def power_moment(q):
        """Exact E[Q0(U)^q] for the piecewise-linear Q0, integrated segment by segment."""
        with np.errstate(divide='ignore', invalid='ignore'):
            segment_integrals = dx * (y_high**(q + 1) - y_low**(q + 1)) / ((q + 1) * dy)
        segment_integrals[flat_mask] = dx[flat_mask] * (y_low[flat_mask]**q)
        return np.sum(segment_integrals)

    def analytical_area_objective(p):
        return power_moment(p) - 0.5

    try:
        best_p = brentq(analytical_area_objective, 1e-5, 1e5)
        if abs(analytical_area_objective(best_p)) > 1e-8:
            continue
    except ValueError:
        continue

    # moments and AUC of the warped law Q_p(u) = Q0(u)^p itself (mean 1/2 by construction)
    mean_p = power_moment(best_p)
    var_p = power_moment(2 * best_p) - mean_p ** 2
    u_fine = np.linspace(0, 1, 200001)
    quantile_fine = np.interp(u_fine, x, y) ** best_p
    gini_delta = 2 * np.trapezoid((2 * u_fine - 1) * quantile_fine, u_fine)  # E|P1 - P2|
    expected_auc = 0.5 + gini_delta / (4 * mean_p * (1 - mean_p))  # AUC-Gini identity
    variances.append(var_p)
    aucs.append(expected_auc)

# closed-form envelope, derived analytically in the preprint
def auc_upper_bound(v):
    v = np.asarray(v)
    return np.where(v <= 1/12,
                     0.5 + (2/np.sqrt(3))*np.sqrt(v),
                     5/8 + 3*v - 6*v**2)

def auc_lower_bound(v):
    v = np.asarray(v)
    return 0.5 + 4*v/(1 + 4*v)

v_space = np.linspace(0, 0.25, 400)
lower_bound = auc_lower_bound(v_space)

# the two portions of the upper envelope, each drawn over the whole range of v:
# where it is the envelope (green) and where it is not (grey); they meet, tangentially, at v = 1/12
def upper_sqrt(v):
    return 0.5 + (2/np.sqrt(3))*np.sqrt(v)

def upper_quad(v):
    return 5/8 + 3*v - 6*v**2

v_left = np.linspace(0, 1/12, 200)
v_right = np.linspace(1/12, 0.25, 300)

variances = np.array(variances)
aucs = np.array(aucs)
viol_upper = np.sum(aucs > auc_upper_bound(variances) + 1e-3)
viol_lower = np.sum(aucs < auc_lower_bound(variances) - 1e-3)
print("n kept:", len(variances), "upper violations:", viol_upper, "lower violations:", viol_lower)
print("max AUC seen:", aucs.max(), "at v=", variances[np.argmax(aucs)])
print("min AUC seen:", aucs.min(), "at v=", variances[np.argmin(aucs)])

LOWER, UPPER_SQRT, UPPER_QUAD = '#d95f02', '#1b9e77', '#0072B2'
plt.figure(figsize=(7, 5.5))
plt.scatter(variances, aucs, alpha=0.12, color='darkviolet', edgecolors='none', s=6, label='Random calibrated score distributions')
plt.plot(v_space, lower_bound, color=LOWER, linestyle='--', linewidth=2.2, label='lower envelope (boundary two-point)')
plt.plot(v_right, upper_sqrt(v_right), color='0.6', linestyle='--', linewidth=1.4)
plt.plot(v_left, upper_quad(v_left), color='0.6', linestyle='--', linewidth=1.4)
sqrt_line, = plt.plot(v_left, upper_sqrt(v_left), color=UPPER_SQRT, linestyle='--', linewidth=2.2)
quad_line, = plt.plot(v_right, upper_quad(v_right), color=UPPER_QUAD, linestyle='--', linewidth=2.2)
plt.text(0.0, 0.79, r'$\frac{1}{2}+\frac{2}{\sqrt{3}}\sqrt{v}$,  $v\leq\frac{1}{12}$', color=UPPER_SQRT, fontsize=10, va='bottom')
plt.text(0.085, 0.99, r'$\frac{5}{8}+3v-6v^2$,  $v>\frac{1}{12}$', color=UPPER_QUAD, fontsize=10, va='center')
plt.text(0.115, 0.77, r'$\frac{1}{2}+\frac{4v}{1+4v}$', color=LOWER, fontsize=10, va='center')
plt.xlabel(r'resolution $v$  ($=\mathrm{Var}(P)$ for a calibrated score)')
plt.ylabel('AUC')
plt.title(r'Feasible region of (resolution, AUC), $\mu=0.5$')
plt.grid(True, linestyle='--', alpha=0.4)
handles, labels = plt.gca().get_legend_handles_labels()
handles.append((sqrt_line, quad_line))
labels.append('upper envelope (clipped uniform)')
plt.legend(handles, labels, handler_map={tuple: HandlerTuple(ndivide=None)}, loc='lower right', fontsize=8.5)
plt.xlim(-0.01, 0.26)
plt.ylim(0.48, 1.02)
plt.tight_layout()
plt.savefig('manuscript/auc_variance_envelope.pdf')
print("saved figure")
