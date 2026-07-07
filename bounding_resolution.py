# %%
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d

# def generate_random_inverse_cdf(n_knots=10):
#     """Generates a random, valid monotonic quantile function mapping [0,1] -> [0,1]."""
#     x = np.sort(np.random.uniform(0, 1, n_knots))
#     y = np.sort(np.random.uniform(0, 1, n_knots))
    
#     # Enforce strict probability boundaries
#     x = np.insert(x, [0, len(x)], [0.0, 1.0])
#     y = np.insert(y, [0, len(y)], [0.0, 1.0])
#     return interp1d(x, y, kind='linear')


# %%
import numpy as np
from scipy.interpolate import interp1d
from scipy.optimize import brentq

def generate_random_inverse_cdf(n_knots=10):
    """Generates a random, valid asymmetric quantile function mapping [0,1] -> [0,1]
    with an area under the curve (mean) of exactly 0.5.
    """
    x = np.sort(np.random.uniform(0, 1, n_knots))
    y = np.sort(np.random.uniform(0, 1, n_knots))
    
    # Enforce strict probability boundaries
    x = np.insert(x, [0, len(x)], [0.0, 1.0])
    y = np.insert(y, [0, len(y)], [0.0, 1.0])
    
    dx = np.diff(x)
    
    # Objective function: calculate the area for a given power p and subtract 0.5
    # Since y is sorted from 0 to 1, y^p preserves strict monotonicity for any p > 0.
    def area_objective(p):
        y_warped = y ** p
        mean_p = np.sum(dx * (y_warped[:-1] + y_warped[1:]) / 2.0)
        return mean_p - 0.5

    # Find the exact power p that yields an area of 0.5
    # We set a wide bracket for the power [1e-5, 1e5] to catch extreme shapes
    try:
        best_p = brentq(area_objective, 1e-5, 1e5)
        
        y = y ** best_p
    except ValueError:
        # Fallback in case of numerical edge cases (highly unlikely with random uniforms)
        pass

    return interp1d(x, y, kind='linear'), x, y

# plot one example random quantile function
plt.figure(figsize=(6, 4))
example_knots = np.random.randint(5, 15)
example_inv_cdf, example_x, example_y = generate_random_inverse_cdf(n_knots=example_knots)
u_values = np.linspace(0, 1, 100)
plt.plot(u_values, example_inv_cdf(u_values), label='Random Quantile Function')
plt.xlabel('u')
plt.ylabel('Quantile')
plt.title('Example Random Quantile Function')
plt.legend()
plt.show()

# %%

# %%
import numpy as np
from scipy.optimize import brentq

aucs = []
variances = []

n_realizations = 10000

for _ in range(n_realizations):
    random_knots = np.random.randint(5, 15)
    
    # 1. Generate the knots matching the original process
    x = np.sort(np.random.uniform(0, 1, random_knots))
    y = np.sort(np.random.uniform(0, 1, random_knots))
    x = np.insert(x, [0, len(x)], [0.0, 1.0])
    y = np.insert(y, [0, len(y)], [0.0, 1.0])
    
    # Clip only the inner elements slightly if you want to avoid 0^p numerical issues, 
    # but keeping absolute 0 and 1 at the boundaries is critical for a valid CDF.
    y[1:-1] = np.clip(y[1:-1], 1e-7, 1.0 - 1e-7)
    
    dx = np.diff(x)
    y_low = y[:-1]
    y_high = y[1:]
    
    # 2. Analytical objective function to find the warping power 'p'
    # The exact integral of y^p over a linear segment from y_low to y_high is:
    # dx * (y_high**(p+1) - y_low**(p+1)) / ((p + 1) * (y_high - y_low))
    # We use np.where to safely handle any flat segments where y_high == y_low.
    def analytical_area_objective(p):
        dy = y_high - y_low
        
        # Avoid division by zero for flat segments
        with np.errstate(divide='ignore', invalid='ignore'):
            segment_integrals = dx * (y_high**(p + 1) - y_low**(p + 1)) / ((p + 1) * dy)
        
        # If y_high == y_low, the integral simplifies to dx * y_low^p
        flat_mask = dy == 0
        if np.any(flat_mask):
            segment_integrals[flat_mask] = dx[flat_mask] * (y_low[flat_mask]**p)
            
        return np.sum(segment_integrals) - 0.5

    try:
        # Find the exact power p that yields an area of 0.5
        best_p = brentq(analytical_area_objective, 1e-5, 1e5)
        if abs(analytical_area_objective(best_p)) > 1e-8:      # or check resulting mean_p is really ≈0.5
            continue                # discard this realization
        
    except ValueError:
        continue # Skip if the root bracket fails

    # 3. Apply the warping power analytically to get the final segment endpoints
    y_low_warped = y_low ** best_p
    y_high_warped = y_high ** best_p
    dy_warped = y_high_warped - y_low_warped

    # 4. Exact piecewise analytical integration of the warped functions
    # Mean (Integral of P) is guaranteed to be 0.5 by our root finder
    mean_p = np.sum(dx * (y_low_warped + y_high_warped) / 2.0)
    # 2. NUMERICAL INTEGRATION CHECK
    # High-density grid sampling across [0, 1]
    y_warped = y ** best_p
    u_fine = np.linspace(0, 1, 100000)
    # Reconstruct the continuous function using your true x and warped y knots
    quantile_fine = np.interp(u_fine, x, y_warped)

    # The mean of a quantile function over [0, 1] is exactly E[X]
    E_X_numerical = np.mean(quantile_fine)

    # Integral of P^2: The function is linear between x-knots, so we integrate 
    # (y_low_warped + (dy_warped/dx)*(t - x_low))^2 over each dx segment.
    # This evaluates cleanly to the formula you used, applied to the warped values:
    mean_p_sq = np.sum(dx * (y_low_warped**2 + y_low_warped * y_high_warped + y_high_warped**2) / 3.0)
    
    # 5. Calculate final exact metrics
    var_p = mean_p_sq - (mean_p ** 2)
    # expected_auc = 0.5 + (var_p / (2 * mean_p * (1 - mean_p)))
    expected_auc = np.trapezoid((1 - quantile_fine) * (mean_p - np.cumsum(quantile_fine) / len(u_fine)), u_fine) / (mean_p * (1 - mean_p))
    
    variances.append(var_p)
    aucs.append(expected_auc)

# plot one warped quantile function for visualization
# Reconstruct the continuous warped y-values from the segments
# y_low_warped contains all knots from index 0 to N-1, and the very last point is y_high_warped[-1]
y_plot = np.append(y_low_warped, y_high_warped[-1])

plt.figure(figsize=(6, 4))

# Plot the exact piecewise linear function using the true x-knots
plt.plot(x, y_plot, marker='o', label='Warped Quantile Function', color='tab:blue')

# Optional: Draw a line at y=0.5 to visually check the "area under the curve" balance
plt.axhline(0.5, color='gray', linestyle='--', alpha=0.5)

plt.xlabel('Probability (u)')
plt.ylabel('Quantile Value')
plt.title(f'Valid Quantile Function (Power p = {best_p:.3f})')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()


# %%

# import numpy as np

# def spike_slab_upper_knots(v, eps=1e-9):
#     """Quantile-function knots for the AUC-MAXIMIZING distribution at target Var(P)=v, mean=0.5."""
#     if v <= 1/12:
#         t = np.sqrt(3*v)
#         a, b = 0.5 - t, 0.5 + t
#         x = np.array([0.0, eps, 1 - eps, 1.0])
#         y = np.array([0.0, a,   b,       1.0])
#     else:
#         lam = 3 - 12*v
#         atom = (1 - lam/2) / 2          # mass pinned at each boundary (0 and 1)
#         x = np.array([0.0, atom, 1 - atom, 1.0])
#         y = np.array([0.0, 0.0,  1.0,      1.0])
#     return x, y

# def spike_slab_lower_knots(v, eps=1e-9):
#     """Quantile-function knots for the AUC-MINIMIZING (boundary two-point) distribution at target Var(P)=v."""
#     b = 0.5 + 2*v
#     q = 2*v / b
#     x = np.array([0.0, q, q + eps, 1 - eps, 1.0])
#     y = np.array([0.0, 0.0, b,     b,       1.0])
#     return x, y

# def var_and_auc_from_knots(x, y):
#     """Exact variance and AUC via closed-form cubic integration (no trapz/cumsum discretization)."""
#     dx = np.diff(x)
#     y_low, y_high = y[:-1], y[1:]
#     mean_p = np.sum(dx * (y_low + y_high) / 2.0)
#     mean_p_sq = np.sum(dx * (y_low**2 + y_low*y_high + y_high**2) / 3.0)
#     var_p = mean_p_sq - mean_p**2

#     total, G0 = 0.0, 0.0
#     for i in range(len(dx)):
#         L = dx[i]
#         y0, y1 = y_low[i], y_high[i]
#         k = (y1 - y0) / L if L > 0 else 0.0
#         a0, a1 = 1 - y0, -k
#         b0, b1, b2 = mean_p - G0, -y0, -k / 2
#         c0, c1 = a0*b0, a0*b1 + a1*b0
#         c2, c3 = a0*b2 + a1*b1, a1*b2
#         total += c0*L + c1*L**2/2 + c2*L**3/3 + c3*L**4/4
#         G0 += y0*L + (k/2)*L**2

#     return var_p, total / (mean_p * (1 - mean_p))

# # --- generate points tracing both bounds, and fold them into your existing arrays ---
# v_grid = np.linspace(1e-4, 0.25 - 1e-4, 80)

# extremal_upper_v, extremal_upper_auc = [], []
# extremal_lower_v, extremal_lower_auc = [], []
# for v in v_grid:
#     vp, auc = var_and_auc_from_knots(*spike_slab_upper_knots(v))
#     extremal_upper_v.append(vp); extremal_upper_auc.append(auc)
#     vp, auc = var_and_auc_from_knots(*spike_slab_lower_knots(v))
#     extremal_lower_v.append(vp); extremal_lower_auc.append(auc)

# variances = list(variances) + extremal_upper_v + extremal_lower_v
# aucs = list(aucs) + extremal_upper_auc + extremal_lower_auc


# %%

def discretize_lower(v, n=1500):
    """Two-point (spike-and-slab) AUC-MINIMIZING distribution at Var(P)=v."""
    b = 0.5 + 2*v
    q = 2*v / b
    x = np.array([0.0, b])
    w = np.array([q, 1 - q])
    return x, w

def discretize_upper(v, n=1500):
    """Uniform / clipped-uniform AUC-MAXIMIZING distribution at Var(P)=v."""
    if v <= 1/12:
        t = np.sqrt(3*v)
        a, b = 0.5 - t, 0.5 + t
        x = np.linspace(a, b, n)
        w = np.full(n, 1.0/n)
        return x, w
    else:
        lam = 3 - 12*v
        atom = (1 - lam/2) / 2
        cont_mass = 1 - 2*atom
        n_cont = n - 2
        x_cont = np.linspace(0, 1, n_cont + 2)[1:-1]
        w_cont = np.full(n_cont, cont_mass / n_cont)
        x = np.concatenate([[0.0], x_cont, [1.0]])
        w = np.concatenate([[atom], w_cont, [atom]])
        return x, w

def stats(x, w):
    mean = np.sum(w * x)
    var = np.sum(w * x**2) - mean**2
    delta = 0.0
    chunk = 2000
    for i in range(0, len(x), chunk):
        xi, wi = x[i:i+chunk], w[i:i+chunk]
        D = np.abs(xi[:, None] - x[None, :])
        delta += np.sum(wi[:, None] * w[None, :] * D)
    return mean, var, delta

# --- generate the transport-path points and fold them into your existing arrays ---
v_grid = np.linspace(1e-3, 0.25 - 1e-3, 15)   # variance levels to sweep
t_grid = np.linspace(0, 1, 25)                 # transport parameter, lower -> upper

transport_v, transport_auc = [], []
for v in v_grid:
    x_lo, w_lo = discretize_lower(v)
    x_hi, w_hi = discretize_upper(v)
    x_all = np.concatenate([x_lo, x_hi])
    for t in t_grid:
        w_all = np.concatenate([(1-t)*w_lo, t*w_hi])
        mean, var, delta = stats(x_all, w_all)
        transport_v.append(var)
        transport_auc.append(0.5 + delta)


# %%

# --- Extreme Baseline 1: Perfect 0 or 1 predictions (Maximal Resolution) ---
auc_binary = 1.0
var_binary = 0.25

# --- Extreme Baseline 2: Constant predictions (Minimal Resolution) ---
auc_constant = 0.5
var_constant = 0.0

# --- Define the analytical boundary domains ---
# Variance ranges from 0 (constant) to 0.25 (perfect binary)
v_space = np.linspace(0, 0.25, 200)

lower_bound = 0.5 + 2 * v_space

def auc_upper_bound(v):
    v = np.asarray(v)
    return np.where(v <= 1/12,
                     0.5 + (2/np.sqrt(3))*np.sqrt(v),
                     5/8 + 3*v - 6*v**2)

def auc_lower_bound(v):
    v = np.asarray(v)
    return 0.5 + 4*v/(1 + 4*v)

upper_bound = auc_upper_bound(v_space)
lower_bound = auc_lower_bound(v_space)

# Plotting
plt.figure(figsize=(9, 6))

# Cloud of realizations
plt.scatter(variances, aucs, alpha=0.05, color='darkviolet', edgecolors='none', s=5, label='Random Marginals')

# add the bounds
plt.plot(v_space, lower_bound, color='orange', linestyle='--', linewidth=2, label=r'Lower Bound: $0.5 + 4v/(1 + 4v)$')
plt.plot(v_space, upper_bound, color='green', linestyle='--', linewidth=2, label=r'Upper Bound: $0.5 + (2/\sqrt{3})\sqrt{v}$ for $v \leq 1/12$, else $5/8 + 3v - 6v^2$')

# Overlay the extreme landmarks
plt.scatter([var_binary], [auc_binary], color='red', edgecolors='black', s=150, marker='*', zorder=5, label='Perfect Binary (0 or 1)')
plt.scatter([var_constant], [auc_constant], color='blue', edgecolors='black', s=150, marker='o', zorder=5, label='Constant (0.5)')

plt.scatter(transport_v, transport_auc, color='steelblue', s=8, alpha=0.6,
            marker='.', label='Transport path (lower→upper, fixed Var)', zorder=5)

plt.xlabel(r'Variance of P, $\operatorname{Var}(P)$')
plt.ylabel(r'AUC')
plt.title(r'AUC vs. $\operatorname{Var}(P)$ with Theoretical Boundaries')
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend(loc='lower right')
plt.xlim(-0.01, 0.26)
plt.ylim(0.45, 1.03)


plt.show()
# %%
