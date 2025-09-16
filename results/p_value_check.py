import numpy as np
from scipy import stats

# load your paired errors
t_chord = np.load('results/static_tracking/dist_85mm/with_chord/trans_errs.npy')
t_no    = np.load('results/static_tracking/dist_85mm/without_chord/trans_errs.npy')
d_t     = t_chord - t_no

r_chord = np.load('results/static_tracking/dist_85mm/with_chord/rot_errs.npy')
r_no    = np.load('results/static_tracking/dist_85mm/without_chord/rot_errs.npy')
d_r     = r_chord - r_no

# 1) Wilcoxon signed-rank (tests median=0 under symmetry)
w_t, p_t = stats.wilcoxon(d_t, zero_method='wilcox', alternative='two-sided')
w_r, p_r = stats.wilcoxon(d_r, zero_method='wilcox', alternative='two-sided')

print(f"Translation Wilcoxon: W = {w_t:.3f}, p = {p_t:.3f}")
print(f"Rotation    Wilcoxon: W = {w_r:.3f}, p = {p_r:.3f}")

# 2) (Optionally) Sign test — a pure median test using only signs
# (requires SciPy ≥1.9 for stats.sign_test)
try:
    s_t, psign_t = stats.sign_test(d_t, mu0=0)
    s_r, psign_r = stats.sign_test(d_r, mu0=0)
    print(f"Translation Sign test: s = {s_t}, p = {psign_t:.3f}")
    print(f"Rotation    Sign test: s = {s_r}, p = {psign_r:.3f}")
except AttributeError:
    print("Sign‐test not available in this SciPy version.")
