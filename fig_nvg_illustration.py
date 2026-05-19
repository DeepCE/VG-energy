"""
Figure 3: NVG illustration with backward features.
Shows a short window of innovations with NVG edges drawn,
highlighting backward edges of the current (last) node.
"""

import numpy as np
import matplotlib.pyplot as plt
import os

from preprocessing import preprocess
from innovations import compute_innovations, ALPHA_TCN
from visibility_graph import build_nvg

OUT = os.path.join(os.path.dirname(__file__), "..", "results")

# --- Extract a representative window from PJM ---
data     = preprocess("PJM")
eps      = compute_innovations(data["detrended"], ALPHA_TCN["PJM"])
eps_vals = eps.values

# Find a window where d_t^- >= 3 and ell_t^- > d_t^- (illustrative asymmetry)
W = 18
best_start = 0
best_score = -1
for s in range(0, len(eps_vals) - W, 1):
    win = eps_vals[s:s+W]
    G_tmp = build_nvg(win)
    i_last = W - 1
    bwd = [(j, i_last) for j in range(W) if G_tmp.has_edge(j, i_last) and j < i_last]
    if len(bwd) < 3:
        continue
    dists = [i_last - j for (j, _) in bwd]
    deg   = len(bwd)
    mx    = max(dists)
    if mx <= deg:
        continue
    # Score: reward large gap between ell and deg, and visual range
    score = (mx - deg) + 0.3 * (win.max() - win.min())
    if score > best_score:
        best_score = score
        best_start = s

window = eps_vals[best_start: best_start + W]
n      = len(window)

# Build NVG on window
G = build_nvg(window)

# Backward edges of the LAST node (index n-1) define the backward visible
# neighbourhood N_t^- on which the aggregate cumulants of the locality
# module are computed.
i_curr = n - 1
bwd_edges = [(j, i_curr) for j in range(n) if G.has_edge(j, i_curr) and j < i_curr]

# --- Plot ---
fig, ax = plt.subplots(1, 1, figsize=(10, 4.5))
x  = np.arange(n)
y  = window

# Draw only the backward edges of the current node: these define
# the backward visible neighbourhood N_t^- on which the aggregate
# cumulants are computed (other NVG edges are intentionally
# omitted to keep the figure focused on the locality module).
bwd_set = set(j for (j, _) in bwd_edges)
for (u, v) in G.edges():
    is_bwd_curr = (u in bwd_set and v == i_curr) or \
                  (v in bwd_set and u == i_curr)
    if not is_bwd_curr:
        continue
    xu, xv = u, v
    yu, yv = y[u], y[v]
    d = abs(xv - xu)
    mid_x = (xu + xv) / 2
    arc_y = min(yu, yv) - 0.02 * d
    t  = np.linspace(0, 1, 40)
    bx = (1-t)**2 * xu + 2*(1-t)*t * mid_x + t**2 * xv
    by = (1-t)**2 * yu + 2*(1-t)*t * arc_y  + t**2 * yv
    ax.plot(bx, by, color="firebrick", lw=1.8, alpha=0.85, zorder=4)

# Draw bars (time series)
ax.bar(x[:-1], window[:-1], color="steelblue", alpha=0.55,
       width=0.6, zorder=3)
ax.bar(x[-1:], window[-1:], color="firebrick", alpha=0.75,
       width=0.6, zorder=3, label=f"Current node ($t$)")

# Annotate the backward visible neighbourhood with the aggregate-cumulant
# vocabulary of the locality module (Sec. 4.3): no numerical values, only
# the symbolic feature set computed on N_t^-.
ax.annotate(
    r"Aggregate cumulants on $\mathcal{N}_t^{-}$:"
    "\n"
    r"$\{\bar z_N,\ \overline{z^{2}}_N,\ \hat\gamma_{1,N},\ \hat\kappa_N\}$",
    xy=(i_curr, window[i_curr]),
    xytext=(i_curr - 5.5, window.max() * 0.75),
    fontsize=9,
    color="firebrick",
    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="firebrick", alpha=0.85),
    arrowprops=dict(arrowstyle="->", color="firebrick", lw=1.0)
)

ax.axhline(0, color="gray", lw=0.6, ls="--", alpha=0.4)
ax.set_xlabel("Time index", fontsize=10)
ax.set_ylabel(r"$\varepsilon_t$", fontsize=10)
ax.set_title("Natural Visibility Graph --- backward visible neighbourhood", fontsize=10)
ax.tick_params(labelsize=8)
ax.grid(True, alpha=0.2)

# No legend: the figure is self-explanatory through the bar
# colouring (red = current node, blue = past nodes), the red arcs
# (= backward edges defining N_t^-), and the annotation pointing
# to the aggregate-cumulant vocabulary of the locality module.


plt.tight_layout()
path_pdf = os.path.join(OUT, "fig3_nvg_illustration.pdf")
path_png = os.path.join(OUT, "fig3_nvg_illustration.png")
plt.savefig(path_pdf, dpi=200, bbox_inches="tight")
plt.savefig(path_png, dpi=180, bbox_inches="tight")
plt.close()
print(f"Saved: {path_pdf}")
print(f"Saved: {path_png}")
