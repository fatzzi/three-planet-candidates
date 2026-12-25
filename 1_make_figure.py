"""Draw Figure 1 of the paper from the data in this package: python3 1_make_figure.py
Writes figure1.pdf and figure1.png. If fit_parameters_refit.csv exists (made by 3_fit_transits.py), it can be
used instead of the published fit: python3 1_make_figure.py fit_parameters_refit.csv"""
import sys
import batman, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, numpy as np, pandas as pd

fits = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else 'data/fit_parameters.csv').set_index(['tic', 'method'])
points = pd.read_csv('data/transit_windows.csv.gz')
INK, MUTED, GRID = '#191919', '#666666', '#e1e0d9'
plt.rcParams.update({'font.size': 9, 'text.color': INK, 'axes.labelcolor': MUTED, 'xtick.color': MUTED, 'ytick.color': MUTED,
                     'axes.edgecolor': GRID, 'axes.spines.top': False, 'axes.spines.right': False})
METHODS = [('pixel', '#257de0', 'o', 'Pixel photometry (Sectors 14–86)'), ('TGLC', '#f47230', 's', 'TGLC (Sectors 14–55)')]

def model(p, period, x):
    """Transit curve in per cent for the fitted radius ratio, impact parameter and stellar density."""
    m = batman.TransitParams()
    m.t0, m.per, m.rp, m.ecc, m.w, m.u, m.limb_dark = 0, period, p.radius_ratio, 0, 90, [.25, .3], 'quadratic'
    m.a = 4.2065 * (period**2 * np.exp(p.ln_density))**(1 / 3)
    m.inc = np.degrees(np.arccos(p.impact / m.a))
    return 100 * (batman.TransitModel(m, x, supersample_factor=7, exp_time=.0208).light_curve(m) - 1)

def fold(d, period, mid, baseline, width=.25 / 24):
    """Weighted means in 15-minute bins of time from mid-transit."""
    x = ((d.time_btjd - mid + period / 2) % period - period / 2).values
    _, i, n = np.unique(np.floor(x / width), return_inverse=True, return_counts=True)
    w = d.rel_flux_err.values**-2.; W = np.bincount(i, w); g = n > 8
    return (24 * np.bincount(i, w * x) / W)[g], (100 * np.bincount(i, w * (d.rel_flux.values - baseline)) / W)[g], (100 * W**-.5)[g]

fig, axes = plt.subplots(1, 3, figsize=(8.6, 3.1), sharey=True, constrained_layout=True)
grid = np.linspace(-.17, .17, 400)
for ax, tic in zip(axes, [237217148, 367855461, 272751709]):
    period, mid = fits.loc[(tic, 'pixel'), ['period_days', 'mid_btjd']]
    for method, colour, marker, label in METHODS:
        p = fits.loc[(tic, method)]
        x, y, e = fold(points[(points.tic == tic) & (points.method == method)], period, mid, p.baseline)
        ax.errorbar(x, y, e, fmt=marker, ms=4.5, color=colour, mec='white', mew=.6, elinewidth=1, label=label, zorder=3)
        ax.plot(grid * 24, model(p, period, grid), color=colour, lw=1.3, alpha=.8, zorder=2)
    ax.set_title(f'TIC {tic}, P = {period:.4f} d', loc='left', fontsize=10, color=INK)
    ax.set_xlim(-4, 4); ax.set_xlabel('Hours from mid-transit'); ax.grid(axis='y', color=GRID, lw=.7); ax.set_axisbelow(True); ax.tick_params(length=0)
axes[0].set_ylabel('Relative flux (%)')
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc='outside lower center', ncol=2)
fig.savefig('figure1.pdf'); fig.savefig('figure1.png', dpi=170)
print('wrote figure1.pdf and figure1.png')
