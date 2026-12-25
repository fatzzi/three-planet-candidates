"""Could each signal be two similar stars eclipsing each other at twice the period? python3 4_twice_the_period.py
Fits every folded transit with (a) a planet at the listed period and (b) two equal M dwarfs at twice the period, each with half of
the light. Both use a 25 % prior on the stellar density. Prints how much better the planet fits (difference in chi-squared of the
data; the error is from resampling whole transits), and the planet's radius if the host is an equal pair and the planet orbits one star.
The pixel and TGLC light curves come from the same images, so their differences should not be added."""
from concurrent.futures import ProcessPoolExecutor
import batman, numpy as np, pandas as pd
from scipy.optimize import minimize

FITS = pd.read_csv('data/fit_parameters.csv').set_index(['tic', 'method'])
POINTS = pd.read_csv('data/transit_windows.csv.gz')
# 2MASS K magnitude and distance (pc)
STARS = {237217148: (13.118, 418.55), 367855461: (12.991, 297.80), 272751709: (13.275, 281.07)}
GRID = np.linspace(-.3, .3, 601)

def mann_radius(mk):
    """Radius of an M dwarf in solar radii from its absolute K magnitude (Mann et al. 2015)."""
    return 1.9515 - .3520 * mk + .01680 * mk**2

def pair_radius(tic):
    """Radius of each star if the light comes from two equal stars."""
    k, dist = STARS[tic]
    return mann_radius(k - 5 * np.log10(dist / 10) + 2.5 * np.log10(2))

def curve(k, b, a, period, exposure):
    m = batman.TransitParams()
    m.t0, m.per, m.rp, m.a, m.ecc, m.w, m.u, m.limb_dark = 0, period, k, a, 0, 90, [.25, .3], 'quadratic'
    m.inc = np.degrees(np.arccos(min(b / a, 1)))
    return batman.TransitModel(m, GRID, supersample_factor=7, exp_time=exposure).light_curve(m) - 1

def compare(job):
    tic, method = job
    d, s = POINTS[(POINTS.tic == tic) & (POINTS.method == method)], FITS.loc[(tic, method)]
    P, y, w, ex, n = s.period_days, d.rel_flux.values, d.rel_flux_err.values**-2., d.exposure_days.values, d.transit.values
    x = d.time_btjd.values - s.mid_btjd - n * P
    bins = []                                   # 3-minute phase bins: the same least-squares answer, much faster
    for u in np.unique(ex):
        j = ex == u; _, i = np.unique(np.round(x[j] / .002), return_inverse=True); W = np.bincount(i, w[j])
        bins.append((u, np.bincount(i, w[j] * x[j]) / W, np.bincount(i, w[j] * y[j]) / W, W))
    chi = {}
    for name in ('planet', 'pair'):
        pair = name == 'pair'; period = P * (2 if pair else 1); light = .5 if pair else 1
        R = pair_radius(tic); rho0 = np.log(R / R**3) if pair else s.ln_density_tic      # equal stars: mass close to radius in solar units
        def shape(p, u):
            a = 4.2065 * (period**2 * np.exp(p[2]) * (2 if pair else 1))**(1 / 3)
            return light * curve(1. if pair else p[0], p[1], a, period, u)
        def cost(p):
            if not (.01 < p[0] < .6 and 0 <= p[1] < 1 + (1 if pair else p[0]) and -4 < p[2] < 6):
                return 1e9
            return sum((W * (yy - p[4] / 100 - np.interp(xx - p[3] / 50, GRID, shape(p, u)))**2).sum() for u, xx, yy, W in bins) + ((p[2] - rho0) / .25)**2
        best = None
        for b in ((1.2, 1.5, 1.7) if pair else (.2, .7, .9)):
            q = np.array([.13, b, rho0, 0., 0.]); simplex = [q] + [q + v for v in np.diag([.02, .08, .3, .2, .1])]
            m = minimize(cost, q, method='Nelder-Mead', options=dict(maxiter=1500, xatol=1e-4, fatol=.01, initial_simplex=simplex))
            best = m if best is None or m.fun < best.fun else best
        model = np.empty(len(x))
        for u in np.unique(ex):
            j = ex == u; model[j] = np.interp(x[j] - best.x[3] / 50, GRID, shape(best.x, u)) + best.x[4] / 100
        chi[name] = w * (y - model)**2
    _, i = np.unique(n, return_inverse=True); per_transit = np.bincount(i, chi['pair'] - chi['planet'])
    rng = np.random.default_rng(1)
    boot = [per_transit[rng.integers(0, len(per_transit), len(per_transit))].sum() for _ in range(5000)]
    return tic, method, 2 * P, per_transit.sum(), np.std(boot)

if __name__ == '__main__':
    with ProcessPoolExecutor() as pool:
        for tic, method, period, gain, err in pool.map(compare, FITS.index):
            print(f'TIC {tic} {method:5s}: planet fits better than two equal stars at {period:.4f} d by {gain:.0f} +/- {err:.0f}', flush=True)
    for tic in STARS:
        k = FITS.radius_ratio[tic].mean(); R = pair_radius(tic)
        print(f'TIC {tic}: if the host is an equal pair, each star has {R:.2f} solar radii and the planet {k * 2**.5 * R * 109.076:.1f} Earth radii')
