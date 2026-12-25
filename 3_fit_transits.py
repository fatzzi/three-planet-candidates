"""Fit the transit model again to both sets of photometry: python3 3_fit_transits.py
Six parameters: radius ratio, impact parameter, stellar density (25 % prior around the TIC value), mid-transit time, period and
baseline. Affine-invariant sampler, 32 walkers, 3000 steps, first 1000 dropped. Takes some minutes.
Writes fit_parameters_refit.csv, with the same columns as data/fit_parameters.csv."""
from concurrent.futures import ProcessPoolExecutor
import batman, numpy as np, pandas as pd

START = pd.read_csv('data/fit_parameters.csv').set_index(['tic', 'method'])
POINTS = pd.read_csv('data/transit_windows.csv.gz')
WALKERS, STEPS, DROP = 32, 3000, 1000

def fit(job):
    tic, method, seed = job
    d, s = POINTS[(POINTS.tic == tic) & (POINTS.method == method)], START.loc[(tic, method)]
    t, y, e, n, ex = (d[c].values for c in ('time_btjd', 'rel_flux', 'rel_flux_err', 'transit', 'exposure_days'))
    P0, T0, L0 = s.start_period, s.start_mid_btjd, s.ln_density_tic
    grid = np.linspace(-.3, .3, 601)
    m = batman.TransitParams(); m.t0, m.per, m.rp, m.a, m.inc, m.ecc, m.w, m.u, m.limb_dark = 0, P0, .1, 10, 90, 0, 90, [.25, .3], 'quadratic'
    models = [(ex == u, batman.TransitModel(m, grid, supersample_factor=7, exp_time=u)) for u in np.unique(ex)]

    def log_prob(p):
        k, b, lrho, dT, dP, c = p
        if not (.01 < k < .6 and 0 <= b < 1 + k and -3 < lrho < 6 and abs(dT) < .05 and abs(dP) < 5e-3):
            return -1e99
        m.rp, m.a = k, 4.2065 * (P0**2 * np.exp(lrho))**(1 / 3); m.inc = np.degrees(np.arccos(min(b / m.a, 1)))
        x = t - T0 - dT - n * (P0 + dP); o = np.empty(len(t))
        for j, tm in models:
            o[j] = np.interp(x[j], grid, tm.light_curve(m) - 1)
        return -.5 * np.sum(((y - o - c) / e)**2) - .5 * ((lrho - L0) / .25)**2

    rng = np.random.default_rng(seed)
    W = np.array([[.12 * rng.normal(1, .05), rng.uniform(.05, .8), L0 + rng.normal(0, .1), rng.normal(0, .002), rng.normal(0, 1e-5), rng.normal(0, 1e-4)] for _ in range(WALKERS)])
    L = np.array([log_prob(p) for p in W]); chain = []; best = (-np.inf, None)
    for step in range(STEPS):
        for half in (0, 1):
            for i in range(half, WALKERS, 2):
                q = W[rng.choice(np.arange(1 - half, WALKERS, 2))]; z = (rng.random() + 1)**2 / 2
                new = q + z * (W[i] - q); l = log_prob(new)
                if np.log(rng.random()) < 5 * np.log(z) + l - L[i]:
                    W[i], L[i] = new, l
        if step >= DROP:
            chain.append(W.copy())
            if L.max() > best[0]:
                best = (L.max(), W[L.argmax()].copy())
    c = np.concatenate(chain); q, u = np.median(c, 0), c.std(0)
    a = 4.2065 * (P0**2 * np.exp(c[:, 2]))**(1 / 3)
    hours = 24 * P0 / np.pi * np.arcsin(np.sqrt(np.clip((1 + c[:, 0])**2 - c[:, 1]**2, 0, None)) / a / np.sqrt(1 - (c[:, 1] / a)**2))
    print(f'TIC {tic} {method:5s}: Rp/Rs {q[0]:.4f}+/-{u[0]:.4f} (published {s.radius_ratio:.4f}), b {q[1]:.2f}+/-{u[1]:.2f} ({s.impact:.2f}), '
          f'duration {np.median(hours):.2f}+/-{hours.std():.2f} h, P {P0 + q[4]:.6f} ({s.period_days:.6f}), mid {T0 + q[3]:.4f} ({s.mid_btjd:.4f})', flush=True)
    return dict(tic=tic, method=method, start_period=P0, start_mid_btjd=T0, ln_density_tic=L0, radius_ratio=q[0], radius_ratio_err=u[0], impact=q[1], impact_err=u[1],
                ln_density=q[2], ln_density_err=u[2], mid_btjd=T0 + q[3], mid_err=u[3], period_days=P0 + q[4], period_err=u[4], baseline=best[1][5])

if __name__ == '__main__':
    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(fit, [(t, m, 1) for t, m in START.index]))
    pd.DataFrame(rows).to_csv('fit_parameters_refit.csv', index=False)
