"""Recover the three periods without supplying them, then measure each dip, odd and even transits, and phase 0.5: python3 2_check_signals.py
Uses data/second_analysis_light_curves.csv.gz. Takes a few minutes. Sectors 56 and later were not used to find the signals."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from astropy.timeseries import BoxLeastSquares

DATA = pd.read_csv('data/second_analysis_light_curves.csv.gz')
PAPER = pd.read_csv('data/three_candidates.csv').set_index('tic')

def blind_period(job):
    """Strongest box-shaped dip between two periods. Nothing about the star's known signal is used."""
    tic, short, long = job
    d = DATA[DATA.tic == tic]
    t, f, e = d.time_btjd.values, d.rel_flux.values, d.rel_flux_err.values
    b = BoxLeastSquares(t, f, e)
    n = int((1 / short - 1 / long) * (t.max() - t.min()) / .03)
    best = (0, 0)
    for periods in np.array_split(1 / np.linspace(1 / long, 1 / short, n), max(1, n // 4000)):
        r = b.power(periods, [.08], oversample=4); i = np.nanargmax(r.depth_snr)
        best = max(best, (r.depth_snr[i], periods[i]))
    return tic, best

def depth(d, period, mid, dur, keep=lambda n: True):
    """Mean depth over all transits, each compared with the light just before and after it."""
    t, f, e = d.time_btjd.values, d.rel_flux.values, d.rel_flux_err.values
    x = (t - mid + period / 2) % period - period / 2; n = np.round((t - mid) / period)
    inside, beside = np.abs(x) < dur * .4, (np.abs(x) > dur * .65) & (np.abs(x) < dur * 3)
    rows = []
    for m in filter(keep, np.unique(n[inside])):
        a, b = inside & (n == m), beside & (n == m)
        if a.sum() >= 2 and b.sum() >= 4:
            rows.append((np.median(f[b]) - f[a].mean(), e[a][0] * np.sqrt(1 / a.sum() + 1.57 / b.sum())))
    v, s = np.array(rows).T; w = s**-2
    return (w * v).sum() / w.sum(), w.sum()**-.5, len(rows)

def measure(tic):
    p = PAPER.loc[tic]; P, mid, dur = p.period_days, p.mid_transit_bjd - 2457000, p.duration_hours / 24
    d = DATA[DATA.tic == tic]
    other = np.array([depth(d, P, mid + q * P, dur)[:2] for q in np.linspace(.08, .92, 85)])   # same test away from the transit
    extra = max(1, np.std(other[:, 0] / other[:, 1]))                                          # scatter beyond the formal errors
    lines = []
    for name, part in (('all sectors', d), ('sectors 14-55', d[d.sector < 56]), ('sectors 56+', d[d.sector > 55])):
        m, s, n = depth(part, P, mid, dur)
        lines.append(f'    {name:14s} {n:4d} transits, depth {100 * m:.2f} +/- {100 * s * extra:.2f} %, {m / s / extra:.1f} sigma')
    for name, shift, keep in (('odd transits', 0, lambda n: n % 2 == 1), ('even transits', 0, lambda n: n % 2 == 0), ('phase 0.5', P / 2, lambda n: True)):
        m, s, n = depth(d, P, mid + shift, dur, keep)
        lines.append(f'    {name:14s} {n:4d} transits, depth {100 * m:.2f} +/- {100 * s * extra:.2f} %' + ('  (search for a secondary eclipse; negative = brighter)' if shift else ''))
    return tic, '\n'.join(lines)

if __name__ == '__main__':
    edges = 1 / np.linspace(1 / 1.5, 1 / 12, 17)
    jobs = [(t, edges[i], edges[i + 1]) for t in PAPER.index for i in range(16)]
    with ProcessPoolExecutor() as pool:
        found = {}
        for tic, best in pool.map(blind_period, jobs):
            found[tic] = max(found.get(tic, (0, 0)), best)
        for tic, text in pool.map(measure, PAPER.index):
            print(f'TIC {tic}: blind search finds {found[tic][1]:.4f} d, the paper gives {PAPER.period_days[tic]:.4f} d\n{text}')
