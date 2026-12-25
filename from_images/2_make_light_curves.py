"""Turn the TESScut cutouts into the light curves of the second analysis.
Run inside this folder after 1_download_cutouts.py: python3 2_make_light_curves.py
Writes second_analysis_light_curves.csv.gz, the same table as ../data/second_analysis_light_curves.csv.gz"""
import csv, glob, io, os, warnings, zipfile
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import median_filter
from scipy.special import erf
warnings.filterwarnings('ignore')

STARS = {s['tic']: (float(s['ra']), float(s['dec']), float(s['T'])) for s in csv.DictReader(open('stars.csv'))}
MIN_FLUX = 40    # e/s in the 3x3 aperture; below this the star is off the illuminated detector
PSF_SIGMA = .72  # pixels

def enclosed(x, y, cx, cy, h=1):
    """Fraction of the starlight inside the (2h+1)x(2h+1) aperture, for a Gaussian star image."""
    f = lambda c, g: .5 * (erf((g + h + .5 - c) / PSF_SIGMA / 2**.5) - erf((g - h - .5 - c) / PSF_SIGMA / 2**.5))
    return f(x, cx) * f(y, cy)

def light_curve(path):
    tic, sector = os.path.basename(path)[:-4].split('_')
    ra, dec, tmag = STARS[tic]
    out = []
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            h = fits.open(io.BytesIO(z.read(name)))
            d = h[1].data
            x, y = map(float, WCS(h[2].header).all_world2pix(ra, dec, 0))
            t, F = d['TIME'], d['FLUX'].astype(float)
            ok = (d['QUALITY'] == 0) & np.isfinite(t) & (np.nansum(F, (1, 2)) != 0) & np.isfinite(F).all((1, 2))
            t, F = t[ok], F[ok]
            if len(t) < 200:
                continue
            if np.median(np.diff(t)) < .015:      # average the faster cadences to 30 minutes
                k = np.floor((t - t[0]) * 48).astype(int)
                _, i, c = np.unique(k, return_inverse=True, return_counts=True)
                B = np.zeros((len(c),) + F.shape[1:]); np.add.at(B, i, F)
                F, t = B / c[:, None, None], np.bincount(i, t) / c
                keep = c >= max(1, .6 * np.median(c)); t, F = t[keep], F[keep]
            image = np.median(F, 0)
            faint = image < np.percentile(image, 25)
            F = (F - np.median(F[:, faint], 1)[:, None, None]).astype('f4')
            if np.median(F[:, 6:9, 6:9].sum((1, 2))) < MIN_FLUX:
                continue
            cx, cy = int(round(x)), int(round(y))
            a = F[:, cy - 1:cy + 2, cx - 1:cx + 2].sum((1, 2))
            star = 15000 * 10**(-.4 * (tmag - 10)) * enclosed(x, y, cx, cy)   # expected flux of the star alone
            g, ok = np.zeros(len(a)), np.zeros(len(a), bool)
            segment = np.cumsum(np.r_[0, np.diff(t) > .4])
            for q in np.unique(segment):          # remove slow trends with a 1.5-day running median
                j = segment == q
                if j.sum() < 60:
                    continue
                g[j] = a[j] - median_filter(a[j], 73, mode='nearest')
                w = np.where(j)[0]; ok[j] = True; ok[w[:12]] = False; ok[w[-6:]] = False
            r = g / star
            noise = 1.4826 * np.median(np.abs(r[ok]))
            ok &= (r < 4 * noise) & (r > -.12)
            out.append(pd.DataFrame(dict(tic=int(tic), sector=int(sector), time_btjd=t[ok].round(6), rel_flux=r[ok].round(6), rel_flux_err=round(noise, 6))))
    return out

if __name__ == '__main__':
    files = sorted(glob.glob('cutouts/*.zip'))
    with ProcessPoolExecutor() as pool:
        parts = [p for q in pool.map(light_curve, files) for p in q]
    table = pd.concat(parts)
    table.to_csv('second_analysis_light_curves.csv.gz', index=False, compression=dict(method='gzip', mtime=0))
    print(table.groupby('tic').agg(sectors=('sector', 'nunique'), points=('sector', 'size')))
