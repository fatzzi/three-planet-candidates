"""Download 15x15 pixel cutouts of the three stars from MAST TESScut, every sector up to 86 (about 800 MB).
Run inside this folder: python3 1_download_cutouts.py"""
import csv, os, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import requests

API = 'https://mast.stsci.edu/tesscut/api/v0.1/'
LAST_SECTOR = 86   # the paper uses sectors 14 to 86; raise this to include newer data
os.makedirs('cutouts', exist_ok=True)

def fetch(job):
    tic, ra, dec, sector = job
    name = f'cutouts/{tic}_{sector:03d}.zip'
    if os.path.exists(name):
        return 'already there'
    for attempt in range(4):
        try:
            r = requests.get(API + 'astrocut', params=dict(ra=ra, dec=dec, x=15, y=15, units='px', sector=sector), timeout=150)
            if r.status_code == 200 and r.content[:2] == b'PK':
                with open(name + '.part', 'wb') as f:
                    f.write(r.content)
                os.rename(name + '.part', name)
                return 'downloaded'
        except requests.RequestException:
            pass
        time.sleep(2 * (attempt + 1))
    return f'FAILED TIC {tic} sector {sector}'

if __name__ == '__main__':
    jobs = []
    for s in csv.DictReader(open('stars.csv')):
        found = requests.get(API + 'sector', params=dict(ra=s['ra'], dec=s['dec']), timeout=60).json()['results']
        sectors = sorted({int(x['sector']) for x in found if int(x['sector']) <= LAST_SECTOR})
        print(s['tic'], len(sectors), 'sectors')
        jobs += [(s['tic'], s['ra'], s['dec'], x) for x in sectors]
    with ThreadPoolExecutor(8) as pool:
        print(Counter(pool.map(fetch, jobs)))
