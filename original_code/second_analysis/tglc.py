import csv,re,requests
from concurrent.futures import ThreadPoolExecutor as T
import os; os.makedirs('tglc',exist_ok=True)
S=requests.Session(); G={r['tic']:int(r['gaia3']) for r in csv.DictReader(open('stars.csv'))}
def camccd(tic):
    r=[x for x in csv.DictReader(open('stars.csv')) if x['tic']==tic][0]
    return [(int(q['sector']),q['camera'],q['ccd']) for q in S.get('https://mast.stsci.edu/tesscut/api/v0.1/sector',params=dict(ra=r['ra'],dec=r['dec']),timeout=60).json()['results']]
def g(a):
    t,(s,c,k)=a; g=G[t]; h=f'{g:021d}'
    u=f'https://stpubdata.s3.amazonaws.com/mast/hlsp/tglc/s{s:04d}/cam{c}-ccd{k}/{h[0:4]}/{h[4:8]}/{h[8:12]}/{h[12:16]}/hlsp_tglc_tess_ffi_gaiaid-{g}-s{s:04d}-cam{c}-ccd{k}_tess_v1_llc.fits'
    r=S.get(u,timeout=60)
    if r.status_code==200: open(f'tglc/{t}_{s:03d}.fits','wb').write(r.content)
    return r.status_code
J=[(t,x) for t in G for x in camccd(t)]
import collections; print(collections.Counter(T(16).map(g,J)))
