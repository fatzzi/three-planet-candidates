# TESScut cutouts, 4 stars, 15x15 px, all sectors, stored as the service's own TPF zips
import sys,requests,csv,os,json
from concurrent.futures import ThreadPoolExecutor as T
S=requests.Session()
J=[]
for r in csv.DictReader(open('stars.csv')):
    q=S.get('https://mast.stsci.edu/tesscut/api/v0.1/sector',params=dict(ra=r['ra'],dec=r['dec']),timeout=60).json()
    s=sorted({int(x['sector']) for x in q['results']}); print(r['tic'],len(s),s,flush=True)
    J+=[(r['tic'],r['ra'],r['dec'],x) for x in s]
def g(a):
    t,ra,dec,s=a; fn=f'cut/{t}_{s:03d}.zip'
    if os.path.exists(fn): return 'have'
    for k in range(4):
        try:
            r=S.get('https://mast.stsci.edu/tesscut/api/v0.1/astrocut',params=dict(ra=ra,dec=dec,x=15,y=15,units='px',sector=s),timeout=150)
            if r.status_code==200 and r.content[:2]==b'PK': open(fn+'.t','wb').write(r.content); os.rename(fn+'.t',fn); return 'ok'
            e=r.status_code
        except Exception as x: e=repr(x)[:80]
    return f'FAIL {t} {s} {e}'
import collections
print(collections.Counter(T(12).map(g,J)))
