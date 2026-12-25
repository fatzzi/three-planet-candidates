import pandas as pd,numpy as np,healpy as hp,pyarrow.parquet as pq,pyarrow.compute as pc,fsspec,io,time,ssl,os
from concurrent.futures import ProcessPoolExecutor
from astropy.coordinates import SkyCoord
import urllib.request
B='https://stpubdata.s3.amazonaws.com/tess/public/hats/tic/tic/'
pi=pd.read_csv(io.BytesIO(urllib.request.urlopen(B+'partition_info.csv').read()))
def minlat(o,p):
    ns=2**o; v=np.concatenate([hp.boundaries(ns,p,step=4,nest=True).T,[hp.pix2vec(ns,p,nest=True)]])
    c=SkyCoord(x=v[:,0],y=v[:,1],z=v[:,2],representation_type='cartesian',frame='icrs').barycentrictrueecliptic
    return c.lat.deg.max()
pi['m']=[minlat(o,p) for o,p in zip(pi.Norder,pi.Npix)]
sel=pi[pi.m>50]
cols=['ID','GAIA','ra','dec','eclat','eclong','Tmag','Teff','rad','mass','logg','d','lumclass','contratio','Vmag','Jmag','Kmag','GAIAmag','gaiabp','gaiarp','pmRA','pmDEC','gallat','objType','disposition']
def f(a):
    o,p=a; u=f'{B}dataset/Norder={o}/Dir={p//10000*10000}/Npix={p}.parquet'
    for t in range(4):
        try:
            fs=fsspec.filesystem('http',client_kwargs={'trust_env':True},block_size=2**22)
            with fs.open(u) as h:
                pf=pq.ParquetFile(h); out=[]
                for g in range(pf.num_row_groups):
                    d=pf.read_row_group(g,columns=['Tmag','Teff','rad','eclat']).to_pandas()
                    m=((d.Tmag>13)&(d.Tmag<16)&(d.Teff.astype(float)<4000)&(d.rad.astype(float)<0.7)&(d.eclat>50)).values
                    if m.any(): out.append(pf.read_row_group(g,columns=cols).to_pandas()[m])
                return pd.concat(out) if out else None
        except Exception as e: err=e; time.sleep(2)
    print('FAIL',a,err,flush=True)
if __name__=='__main__':
    print(len(sel),'partitions',flush=True); t=time.time()
    os.environ['SSL_CERT_FILE']=os.path.expanduser('~/.ccr/ca-bundle.crt')
    R=[]
    with ProcessPoolExecutor(12) as ex:
        for i,r in enumerate(ex.map(f,list(zip(sel.Norder,sel.Npix)))):
            if r is not None: R.append(r)
            if i%10==0: print(i,sum(map(len,R)),time.time()-t,flush=True)
    d=pd.concat(R,ignore_index=True)
    for c in d.columns:
        if c not in('lumclass','objType','disposition'): d[c]=pd.to_numeric(d[c],errors='coerce')
    d.to_parquet('tic_md.parquet'); print(d.describe().T.to_string()); print(d.lumclass.value_counts(),d.disposition.value_counts())
