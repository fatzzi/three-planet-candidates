import glob,numpy as np
from astropy.io import fits
from scipy.ndimage import median_filter
from fold import dep,C
h=fits.open(sorted(glob.glob('tglc/*'))[0]); print(h[1].columns.names)
for tic in C:
    P,t0,D=C[tic]; D/=24
    for col in('cal_aper_flux','cal_psf_flux'):
        t=[];f=[];e=[];n=0
        for fn in sorted(glob.glob(f'tglc/{tic}_*')):
            d=fits.open(fn)[1].data; ok=(d['TESS_flags']==0)&(d['TGLC_flags']==0)&np.isfinite(d[col]); tt=d['time'][ok].astype(float); x=d[col][ok].astype(float)
            if len(x)<200: continue
            cad=np.median(np.diff(tt)); w=int(1.5/cad)|1; g=x-median_filter(x,w)
            if cad<.015:
                k=np.floor((tt-tt[0])*48).astype(int); c=np.bincount(k); m=c>0; tt=np.bincount(k,tt)[m]/c[m]; g=np.bincount(k,g)[m]/c[m]
            s=1.4826*np.median(np.abs(g)); 
            if not s>0: continue
            j=np.abs(g)<5*s+.03; t.append(tt[j]);f.append(g[j]);e.append(np.full(j.sum(),s)); n+=1
        if t:
            t,f,e=map(np.concatenate,(t,f,e)); a=dep(t,f,e,P,t0,D); b=dep(t,f,e,P,t0+P/2,D); print(tic,col,n,'sectors',f'{100*a[0]:.2f}+-{100*a[1]:.2f}% ({a[0]/a[1]:.1f}) sec {100*b[0]:.2f}+-{100*b[1]:.2f}')
