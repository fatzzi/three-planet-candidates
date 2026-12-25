# ZTF + Gaia dips on schedule, plain box statistics, own code
import pandas as pd,numpy as np
from fold import C
G={'237217148':'2288240175947160960','367855461':'2266627488197042176','272751709':'1646518731314365184'}
rng=np.random.default_rng(0)
for t,(P,t0,D) in C.items():
    D/=24; z=pd.read_csv(f'ztf/{t}.csv'); T=[];F=[];E=[];B=[]
    for o,x in z.groupby('oid'):
        if len(x)<25: continue
        f=10**(-.4*(x.mag-x.mag.median()))-1; s=1.4826*np.median(np.abs(f)); k=(np.abs(f)<5*s); T+=list(x.hjd[k]-2457000+69.2/86400);F+=list(f[k]);E+=[s]*k.sum();B+=list(x.filtercode[k])
    T,F,E,B=map(np.array,(T,F,E,B)); g=pd.read_csv(f'gaia/{G[t]}_EPOCH_PHOTOMETRY'); gt=g.g_obs_time.values+2455197.5-2457000; gf=(g.g_flux/g.g_flux.median()-1).values; gs=1.4826*np.nanmedian(np.abs(gf))
    def box(T,F,E,ph=0):
        x=(T-t0-ph*P+P/2)%P-P/2; k=np.abs(x)<D*.42
        if k.sum()<1: return np.nan,np.nan,0
        w=E[k]**-2; return -(w*F[k]).sum()/w.sum(),w.sum()**-.5,k.sum()
    a=box(T,F,E); N=np.array([box(T,F,E,p)[:2] for p in rng.uniform(.06,.94,2000)]); q=N[:,0]/N[:,1]; print(t,'ZTF depth %.2f+-%.2f%% n%d'%(100*a[0],100*a[1]*np.nanstd(q),a[2]),'z %.1f'%(a[0]/a[1]/np.nanstd(q)),'frac random as strong',np.nanmean(q>=a[0]/a[1]),{b:tuple(np.round(100*np.array(box(T[B==b],F[B==b],E[B==b])[:2]),2))+(box(T[B==b],F[B==b],E[B==b])[2],) for b in set(B)})
    x=(gt-t0+P/2)%P-P/2; k=np.abs(x)<D*.6; r=pd.Series(gf).rank(); print('   Gaia n',np.isfinite(gf).sum(),'scatter %.2f%%'%(100*gs),[(round(u*24,2),round(100*v,2),int(w)) for u,v,w in zip(x[k],gf[k],r[k])],'half-dur h',round(D*12,2))
