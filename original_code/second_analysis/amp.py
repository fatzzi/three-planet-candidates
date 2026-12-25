# amplitude of the paper's own transit model in my 3 light curves (1 = paper depth); 30-min smearing included
import numpy as np,batman,glob
from bls import lc; from astropy.io import fits; from scipy.ndimage import median_filter
from fold import C
U=[l.strip().split('|') for l in open('/mnt/project-files/exofop-prep/params_planet_20261224_001.txt')]; U={u[0][3:-3]:dict(zip(U[0],u)) for u in U[1:]}
def model(tic):
    p=U[tic];m=batman.TransitParams();m.t0=0;m.per=C[tic][0];m.rp=float(p['r_planet']);m.a=float(p['ar_star']);m.inc=np.degrees(np.arccos(float(p['imp'])/m.a));m.ecc=0;m.w=90;m.u=[.25,.3];m.limb_dark='quadratic'
    g=np.linspace(-.2,.2,1601);L=batman.TransitModel(m,g,supersample_factor=15,exp_time=1/48).light_curve(m)-1; return g,L,L.min()
def amp(t,f,e,tic,dt=0,q=0):
    P,t0,D=C[tic];D/=24; x=(t-t0-dt-q*P+P/2)%P-P/2; n=np.round((t-t0-dt-q*P)/P); g,L,_=model(tic) if (tic not in M) else M[tic]; k=np.abs(x)<3*D; y=np.interp(x[k],g,L);f=f[k];e=e[k];n=n[k]; num=den=0
    for m in np.unique(n):
        j=n==m
        if j.sum()<6 or (y[j]<-.002).sum()<1 or (y[j]==0).sum()<4: continue
        a=y[j]-y[j].mean();b=f[j]-f[j].mean(); w=e[j][0]**-2; num+=w*(a*b).sum();den+=w*(a*a).sum()
    return num/den,den**-.5
M={}
for t in C: M[t]=model(t)
if __name__=='__main__':
    for tic in C:
        L=lc(tic,h=1),lc(tic,h=0),lc(tic,h=2); print(tic,'paper peak depth incl LD %.2f%% smeared %.2f%%'%(float(U[tic]['depth'])/1e4,-100*M[tic][2]))
        for nm,l in zip(('3x3','1x1','5x5'),L):
            a=amp(*l,tic); N=np.array([amp(*l,tic,q=q) for q in np.linspace(.1,.9,33)]); print(f'   raw {nm}: {a[0]:.2f}+-{a[1]*max(1,np.std(N[:,0]/N[:,1])):.2f} of paper')
