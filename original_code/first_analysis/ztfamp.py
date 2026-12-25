"""ZTF and Gaia: amplitude of the TESS transit model (1 = same depth as TESS), one method for all stars and bands"""
import numpy as np,pandas as pd,batman
from concurrent.futures import ProcessPoolExecutor as PP
F=pd.read_csv('/root/w/r/final3.csv').set_index('TIC'); U=[l.strip().split('|') for l in open('/mnt/project-files/exofop-prep/params_planet_20261224_001.txt')]; H=U[0]; U={int(u[0][3:-3]):dict(zip(H,u)) for u in U[1:]}
G3={237217148:2288240175947160960,272751709:1646518731314365184,367855461:2266627488197042176}
def go(t):
    p=U[t];P,T0,D=F.P[t],F.Tc[t],F.dur[t]/24; m=batman.TransitParams(); m.t0=0;m.per=P;m.rp=float(p['r_planet']);m.a=float(p['ar_star']);m.inc=np.degrees(np.arccos(float(p['imp'])/m.a));m.ecc=0;m.w=90;m.u=[.25,.3];m.limb_dark='quadratic'; g=np.linspace(-.15,.15,1201); L=batman.TransitModel(m,g).light_curve(m)-1
    z=pd.read_csv(f'zt/{t}.csv'); q=pd.read_csv(f'gp/{G3[t]}.csv'); S=[('Gaia G',q.g_obs_time.values+55197.5+2400000-2457000,(q.g_flux/np.nanmedian(q.g_flux)-1).values,(q.g_flux_error/np.nanmedian(q.g_flux)).values,np.zeros(len(q)))]
    for b in('zg','zr','zi'):
        x=z[z.filtercode==b]; x=x[x.groupby('oid').oid.transform('size')>=25]
        if len(x): S.append((b,x.hjd.values+69.2/86400-2457000,10**(-.4*(x.mag-x.groupby('oid').mag.transform('median')).values)-1,x.magerr.values*.921,x.oid.values))
    out=[];rng=np.random.default_rng(1); ph=rng.uniform(.05,.95,2000); AZ=[]
    def amp(tm,f,e,o,dt):
        x=(tm-T0-dt+P/2)%P-P/2; y=np.interp(x,g,L,left=0,right=0); w=e**-2; 
        y=y.copy(); f=f.copy()
        for k in np.unique(o): j=o==k; y[j]-=np.average(y[j],weights=w[j]); f[j]-=np.average(f[j],weights=w[j])
        d=(w*y*y).sum(); return ((w*y*f).sum(),d)
    for nm,tm,f,e,o in S:
        k=np.isfinite(f)&np.isfinite(e)&np.isfinite(tm); tm,f,e,o=tm[k],f[k],e[k],o[k]; u=np.median(f); s=1.4826*np.median(np.abs(f-u)); e=np.hypot(e,np.sqrt(max(s*s-np.median(e)**2,0))); k=np.abs(f-u)<5*e; tm,f,e,o=tm[k],f[k],e[k],o[k]
        a=amp(tm,f,e,o,0); R=np.array([amp(tm,f,e,o,q*P) for q in ph]); ok=R[:,1]>.2*np.median(R[:,1]); r=R[ok,0]/np.sqrt(R[ok,1]); sc=max(1,r.std()); 
        x=(tm-T0+P/2)%P-P/2; out.append((nm,len(tm),(np.abs(x)<D*.5).sum(),a[0]/a[1],sc/np.sqrt(a[1]),a[0]/np.sqrt(a[1])/sc,np.mean(r>=a[0]/np.sqrt(a[1]))))
        if nm!='Gaia G': AZ.append((a,R))
    n=sum(a[0] for a,_ in AZ);d=sum(a[1] for a,_ in AZ); R=sum(r for _,r in AZ); r=R[:,0]/np.sqrt(R[:,1]); sc=max(1,r.std()); out.append(('ZTF all',0,0,n/d,sc/d**.5,n/d**.5/sc,np.mean(r>=n/d**.5))); return t,out
if __name__=='__main__':
    with PP(3) as p:
        for t,o in p.map(go,G3):
            print(t,'TESS depth %.2f%%'%F.depth_pct[t])
            for x in o: print('   %-8s n %d in dip %d: %.2f ± %.2f of the TESS depth (%.1fσ), random phases as strong %.4f'%x)
