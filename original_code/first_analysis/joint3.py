"""final fit: FFI pixel photometry (all sectors) and, separately, TGLC; free ephemeris; density prior from TIC"""
import sys,pickle,glob,numpy as np,pandas as pd,batman
sys.argv=['x']; from ph import load,d
from concurrent.futures import ProcessPoolExecutor as PP
def local(t,f,P,t0,T,scale=1):
    n=np.round((t-t0)/P); x=t-t0-n*P; H=min(max(3*T,.25),P*.45); out=[]
    for m in np.unique(n[np.abs(x)<H]):
        j=(np.abs(x)<H)&(n==m); a=x[j]; b=f[j]; o=np.abs(a)>T*.62
        if (np.abs(a)<T*.4).sum()<2 or (o&(a<0)).sum()<5 or (o&(a>0)).sum()<5: continue
        c=np.polyfit(a[o],b[o],1); r=(b-np.polyval(c,a))*scale; s=1.4826*np.median(np.abs(r[o]-np.median(r[o]))); g=np.abs(r)<4.5*s+.15*scale*0+0.0
        out.append((t[j][g],r[g],np.full(g.sum(),s),np.full(g.sum(),m)))
    if not out: return None
    return [np.concatenate(q) for q in zip(*out)]
def data(tic,kind):
    r=d.loc[tic]; P,t0,T=r.period_d,r.T0_BJD_minus_2457000+.003,r.T14_h/24; X=[]
    if kind=='ffi':
        for f in sorted(glob.glob(f'px/{tic}_*.npz')):
            s=int(f.split('_')[-1][:-4])
            try: z=load(tic,s)
            except Exception: continue
            cad=np.median(np.diff(z['t'])); q=local(z['t'],z['f'],P,t0,T,z['scale']/.87)
            if q: X.append((*q,np.full(len(q[0]),cad),np.full(len(q[0]),s)))
    else:
        for i,s,t,p,a in pickle.load(open('tglc.pkl','rb')):
            if i!=tic: continue
            y=(p/np.median(p)+a/np.median(a))/2; q=local(t.astype(float),y.astype(float),P,t0,T)
            if q: X.append((*q,np.full(len(q[0]),max(.0208,np.median(np.diff(t)))),np.full(len(q[0]),s)))
    return [np.concatenate(q) for q in zip(*X)]
def run(a):
    tic,kind,seed=a; r=d.loc[tic]; t,y,e,n,cad,s=data(tic,kind); P0,T00=r.period_d,r.T0_BJD_minus_2457000; T=r.T14_h/24
    N0=np.round((np.average(t,weights=e**-2)-T00)/P0); n0=n-N0; Tc=T00+N0*P0
    ex=np.where(cad>.015,.0208,np.where(cad>.004,.00694,.00231)); xg=np.linspace(-.3,.3,601); m=batman.TransitParams(); m.t0=0;m.per=P0;m.rp=.1;m.a=10;m.inc=90;m.ecc=0;m.w=90;m.u=[.25,.3];m.limb_dark='quadratic'
    ux=np.unique(ex); M={u:batman.TransitModel(m,xg,supersample_factor=7,exp_time=u) for u in ux}; idx={u:ex==u for u in ux}
    l0=np.log(r.Mstar/r.Rstar**3)
    def model(p):
        k,b,lr,dT,dP,c=p; ar=4.2065*(P0*P0*np.exp(lr))**(1/3.); m.rp=k;m.a=ar;m.inc=np.degrees(np.arccos(min(b/ar,1))); x=t-Tc-dT-n0*(P0+dP); o=np.empty(len(t))
        for u in ux: j=idx[u]; o[j]=np.interp(x[j],xg,M[u].light_curve(m)-1)
        return o+c
    def lp(p,sc=1):
        k,b,lr,dT,dP,c=p
        if not(.01<k<.6 and 0<=b<1+k and -3<lr<6 and abs(dT)<.05 and abs(dP)<5e-3): return -1e99
        return -.5*np.sum(((y-model(p))/e/sc)**2)-.5*((lr-l0)/.25)**2
    rg=np.random.default_rng(seed); nw=32; k0=np.sqrt(r.depth_pct/100)
    S=np.array([[k0*rg.normal(1,.05),rg.uniform(.05,.8),l0+rg.normal(0,.1),rg.normal(.002,.002),rg.normal(0,1e-5),rg.normal(0,1e-4)] for _ in range(nw)])
    z=(y-model(S[0]))/e; sc=max(1,np.std(z[np.abs(z)<5])); L=np.array([lp(q,sc) for q in S]); C=[]; LL=[]
    for it in range(3000):
        for h in(0,1):
            for i in range(h,nw,2):
                q=S[rg.choice(np.arange(1-h,nw,2))]; zz=((rg.random()+1)**2)/2; pn=q+zz*(S[i]-q); l=lp(pn,sc)
                if np.log(rg.random())<5*np.log(zz)+l-L[i]: S[i]=pn; L[i]=l
        C.append(S.copy()); LL.append(L.copy())
    C=np.array(C)[1000:]; LL=np.array(LL)[1000:]
    half=[C[:1000].reshape(-1,6),C[1000:].reshape(-1,6)]; conv=[abs(half[0][:,i].mean()-half[1][:,i].mean())/C.reshape(-1,6)[:,i].std() for i in range(6)]
    bi=np.unravel_index(LL.argmax(),LL.shape); best=C[bi]; F=C.reshape(-1,6); 
    return tic,kind,dict(ch=F[::20],best=best,Tc=Tc,P0=P0,N0=N0,sc=sc,conv=conv,npt=len(t),ntr=len(np.unique(n)),t=t,y=y,e=e*sc,n0=n0,cad=cad,s=s,l0=l0)
if __name__=='__main__':
    import time; t=time.time(); R={}
    J=[(a,k,1) for k in('ffi','tglc') for a in d.index]
    with PP(4) as x:
        for tic,k,o in x.map(run,J):
            R[tic,k]=o; c=o['ch']; ar=4.2065*(o['P0']**2*np.exp(c[:,2]))**(1/3.); kk=c[:,0]; b=c[:,1]; T14=o['P0']/np.pi*np.arcsin(np.sqrt(np.clip((1+kk)**2-b*b,0,None))/ar/np.sqrt(1-(b/ar)**2))*24
            q=lambda v,f='%.4f':' '.join(f%w for w in np.percentile(v,[16,50,84]))
            print(tic,k,'pts',o['npt'],'tr',o['ntr'],'sc %.2f'%o['sc'],'| k',q(kk),'| b',q(b,'%.2f'),'| T14',q(T14,'%.2f'),'| rho/prior',q(np.exp(c[:,2]-o['l0']),'%.2f'),'| P',q(o['P0']+c[:,4],'%.6f'),'| Tc',q(o['Tc']+c[:,3],'%.5f'),'| conv',np.round(o['conv'],2),round(time.time()-t),flush=True)
    pickle.dump(R,open('joint.pkl','wb'))
