import os; os.environ['OMP_NUM_THREADS']='1'
import sys,time,glob,numpy as np,pandas as pd,warnings; warnings.filterwarnings('ignore')
from concurrent.futures import ProcessPoolExecutor
from lib import *
@nb.njit(cache=True,fastmath=True)
def semico_core(t,y,w,g,ng,freqs,rho,durmin,S,D):
    """sum over sector groups of box chi2 at the same coarse frequency"""
    st=np.zeros(ng+1,np.int64)
    for i in range(len(t)): st[g[i]+1]=i+1
    sw=np.zeros(4104); sy=np.zeros(4104); J=np.zeros(len(t),np.int32); wy=w*y
    for k in range(len(freqs)):
        fk=freqs[k]; P=1/fk; dmax=max(0.0759*(P/rho)**(1/3.),durmin)*1.15; bw=max(dmax/4,0.021); m=min(int(P/bw),4000); maxd=int(np.ceil(dmax*m/P))
        tot=0.
        for h in range(ng):
            for j in range(m+8): sw[j]=0;sy[j]=0
            a0=st[h]; n1=st[h+1]-a0; fm=np.float32(m)
            for i in range(n1):
                x=t[a0+i]*fk; J[i]=np.int32(np.float32(x-np.int32(x))*fm)
            for i in range(n1):
                j=J[i]; sw[j]+=w[a0+i]; sy[j]+=wy[a0+i]
            for j in range(8): sw[m+j]=sw[j];sy[m+j]=sy[j]
            top=0.
            for q in (1,2,4):
                if q>maxd and q>1: break
                a=0.;b=0.
                for j in range(q): a+=sw[j];b+=sy[j]
                for j in range(m):
                    if a>0 and b<0 and b*b>top*a: top=b*b/a
                    a+=sw[j+q]-sw[j]; b+=sy[j+q]-sy[j]
            tot+=top
        S[k]=np.sqrt(tot)
def semico(t,y,w,g,ng,f,rho,durmin,S,D):
    n=len(t); o=np.lexsort((np.arange(n)//12,np.arange(n)%12,g)); return semico_core(t[o],y[o],w[o],g[o],ng,f,rho,durmin,S,D)
@nb.njit(cache=True)
def singles(t,y,w,durs,out):
    n=len(t)
    for d in durs:
        lo=0;hi=0;a=0.;b=0.
        for i in range(n):
            while hi<n and t[hi]<=t[i]+d/2: a+=w[hi];b+=w[hi]*y[hi];hi+=1
            while t[lo]<t[i]-d/2: a-=w[lo];b-=w[lo]*y[lo];lo+=1
            if a>0 and hi-lo>=2:
                s=-b/np.sqrt(a)
                if s>out[i,0]: out[i,0]=s;out[i,1]=d;out[i,2]=-b/a
def prep(lcs):
    T=[];Y=[];E=[];G=[]
    for s,t,p,a in lcs:
        c=clean(t,.5*(p.astype(float)/np.median(p)+a.astype(float)/np.median(a))) if np.median(p)>0 and np.median(a)>0 else None
        if c is None: continue
        t,y,e=c; n=len(y)//4*4; b=y[:n].reshape(-1,4).mean(1); rb=1.4826*np.median(np.abs(b-np.median(b)))*2
        e=e*max(1,rb/e[0]); T.append(t);Y.append(y);E.append(e);G.append(s)
    return T,Y,E,G
def analyze(lcs,rho):
    T,Y,E,Sx=prep(lcs)
    if not T: return None
    t0=[x[0] for x in T]; g=[];h=-1;last=-1e9
    for x in T:
        if x[-1]-last>85: h+=1; last=x[0]
        g.append(np.full(len(x),h))
    t=np.concatenate(T);y=np.concatenate(Y);e=np.concatenate(E);g=np.concatenate(g).astype(np.int64); w=e**-2
    tr=t-t[0]; ng=g[-1]+1; span=max(tr[g==k][-1]-tr[g==k][0] for k in range(ng)); T0=max(span,20)
    P1=min(20.,T0*.6); f=fgrid(.5,P1,T0,rho,2.); S=np.zeros(len(f)); semico(tr,y,w,g,ng,f,rho,.04,S,S)
    # local median normalisation in log-period
    m=len(S); nb_=max(8,m//150); idx=np.arange(m)//nb_; med=np.array([np.median(S[idx==k]) for k in range(idx[-1]+1)]); mm=np.interp(np.arange(m),(np.arange(len(med))+.5)*nb_,med)
    mad=1.4826*np.median(np.abs(S-mm)); Z=(S-mm)/mad
    oo=np.lexsort((np.arange(len(tr))//12,np.arange(len(tr))%12)); res=[]; Z2=Z.copy()
    for _ in range(3):
        k=int(np.argmax(Z2)); f0=f[k]
        if res and Z2[k]<6.5: break
        Z2[np.abs(f/f0-1)<3/(T0*f0)]=-9
        df=1/(T0*f0)*.8; W=tr[-1]; q=0.0759*(1/f0/rho)**(1/3.); ff=np.arange(f0*(1-df),f0*(1+df),q/3./max(W,T0))
        B=np.zeros((len(ff),4)); bls(tr[oo],y[oo],w[oo],ff,.04,rho,B); j=int(np.argmax(B[:,0])); P=1/ff[j]; tc,dur,dep=B[j,1:]
        n=np.round((tr-tc)/P).astype(int); ph=tr-tc-n*P; it=np.abs(ph)<dur/2
        un,inv=np.unique(n[it],return_inverse=True); a=np.bincount(inv,w[it]); b=np.bincount(inv,-(w*y)[it]); sn=b/np.sqrt(a); de=b/a
        nt=(a>.3*np.median(a)).sum(); chi=np.sum((de-dep)**2*a)/max(len(a)-1,1)
        o=un%2==1; dd=lambda k:(b[k].sum()/a[k].sum(),a[k].sum()**-.5) if k.any() else (np.nan,np.nan)
        d1,e1=dd(o); d2,e2=dd(~o)
        # secondary: strongest box at other phases, and at .5
        phs=np.arange(.15,.85,dur/P/2); sec=0;secp=0;secd=0
        pp=((tr-tc)/P)%1; so=np.argsort(pp); cw=np.r_[0,np.cumsum(w[so])]; cy=np.r_[0,np.cumsum((w*y)[so])]; ps=pp[so]
        l=np.searchsorted(ps,phs-dur/P/2); r=np.searchsorted(ps,phs+dur/P/2); aw=cw[r]-cw[l]; ay=cy[r]-cy[l]; ok=aw>0
        if ok.any():
            ss=np.where(ok,-ay/np.sqrt(np.maximum(aw,1e-9)),0); u=int(np.argmax(ss)); sec=ss[u];secp=phs[u];secd=-ay[u]/aw[u]; red=np.std(ss[ok])
        else: red=1
        res.append((Z[k],B[j,0],P,tc+t[0],dur,dep,nt,sn.max()/B[j,0],chi,(d1-d2)/np.hypot(e1,e2),sec,secp,secd,red))
    o=np.zeros((len(t),3)); singles(t,y,w,np.array([.0834,.146,.25]),o); sg=[]; q=o[:,0].copy()
    ed=np.zeros(len(t),bool); gp=np.where(np.diff(t)>.3)[0]
    for x in np.r_[t[0],t[-1],t[gp],t[gp+1]]: ed|=np.abs(t-x)<.25
    q[ed]=0
    for _ in range(3):
        k=int(np.argmax(q)); sg.append((q[k],t[k],o[k,1],o[k,2])); q[np.abs(t-t[k])<.5]=0
    return len(T),np.median(e),res,sg
NM=['Z','snr','P','t0','dur','dep','nt','maxf','chi','oe','sec','secp','secd','red']
def flat(i,r):
    d=dict(i=i,nsec=r[0],err=r[1])
    for k,x in enumerate(r[2]): d.update({f'{n}{k}':v for n,v in zip(NM,x)})
    for k,x in enumerate(r[3]): d.update({f's{n}{k}':v for n,v in zip(('snr','t','dur','dep'),x)})
    return d
_c={}
def load(b):
    z=np.load(f'lc/b{b:03d}.npz'); off=np.r_[0,np.cumsum(z['n'])]; i,s=z['i'],z['s']; T,P,A=z['t'],z['psf'],z['ap']; D={}
    for k in range(len(i)): c=slice(off[k],off[k+1]); D.setdefault(int(i[k]),[]).append((int(s[k]),T[c],P[c],A[c]))
    return D
def rhos(d): return np.clip((d.mass/d.rad**3).values,1.5,40)
def job(a):
    b,part=a; fn=f'out/r{b:03d}_{part}.parquet'
    if os.path.exists(fn): return 0
    d=pd.read_parquet('targets.parquet',columns=['mass','rad']); R=rhos(d); D=load(b); out=[]
    for i in sorted(D)[part::2]:
        try:
            r=analyze(D[i],R[i]); 
            if r: out.append(flat(i,r))
        except Exception as e: print('ERR',i,repr(e),flush=True)
    pd.DataFrame(out).to_parquet(fn); return len(out)
if __name__=='__main__':
    os.makedirs('out',exist_ok=True); n=int(sys.argv[1]); todo=set((b,p) for b in range(110) for p in(0,1)); t=time.time(); done=0
    with ProcessPoolExecutor(n) as ex:
        fut=[]
        while todo or fut:
            for a in sorted(todo):
                if os.path.exists(f'lc/b{a[0]:03d}.npz'): fut.append(ex.submit(job,a)); todo.discard(a)
            for x in [x for x in fut if x.done()]: done+=x.result(); fut.remove(x); print(done,len(todo)+len(fut),round(time.time()-t),flush=True)
            time.sleep(3)
