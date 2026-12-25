import numpy as np, numba as nb
@nb.njit(cache=True)
def runmed(t,f,half):
    # running median in time window, evaluated at each point, computed on a coarse grid of 6 points
    n=len(t); out=np.empty(n); lo=0; hi=0; gi=[0]; gv=[np.nan]; gi.clear(); gv.clear()
    for i in range(0,n,4):
        while t[lo]<t[i]-half: lo+=1
        while hi<n and t[hi]<=t[i]+half: hi+=1
        w=f[lo:hi]
        m=np.median(w); s=np.median(np.abs(w-m))*1.4826+1e-9
        a=0.;c=0.
        for x in w:                       # one biweight step
            u=(x-m)/(5*s)
            if abs(u)<1: b=(1-u*u)**2; a+=b*x; c+=b
        gi.append(i); gv.append(a/c if c>0 else m)
    j=0
    for i in range(n):
        while j+1<len(gi) and gi[j+1]<=i: j+=1
        if j+1<len(gi):
            x=(t[i]-t[gi[j]])/(t[gi[j+1]]-t[gi[j]]); out[i]=gv[j]*(1-x)+gv[j+1]*x
        else: out[i]=gv[j]
    return out
def clean(t,f,win=0.75):
    """one sector -> normalised flux-1, error; splits at gaps"""
    med=np.median(f)
    if not med>0: return None
    y=np.full(len(t),np.nan); cut=np.where(np.diff(t)>0.5)[0]+1
    for a,b in zip(np.r_[0,cut],np.r_[cut,len(t)]):
        if b-a<30: continue
        tt=t[a:b]; tr=runmed(tt,f[a:b].astype(np.float64),win/2+.1)
        y[a:b]=(f[a:b]-tr)/med
        e=(tt<tt[0]+.35)|(tt>tt[-1]-.2); y[a:b][e]=np.nan   # scattered light / edge ramps
    ok=np.isfinite(y); y=y[ok]; t=t[ok]
    if len(y)<150: return None
    s=1.4826*np.median(np.abs(y-np.median(y)))
    ok=(y<4*s); return t[ok],y[ok],np.full(ok.sum(),max(s,1e-5))
@nb.njit(cache=True,fastmath=True)
def bls(t,y,w,freqs,durmin,rho,best):
    """box search. duration grid from stellar density (days at P): dmax=k*P^(1/3)"""
    n=len(t); nb_=0
    sw=np.zeros(4096); sy=np.zeros(4096)
    for k in range(len(freqs)):
        P=1/freqs[k]; dmax=0.0759*(P/rho)**(1/3.)   # days, central transit, rho solar
        dmax=max(dmax,durmin)*1.15; bw=max(dmax/5,0.0105); m=min(int(P/bw),4000)
        for j in range(m+16): sw[j]=0; sy[j]=0
        fk=freqs[k]
        for i in range(n):
            ph=t[i]*fk; ph-=np.floor(ph); j=int(ph*m); sw[j]+=w[i]; sy[j]+=w[i]*y[i]
        top=0.;tb=0;td=0;dep=0.
        maxd=int(np.ceil(dmax*m/P))
        for j in range(16): sw[m+j]=sw[j]; sy[m+j]=sy[j]
        for q in (2,3,5,6):
            if q>maxd: break
            a=0.;b=0.
            for j in range(q): a+=sw[j]; b+=sy[j]
            for j in range(m):
                if a>0 and b<0:
                    x=b*b/a
                    if x>top: top=x;tb=j;td=q;dep=-b/a
                a+=sw[j+q]-sw[j]; b+=sy[j+q]-sy[j]
        best[k,0]=np.sqrt(top); best[k,1]=((tb+td/2)/m%1.0)*P; best[k,2]=td/m*P; best[k,3]=dep
def fgrid(P0,P1,T,rho,os=2.5):
    # step df = d/(P*T*os) with d~P^(1/3) -> uniform in f^(1/3)... integrate
    x0=(1/P1)**(1/3); x1=(1/P0)**(1/3); q=0.0759*rho**(-1/3)
    dx=q/(3*T*os); return np.arange(x0,x1,dx)**3
