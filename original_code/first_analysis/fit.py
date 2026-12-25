import batman; from vet import *
def mk(P,x):
    m=batman.TransitParams(); m.t0=0;m.per=P;m.rp=.1;m.a=10;m.inc=90;m.ecc=0;m.w=90;m.u=[.25,.3];m.limb_dark='quadratic'; M=batman.TransitModel(m,x,supersample_factor=5,exp_time=.0208)
    def f(k,b,lr):   # lr = ln(rho/rho_sun)
        ar=4.2065*(P*P*np.exp(lr))**(1/3.); m.rp=k;m.a=ar;m.inc=np.degrees(np.arccos(min(b/ar,1)));return M.light_curve(m)-1
    return f
def fit(x,y,e,P,T,rad,mass,nst=5000,seed=0):
    """MCMC of k,b,rho(prior 25% from mass/radius),t0,base on phase-binned data; errors inflated to scatter"""
    k=np.abs(x)<2.2*T; x,y,e=x[k],y[k],e[k]; j=np.floor(x/(T/24)).astype(int); u,inv=np.unique(j,return_inverse=True); w=e**-2
    W=np.bincount(inv,w);bx=np.bincount(inv,w*x)/W;by=np.bincount(inv,w*y)/W;be=W**-.5; 
    o=np.abs(bx)>.65*T; be=be*max(1,np.std(by[o])/np.mean(be[o])); l0=np.log(mass/rad**3)
    cache={}
    def lp(p):
        kk,b,lr,t0,c=p
        if not(0.01<kk<1 and 0<=b<1+kk and -4<lr<6): return -1e99
        m=mk(P,bx-t0)(kk,b,lr)+c; return -.5*np.sum(((by-m)/be)**2)-.5*((lr-l0)/.25)**2
    rg=np.random.default_rng(seed); dep=max(1e-4,-by[np.abs(bx)<T*.2].mean()); nw=24
    S=[]
    for b0 in np.linspace(.05,1.05,nw): S.append([np.sqrt(dep)*(1 if b0<.85 else 1.4),b0,l0+rg.normal(0,.1),rg.normal(0,.002),rg.normal(0,1e-4)])
    S=np.array(S);L=np.array([lp(s) for s in S]);C=[];LL=[]
    for it in range(nst//nw*2):
        for h in(0,1):
            a=np.arange(h,nw,2);bb=np.arange(1-h,nw,2)
            for i in a:
                q=S[rg.choice(bb)]; z=((rg.random()+1)**2)/2; pn=q+z*(S[i]-q); l=lp(pn)
                if np.log(rg.random())<4*np.log(z)+l-L[i]: S[i]=pn;L[i]=l
        C.append(S.copy());LL.append(L.copy())
    C=np.array(C)[len(C)//3:].reshape(-1,5);LL=np.array(LL)[len(LL)//3:].ravel(); q=lambda v:np.percentile(v,[16,50,84,2.5,97.5]); chi=-2*LL.max()
    return dict(k=q(C[:,0]),b=q(C[:,1]),R=q(C[:,0]*rad*9.95),rho=q(np.exp(C[:,2])),rho0=np.exp(l0),chi=chi,dof=len(bx)-5,best=C[LL.argmax()]),(bx,by,be)
