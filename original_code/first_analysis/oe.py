from fit import *; import pickle
S=[89750,70652,14080,34574,425,55035,31055,77924,3538,61734,41604,32735,64284,62432,61838,67182]
def f(i):
    o=pickle.load(open(f'vetout/f_{i}_0.pkl','rb')); q=o['q'];x,y,e,n,ph=o['data'];b=o['fit']['best'];m=mk; T=q['T14'];P=q['P']; out=[]
    def ft(k):
        g=np.linspace(-3*T,3*T,600); 
        M=mk(P,g)(*b[:3]); F=lambda p:(y[k]-p[2]-p[1]*np.interp(x[k]-p[0],g,M))/e[k]
        r=least_squares(F,[b[3],1,0],x_scale=[.01,.1,.001]); s=max(1,np.sqrt(2*r.cost/k.sum())); C=np.linalg.inv(r.jac.T@r.jac); return r.x,np.sqrt(np.diag(C))*s
    w=np.abs(x)<2.2*T; A,a=ft(w&(n%2==0)); B,bb=ft(w&(n%2==1)); med=np.median(n); C,c=ft(w&(n<med)); D,d=ft(w&(n>=med))
    # block of transits red-noise: scatter of per-transit scale factors
    core=np.abs(x-b[3])<T*.3; u,j=np.unique(n[core],return_inverse=True); ww=e[core]**-2; W=np.bincount(j,ww); de=np.bincount(j,-ww*y[core])/W; mu=np.average(de,weights=W); chi=np.sum((de-mu)**2*W)/(len(u)-1); od=u%2==1
    s=np.sqrt(max(chi,1)); return dict(i=i,TIC=q['ID'],P=P,dt_oe_min=(B[0]-A[0])*1440,s_dt=(B[0]-A[0])/np.hypot(a[0],bb[0])/s,ddep_pct=(B[1]-A[1])*100,s_dep=(B[1]-A[1])/np.hypot(a[1],bb[1])/s,drift_min=(D[0]-C[0])*1440,s_dr=(D[0]-C[0])/np.hypot(c[0],d[0])/s,s_dd=(D[1]-C[1])/np.hypot(c[1],d[1])/s,chi_tr=chi,sig_emp=mu*np.sqrt(W.sum())/s)
print(pd.DataFrame(map(f,S)).round(2).to_string())
