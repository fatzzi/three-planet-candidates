from fit import *; import pickle
def eph(i,k=0):
    o=pickle.load(open(f'vetout/f_{i}_{k}.pkl','rb')); q=o['q'];x,y,e,n,ph=o['data'];b=o['fit']['best'];T=q['T14'];P=q['P']
    g=np.linspace(-4*T,4*T,1200); M=mk(P,g)(*b[:3]); w=np.abs(x)<2.5*T; X,Y,E,N=x[w],y[w],e[w],n[w]; N0=np.round(np.average(N))
    F=lambda p:(Y-p[3]-p[2]*np.interp(X-p[0]-p[1]*(N-N0)*1e-3,g,M))/E; best=None
    span=np.ptp(N)
    for s in np.linspace(-2,2,17)*T/max(span,1)*1e3:
        r=least_squares(F,[b[3],s,1,0],x_scale=[.01,.01,.1,.001])
        if best is None or r.cost<best.cost: best=r
    C=np.sqrt(np.diag(np.linalg.inv(best.jac.T@best.jac)))*1.4*max(1,np.sqrt(2*best.cost/len(X))); P2=P+best.x[1]*1e-3; T2=q['t0']+N0*P+best.x[0]
    return dict(P=P2,eP=C[1]*1e-3,T0=T2,eT0=C[0],scale=best.x[2],T14=T)
