# refine ephemeris around the blind BLS period, then test: per-half depth, odd/even, secondary, depth vs aperture, null phases
import numpy as np,sys
from bls import lc
from concurrent.futures import ProcessPoolExecutor as PP
C={'237217148':(3.762547,2724.33622,2.354),'367855461':(3.542020,2669.24418,1.917),'272751709':(3.187971,2664.78979,1.510)}
def dep(t,f,e,P,t0,d,wid=3.):
    x=(t-t0+P/2)%P-P/2; n=np.round((t-t0)/P); i=np.abs(x)<d*.40; o=(np.abs(x)>d*.65)&(np.abs(x)<d*wid)
    R=[]
    for m in np.unique(n[i]):
        a=i&(n==m); b=o&(n==m)
        if a.sum()<2 or b.sum()<4: continue
        R.append((m,np.median(f[b])-f[a].mean(),e[a][0]*np.sqrt(1/a.sum()+1.57/b.sum())))
    R=np.array(R)
    if len(R)<2: return np.nan,np.nan,R
    w=R[:,2]**-2; return (w*R[:,1]).sum()/w.sum(),w.sum()**-.5,R
def go(tic):
    P0,T0,D=C[tic]; D/=24; out=[tic]; t,f,e=lc(tic)
    g=[(dep(t,f,e,P0+dp,T0+dt,D),dp,dt) for dp in np.linspace(-1e-4,1e-4,21) for dt in np.linspace(-.05,.05,21)]; k=max(g,key=lambda q:q[0][0]/q[0][1]); out.append(f'best shift from claim: dP {k[1]:+.1e} d, dt {k[2]*24:+.2f} h')
    P=P0;t0=T0; m,s,R=dep(t,f,e,P,t0,D); ph=np.linspace(.08,.92,85); nul=np.array([dep(t,f,e,P,t0+q*P,D)[:2] for q in ph]); red=max(1,np.std(nul[:,0]/nul[:,1])); out.append(f'all: {len(R)} transits depth {100*m:.2f}+-{100*s*red:.2f}% = {m/s/red:.1f} sig (red {red:.2f}, best other phase {np.max(nul[:,0]/nul[:,1])/red:.1f})')
    for nm,sel in(('S14-55',lambda s:s<56),('S56+',lambda s:s>55)):
        a=dep(*lc(tic,sel),P,t0,D); out.append(f'{nm}: n{len(a[2])} {100*a[0]:.2f}+-{100*a[1]*red:.2f} ({a[0]/a[1]/red:.1f} sig)')
    odd=R[:,0]%2==1
    A=[((R[j,1]/R[j,2]**2).sum()/(R[j,2]**-2).sum(),(R[j,2]**-2).sum()**-.5*red) for j in(odd,~odd)]; out.append('odd %.2f+-%.2f even %.2f+-%.2f'%tuple(100*np.array(A).ravel())+' diff %.1f sig'%((A[0][0]-A[1][0])/np.hypot(A[0][1],A[1][1])))
    x=dep(t,f,e,P,t0+P/2,D); out.append(f'secondary at 0.5: {100*x[0]:.2f}+-{100*x[1]*red:.2f}; max anywhere {100*np.max(nul[:,0]):.2f} at phase {ph[np.argmax(nul[:,0]/nul[:,1])]:.2f}')
    for h in(0,2): x=dep(*lc(tic,h=h),P,t0,D); out.append(f'aperture {2*h+1}x{2*h+1}: {100*x[0]:.2f}+-{100*x[1]*red:.2f}')
    for q in(.5,2.): x=dep(t,f,e,P*q,t0,D); out.append(f'at {q}P: {100*x[0]:.2f}+-{100*x[1]*red:.2f}')
    return '\n   '.join(out)
if __name__=='__main__':
    with PP(3) as p:
        for x in p.map(go,C): print(x,flush=True)
