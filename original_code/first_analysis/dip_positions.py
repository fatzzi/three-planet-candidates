from ph import *; import cen; from scipy.optimize import minimize
def go(t):
    o=cen.one(t); Z=[]
    for (s,D,E,x,y,sg) in o['rows']:
        J=np.load(f'px/{t}_{s}.npz')['J']; Bk=np.stack([np.ones(169),xx.ravel()/6-1,yy.ravel()/6-1],1); Z.append((s,D,E,x,y,sg,J,Bk))
    def c(z,p):
        s,D,E,x,y,sg,J,Bk=z; M=np.c_[psf(x+p[0],y+p[1],sg).ravel(),Bk]/E.ravel()[:,None]; q=(D/E).ravel(); a=np.linalg.lstsq(M,q,rcond=None)[0]; return ((q-M@a)**2).sum()
    def fit(f,h):
        m=minimize(f,(0,0),method='Nelder-Mead',options=dict(xatol=h/100,fatol=.01,initial_simplex=[(0,0),(h,0),(0,h)])); return m.x,m.fun
    sky=lambda L:(lambda p:sum(c(z,z[6]@np.array(p)) for z in L)); pix=lambda L:(lambda p:sum(c(z,p) for z in L)); c0=sky(Z)((0,0))
    a=fit(sky(Z),4.); b=fit(pix(Z),.2)
    # local quadratic per sector so that a bootstrap over sectors is instant
    Q=[]; h=6.
    for z in Z:
        f=sky([z]); g=np.array([(i,j) for i in(-h,0,h) for j in(-h,0,h)]); v=np.array([f(q) for q in g]); A=np.c_[np.ones(9),g,g[:,0]**2/2,g[:,0]*g[:,1],g[:,1]**2/2]; k=np.linalg.lstsq(A,v,rcond=None)[0]; Q.append((k[1:3],np.array([[k[3],k[4]],[k[4],k[5]]])))
    rg=np.random.default_rng(0); n=len(Q); B=[]
    for _ in range(4000):
        i=rg.integers(0,n,n); B.append(-np.linalg.solve(sum(Q[k][1] for k in i),sum(Q[k][0] for k in i)))
    B=np.array(B); out=[f"{t} n {n} sky-fixed E {a[0][0]:+.1f} N {a[0][1]:+.1f} gain {c0-a[1]:.1f} | bootstrap error {B[:,0].std():.1f} {B[:,1].std():.1f} | pixel-fixed {b[0].round(2)} px gain {c0-b[1]:.1f}"]
    for nm,L in(('S14-26',[z for z in Z if z[0]<30]),('S40-60',[z for z in Z if 30<z[0]<61]),('S73-86',[z for z in Z if z[0]>70])):
        if L: q=fit(sky(L),4.); out.append(f"   {nm} n{len(L)} E {q[0][0]:+.1f} N {q[0][1]:+.1f} gain {sky(L)((0,0))-q[1]:.1f}")
    return '\n'.join(out)
if __name__=='__main__':
    with PP(3) as x:
        for r in x.map(go,[237217148,367855461,272751709]): print(r,flush=True)
