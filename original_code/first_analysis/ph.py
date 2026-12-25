import numpy as np,pandas as pd,glob,sys,pickle,warnings; warnings.filterwarnings('ignore')
from scipy.optimize import least_squares; from scipy.special import erf
from concurrent.futures import ProcessPoolExecutor as PP
d=pd.read_csv('/root/w/r/cand3.csv').set_index('TIC'); nb=pd.read_csv('nbr.csv')
nb['T']=nb.phot_rp_mean_mag.fillna(nb.phot_g_mean_mag-.7)
yy,xx=np.mgrid[:13,:13]
def psf(x,y,s):
    f=lambda c,g:.5*(erf((g-c+.5)/s/2**.5)-erf((g-c-.5)/s/2**.5)); return f(x,xx)*f(y,yy)
def load(tic,s):
    z=np.load(f'px/{tic}_{s}.npz'); A=z['A']; t=z['t']; q=z['dq']; ok=(q==0)&np.isfinite(A.sum((0,1)))&(np.abs(A).sum((0,1))>0); A=A[:,:,ok].astype(float);t=t[ok]
    G=nb[nb.TIC==tic]; r=d.loc[tic]; dx=(G.ra-r.ra)*np.cos(np.radians(r.dec))*3600; dy=(G.dec-r.dec)*3600; J=z['J']; X=z['cx']+J[0,0]*dx+J[0,1]*dy; Y=z['cy']+J[1,0]*dx+J[1,1]*dy
    me=(G.source_id==r.Gaia_DR3).values; F=15000*10**(-.4*(G['T'].values-10)); k=(X>-3)&(X<16)&(Y>-3)&(Y<16)&(G['T']<20.5); k=k.values|me
    X,Y,F,me=X.values[k],Y.values[k],F[k],me[k]; D=np.median(A[:,:,::max(1,len(t)//400)],2)
    B=np.stack([np.ones(169),xx.ravel()/6-1,yy.ravel()/6-1],1); w=1/np.sqrt(np.abs(D.ravel())+20+.02**2*D.ravel()**2)
    def mod(p): return sum(f*psf(x+p[0],y+p[1],p[2]) for x,y,f in zip(X,Y,F))
    def res(p):
        M=np.c_[mod(p).ravel(),B]; c=np.linalg.lstsq(M*w[:,None],D.ravel()*w,rcond=None)[0]; return (D.ravel()-M@c)*w
    o=min((least_squares(res,[a,b,.65],bounds=([-1.5,-1.5,.4],[1.5,1.5,1.2]),loss='soft_l1',f_scale=3) for a in(-.4,.4) for b in(-.4,.4)),key=lambda o:o.cost)
    M=np.c_[mod(o.x).ravel(),B]; c=np.linalg.lstsq(M*w[:,None],D.ravel()*w,rcond=None)[0]
    x,y=X[me][0]+o.x[0],Y[me][0]+o.x[1]; P=psf(x,y,o.x[2]); ap=(np.abs(xx-round(x))<=1)&(np.abs(yy-round(y))<=1); lo=D<np.percentile(D,30); lo&=~ap
    f=A[ap].sum(0)-np.median(A[lo],0)*ap.sum(); f0=c[0]*F[me][0]*P[ap].sum()
    sm=A[int(round(y)),int(round(x))]-np.median(A[lo],0); s0=c[0]*F[me][0]*P[int(round(y)),int(round(x))]
    return dict(t=t,A=A,f=f/f0,fs=sm/s0,x=x,y=y,sg=o.x[2],scale=c[0],off=o.x[:2],J=J,s=s,crowd=f0/max(np.median(f),1),F=F[me][0]*c[0],X=X+o.x[0],Y=Y+o.x[1],FF=F*c[0])
def depths(L,P,t0,T,key='f',order=1):
    """depth of each transit from a local fit to the neighbouring out-of-transit points"""
    R=[]
    for z in L:
        t=z['t']; f=z[key]; n=np.round((t-t0)/P); x=t-t0-n*P; H=min(max(3*T,.25),P*.45); k=np.abs(x)<H
        for m in np.unique(n[k]):
            j=k&(n==m); a=x[j]; b=f[j]; i=np.abs(a)<T*.33; o=np.abs(a)>T*.62
            if i.sum()<3 or (o&(a<0)).sum()<6 or (o&(a>0)).sum()<6: continue
            c=np.polyfit(a[o],b[o],order); r=b-np.polyval(c,a); s=1.4826*np.median(np.abs(r[o]-np.median(r[o]))); g=np.abs(r)<5*s+.2; ii=i&g
            if ii.sum()<3: continue
            R.append((m,z['s'],-r[ii].mean(),s/np.sqrt(ii.sum())*1.1,s))
    return np.array(R).reshape(-1,5)
def comb(R):
    if len(R)<1: return np.nan,np.nan
    e=np.hypot(R[:,3],np.median(R[:,3])*.5); w=e**-2; v=R[:,2]
    for _ in range(3): m=(w*v).sum()/w.sum(); w=e**-2*(np.abs(v-m)<4*np.hypot(e,.0)+1e-9)
    return (w*v).sum()/w.sum(),w.sum()**-.5
def scan(L,P,t0,T,dts):
    out=[]
    for dt in dts:
        a=comb(depths(L,P,t0+dt,T)); out.append(a[0]/a[1])
    return np.array(out)
def run(tic):
    r=d.loc[tic]; secs=sorted(int(f.split('_')[-1][:-4]) for f in glob.glob(f'px/{tic}_*.npz')); Z={}
    for s in secs:
        try: Z[s]=load(tic,s)
        except Exception as e: print(tic,s,'fail',repr(e)[:80])
    o=dict(tic=tic); P=r.period_d;t0=r.T0_BJD_minus_2457000; T=r.T14_h/24; order=1
    for nm,L in(('old',[z for s,z in Z.items() if s<56]),('new',[z for s,z in Z.items() if s>55])):
        if not L: continue
        tm=np.median(np.concatenate([z['t'] for z in L])); ep=np.hypot(r.e_T0,r.e_period*(tm-t0)/P); W=min(max(4*ep,.03),P*.4); g=np.arange(-W,W+1e-9,max(T/8,.004)); S=scan(L,P,t0,T,g); dt=g[np.nanargmax(S)]
        R=depths(L,P,t0+dt,T,order=order); m,e=comb(R); m0,e0=comb(depths(L,P,t0,T,order=order))
        fz=[comb(depths(L,P,t0+dt+q*P,T,order=order)) for q in np.linspace(.12,.88,24)]; fz=np.array(fz); red=max(1,np.nanstd(fz[:,0]/fz[:,1])); 
        od=R[:,0]%2==1; O=comb(R[od]);E=comb(R[~od]); Rs=depths(L,P,t0+dt,T,'fs',order); cm=comb(Rs)
        sec=[comb(depths(L,P,t0+dt+q*P,T,order=order)) for q in(.5,)][0]; bs=fz[np.nanargmax(fz[:,0]/fz[:,1])]
        o[nm]=dict(n=len(R),dt_h=dt*24,ep_h=ep*24,depth=m,err=e*red,sig=m/e/red,sig_noshift=m0/e0/red,red=red,odd=O,even=E,oe=(O[0]-E[0])/np.hypot(O[1],E[1])/red,centre=(cm[0],cm[1]*red),sec=(sec[0],sec[1]*red),maxoff=bs[0]/bs[1]/red,persec={int(s):tuple(np.round(comb(R[R[:,1]==s]),4)) for s in np.unique(R[:,1])},crowd=np.median([z['crowd'] for z in L]),scale=np.median([z['scale'] for z in L]),R=R)
    pickle.dump(o,open(f'ph_{tic}.pkl','wb')); return o
if __name__=='__main__':
    np.set_printoptions(precision=4,suppress=True)
    with PP(4) as x:
        for o in x.map(run,d.index):
            r=d.loc[o['tic']]; print(f"\n{o['tic']} P={r.period_d:.4f} claimed {r.depth_pct:.2f}%")
            for k in('old','new'):
                if k in o:
                    v=o[k]; print(f"  {k}: n={v['n']} depth {100*v['depth']:.2f}±{100*v['err']:.2f}% ({v['sig']:.1f}σ, no-shift {v['sig_noshift']:.1f}) shift {v['dt_h']:+.2f}h (exp err {v['ep_h']:.2f}h) red {v['red']:.2f} odd-even {v['oe']:+.1f}σ centre-pixel {100*v['centre'][0]:.2f}±{100*v['centre'][1]:.2f} sec {100*v['sec'][0]:+.2f}±{100*v['sec'][1]:.2f} best off-phase {v['maxoff']:.1f}σ crowd {v['crowd']:.2f} scale {v['scale']:.2f}",flush=True)
