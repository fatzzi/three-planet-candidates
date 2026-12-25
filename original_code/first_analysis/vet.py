import os,re,ssl,urllib.request,urllib.parse,json,time,io,sys,warnings; warnings.filterwarnings('ignore')
import numpy as np,pandas as pd
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor
from scipy.optimize import least_squares
from search2 import load,rhos,clean,runmed
import dl
from point2 import locate
ctx=ssl.create_default_context(cafile=os.path.expanduser('~/.ccr/ca-bundle.crt'))
S3='https://stpubdata.s3.amazonaws.com/'
def get(u,rng=None,data=None,to=60,tries=4):
    for a in range(tries):
        try:
            q=urllib.request.Request(u,data=data,headers={'Range':'bytes=%d-%d'%rng} if rng else {})
            return urllib.request.urlopen(q,timeout=to,context=ctx).read()
        except urllib.error.HTTPError as e:
            if e.code in(403,404): return None
        except Exception: pass
        time.sleep(1+2*a)
    return None
def gaia(ra,dec,r=63):
    c='source_id,ra,dec,parallax,parallax_error,pmra,pmdec,phot_g_mean_mag,phot_bp_mean_mag,phot_rp_mean_mag,ruwe,non_single_star,phot_variable_flag,ipd_frac_multi_peak,radial_velocity,rv_amplitude_robust,phot_g_mean_flux_over_error,phot_g_n_obs'
    q=f"select {c} from gaiadr3.gaia_source where 1=contains(point('ICRS',ra,dec),circle('ICRS',{ra},{dec},{r/3600}))"
    b=get('https://gea.esac.esa.int/tap-server/tap/sync',data=urllib.parse.urlencode(dict(REQUEST='doQuery',LANG='ADQL',FORMAT='csv',QUERY=q)).encode())
    g=pd.read_csv(io.BytesIO(b)); g['sep']=np.hypot((g.ra-ra)*np.cos(np.radians(dec)),g.dec-dec)*3600; g['T']=g.phot_rp_mean_mag.fillna(g.phot_g_mean_mag-.6)
    return g.sort_values('sep').reset_index(drop=True)
def vsx(ra,dec,r=63):
    b=get(f'https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?-source=B/vsx/vsx&-c={ra:.5f}%2B{dec:.5f}&-c.rs={r}&-out=Name,Type,Period,_r'); 
    return None if b is None else [l.split('\t') for l in b.decode().split('\n') if l and l[0]!='#'][3:]
def trap(p,x):   # depth,T14,T12frac,t0,base
    d,T,f,t0,c=p; a=np.abs(x-t0); h=T/2; i=h*(1-f); return c-d*np.clip((h-a)/np.maximum(h-i,1e-4),0,1)
def trapsm(p,x,ex=.0208): return np.mean([trap(p,x+o) for o in np.linspace(-.5,.5,7)*ex],0)
def lcvet(L,P,t0,dur):
    out={};X=[];Y=[];E=[];S=[];N=[];HP=[];Ya=[]
    for s,t,p,a in L:
        if np.median(p)<=0 or np.median(a)<=0: continue
        yy=[]
        for f in(p,a):
            f=f.astype(float)/np.median(f); n=np.round((t-t0)/P); x=t-t0-n*P; it=np.abs(x)<dur*.75
            if (~it).sum()<200: yy=None;break
            tr=np.interp(t,t[~it],runmed(t[~it],f[~it],.45)); yy.append(f-tr)   # masked detrend
        if yy is None: continue
        y=(yy[0]+yy[1])/2; e=1.4826*np.median(np.abs(y[~it])); gp=np.r_[0,np.where(np.diff(t)>.5)[0]+1,len(t)]
        ok=np.ones(len(t),bool)
        for u,v in zip(gp[:-1],gp[1:]): ok[u:v]=(t[u:v]>t[u]+.35)&(t[u:v]<t[v-1]-.2)
        ok&=(y<4*e)&(y>-1.7); X.append(x[ok]);Y.append(y[ok]);E.append(np.full(ok.sum(),e));S.append(np.full(ok.sum(),s));N.append(n[ok]);HP.append(yy[0][ok]);Ya.append(yy[1][ok])
    x,y,e,s,n,hp,ya=map(np.concatenate,(X,Y,E,S,N,HP,Ya)); w=e**-2
    k=np.abs(x)<2.5*dur; best=None
    dbox=-np.average(y[np.abs(x)<dur*.35],weights=w[np.abs(x)<dur*.35])
    for f0 in(.2,.5,.95):
        r=least_squares(lambda p:(y[k]-trapsm(p,x[k]))/e[k],[max(dbox,1e-3),dur*1.1,f0,0,0],bounds=([0,.02,.02,-dur,-.05],[1.5,dur*3,1,dur,.05]),loss='soft_l1',x_scale=[.01,.02,.3,.01,.01])
        if best is None or r.cost<best.cost: best=r
    d,T,f,tc,c=best.x; out.update(depth=d,T14=T,T12f=f,dt=tc); core=np.abs(x-tc)<T*.3
    def dep(m): return (-np.average(y[m]-c,weights=w[m]),w[m].sum()**-.5) if m.sum()>1 else (np.nan,np.nan)
    o,oe=dep(core&(n%2==1)); q,qe=dep(core&(n%2==0)); out.update(odd=o,even=q,oesig=(o-q)/np.hypot(oe,qe))
    dn=np.average(-hp[core],weights=w[core]);da=np.average(-ya[core],weights=w[core]);out.update(dpsf=dn,dap=da)
    a=dep(core); out['snr']=a[0]/a[1]; ph=(x/P)%1
    z=[]; 
    for c0 in np.arange(.1,.9,T*.3/P):
        m=np.abs(ph-c0)*P<T*.3; v=dep(m); z.append((c0,*v))
    z=np.array(z); sg=z[:,1]/z[:,2]; rs=max(1,1.4826*np.nanmedian(np.abs(sg-np.nanmedian(sg)))); j=np.nanargmax(sg); m=np.abs(ph-.5)*P<T*.3; v=dep(m)
    out.update(red=rs,secp=z[j,0],secd=z[j,1],secs=sg[j]/rs,s5d=v[0],s5s=v[1] and v[0]/v[1]/rs)
    ps=[]; 
    for q in np.unique(s): 
        v=dep(core&(s==q)); ps.append((int(q),*np.round(v,4)))
    out['persec']=ps; tn=[]
    out['nt']=len(np.unique(n[core])); out['oot']=1.4826*np.median(np.abs(y))
    return out,(x,y,e,n,ph)
_t={}
def cube(sec,cam,ccd,xf,yf,h=5):
    """raw FFI cutout time series through byte ranges; xf,yf are 0-based FFI pixel indices"""
    u=f'{S3}tess/public/mast/tess-s{sec:04d}-{cam}-{ccd}-cube.fits'
    if u not in _t:
        b=get(u,(0,2880*12)); 
        if b is None: return None
        def hd(b,o):
            e=re.search(rb'END {77}',b[o:]).end()+o; H={m[0].decode().strip():m[1].decode().strip() for m in re.findall(rb'(NAXIS\d *|TFIELDS|TTYPE\d+ *|TFORM\d+ *)= *([^/]{1,40})',b[o:e])}; return H,(e+2879)//2880*2880
        i=b.find(b'XTENSION'); H,o=hd(b,i); n1,n2,n3,n4=[int(H[f'NAXIS{k}']) for k in(1,2,3,4)]
        en=o+(n1*n2*n3*n4*4+2879)//2880*2880
        from astropy.io import fits
        from astropy.table import Table
        tail=get(u,(en,en+40_000_000)); T=fits.BinTableHDU.fromstring(tail) ; D=T.data
        _t[u]=(o,n1,n2,n3,n4,(D['TSTART']+D['TSTOP'])/2+0,np.array(D['DQUALITY']))
    o,n1,n2,n3,n4,tm,dq=_t[u]; x0=int(round(xf))-h; y0=int(round(yf))-h; w=2*h+1
    if x0<0 or y0<0 or x0+w>n3 or y0+w>n4: return None
    st=n1*n2*4
    with ThreadPoolExecutor(11) as ex: R=list(ex.map(lambda r:get(u,(o+(r*n3+x0)*st,o+(r*n3+x0+w)*st-1)),range(y0,y0+w)))
    if any(r is None for r in R): return None
    A=np.stack([np.frombuffer(r,'>f4').reshape(w,n2,n1)[:,:,0] for r in R]).astype(float)   # y,x,t
    return tm,dq,A,xf-x0,yf-y0

def shift(dirim,s,c,k,x0y0,G):
    """offset between predicted and true positions, from fitting Gaia stars to the direct image"""
    cc,kk,X,Y=locate(G.ra.values,G.dec.values,s); m=(cc==c)&(kk==k); X=X[m]+43.5-x0y0[0]; Y=Y[m]-.5-x0y0[1]; F=10**(-.4*(G['T'].values[m]-15))
    j=(X>-3)&(X<14)&(Y>-3)&(Y<14)&np.isfinite(F); X,Y,F=X[j],Y[j],F[j]; yy,xx=np.mgrid[:11,:11]
    def im(p): return (F[:,None,None]*np.exp(-((xx-X[:,None,None]-p[0])**2+(yy-Y[:,None,None]-p[1])**2)/2/p[2]**2)).sum(0)
    D=dirim-np.percentile(dirim,5)
    def res(p):
        M=im(p); A=np.stack([M.ravel(),np.ones(121),xx.ravel(),yy.ravel()],1); wt=1/np.sqrt(np.abs(D.ravel())+np.median(D)+5); q=np.linalg.lstsq(A*wt[:,None],D.ravel()*wt,rcond=None)[0]; return (D.ravel()-A@q)*wt
    b=None
    for x in(-1,0,1):
        for y in(-1,0,1):
            r=least_squares(res,[x,y,.75],bounds=([-2.5,-2.5,.5],[2.5,2.5,1.3]),loss='soft_l1')
            if b is None or r.cost<b.cost: b=r
    M=im(b.x); return b.x[0],b.x[1],b.x[2],np.corrcoef(M.ravel(),D.ravel())[0,1]
def diffim(ra,dec,P,t0,T,secs,G,maxs=4):
    out=[]; used=0
    for s in secs:
        if used>=maxs: break
        c,k,X,Y=locate(np.array([ra]),np.array([dec]),s)
        if c[0]==0: continue
        xf,yf=X[0]+43.5,Y[0]-.5; q=cube(s,c[0],k[0],xf,yf)
        if q is None: continue
        tm,dq,A,cx,cy=q; ok=(dq==0)&np.isfinite(A.sum((0,1)))&(A.sum((0,1))!=0)
        n=np.round((tm-t0)/P); x=tm-t0-n*P; it=ok&(np.abs(x)<T*.32); ot=ok&(np.abs(x)>T*.6)&(np.abs(x)<T*.6+max(T,.08)*1.3); d=[]
        for m in np.unique(n[it]):
            b1=ot&(n==m)&(x<0); b2=ot&(n==m)&(x>0)
            if b1.sum()<1 or b2.sum()<1: continue
            I=(A[:,:,b1].mean(2)+A[:,:,b2].mean(2))/2-A[:,:,it&(n==m)].mean(2); d.append(I-np.median(I))
        if len(d)<2: continue
        d=np.array(d); m=np.median(d,0) if len(d)>2 else d.mean(0); e=1.4826*np.median(np.abs(d-m),0)/np.sqrt(len(d))*1.25; dirim=np.median(A[:,:,ok],2)
        sx,sy,sg,cor=shift(dirim,s,c[0],k[0],(xf-cx,yf-cy),G); tx,ty=cx+sx,cy+sy; ee=np.maximum(e,np.median(e)); yy,xx=np.mgrid[:11,:11]
        g=lambda p:p[0]*np.exp(-((xx-p[1])**2+(yy-p[2])**2)/2/p[4]**2)+p[3]; b=None; pk=np.unravel_index(np.argmax(m[2:-2,2:-2]),(7,7))
        for ax,ay in((tx,ty),(pk[1]+2,pk[0]+2)):
            r=least_squares(lambda p:((m-g(p))/ee).ravel(),[max(m.max(),1e-2),ax,ay,0,.8],bounds=([0,-1,-1,-np.inf,.5],[np.inf,11,11,np.inf,1.4]),loss='soft_l1')
            if b is None or r.cost<b.cost: b=r
        try: er=np.sqrt(np.diag(np.linalg.inv(b.jac.T@b.jac)))
        except Exception: er=np.full(5,np.nan)
        # sky offset of the source: numerical jacobian of locate
        h=.003; _,_,Xa,Ya=locate(np.array([ra+h/np.cos(np.radians(dec)),ra]),np.array([dec,dec+h]),s); J=np.array([[Xa[0]-X[0],Xa[1]-X[0]],[Ya[0]-Y[0],Ya[1]-Y[0]]])/h/3600
        try: sky=np.linalg.solve(J,[b.x[1]-tx,b.x[2]-ty])
        except Exception: sky=[np.nan]*2
        out.append(dict(s=s,off=float(np.hypot(b.x[1]-tx,b.x[2]-ty)),eoff=float(np.hypot(er[1],er[2])/1.41),dE=float(sky[0]),dN=float(sky[1]),sn=float(b.x[0]/er[0]),n=len(d),cor=float(cor),sh=(round(float(sx),2),round(float(sy),2)),img=m,dir=dirim,tx=tx,ty=ty)); used+=1
    return out
