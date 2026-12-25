"""pixel cutouts of raw FFI cubes by byte range + WCS from cube table. saves px/{tic}_{sec}.npz"""
import re,io,sys,os,time,numpy as np,pandas as pd,requests,warnings; warnings.filterwarnings('ignore')
from concurrent.futures import ThreadPoolExecutor as T, ProcessPoolExecutor as PP
from astropy.io import fits; from astropy.wcs import WCS
S=requests.Session(); S.mount('https://',requests.adapters.HTTPAdapter(pool_maxsize=16))
def get(u,a,b):
    for k in range(5):
        try:
            r=S.get(u,headers={'Range':f'bytes={a}-{b}'},timeout=90)
            if r.status_code==206 and len(r.content)==b-a+1: return r.content
        except Exception: pass
        time.sleep(1+2*k)
    raise RuntimeError('get')
def one(a):
    tic,ra,dec,s,c,k,x,y,size=a; fn=f'px/{tic}_{s}.npz'
    if os.path.exists(fn): return 'have'
    try:
        u=f'https://stpubdata.s3.amazonaws.com/tess/public/mast/tess-s{s:04d}-{c}-{k}-cube.fits'
        b=get(u,0,2880*12-1); i=b.find(b'XTENSION'); h=fits.Header.fromstring(b[i:i+2880*2]); n1,n2,n3,n4=[h[f'NAXIS{q}'] for q in(1,2,3,4)]
        e=re.search(rb'END {77}',b[i:]).end(); o=i+(e+2879)//2880*2880; en=o+(n1*n2*n3*n4*4+2879)//2880*2880
        D=fits.BinTableHDU.fromstring(get(u,en,size-1)).data; names=D.names
        tm=(D['TSTART']+D['TSTOP'])/2; dq=np.array(D['DQUALITY']); j=np.where(dq==0)[0]; j=j[len(j)//2]
        H=fits.Header()
        for q in names:
            if re.fullmatch(r'(CTYPE|CRVAL|CRPIX|CUNIT)[12]P?|CD[12]_[12]|(A|B|AP|BP)_(\d_\d|ORDER|DMAX)|WCSAXES|RADESYS|EQUINOX',q) and not q.endswith('P'):
                v=D[q][j]; v=v.item() if hasattr(v,'item') else v
                H[q]=v
        H['NAXIS']=2; w=WCS(H); X,Y=w.all_world2pix(ra,dec,0); h_=6; x0=int(round(float(X)))-h_; y0=int(round(float(Y)))-h_; W=2*h_+1
        if x0<0 or y0<0 or x0+W>n3 or y0+W>n4: return f'edge {tic} {s}'
        st=n1*n2*4
        with T(8) as ex: R=list(ex.map(lambda r:get(u,o+(r*n3+x0)*st,o+(r*n3+x0+W)*st-1),range(y0,y0+W)))
        A=np.stack([np.frombuffer(r,'>f4').reshape(W,n2,n1)[:,:,0] for r in R]).astype('f4')
        J=np.array([np.array(w.all_world2pix(ra+.003/np.cos(np.radians(dec)),dec,0))-[X,Y],np.array(w.all_world2pix(ra,dec+.003,0))-[X,Y]]).T/.003/3600
        np.savez(fn+'.tmp.npz',t=tm,dq=dq,A=A,cx=X-x0,cy=Y-y0,J=J); os.rename(fn+'.tmp.npz',fn); return 'ok'
    except Exception as ex: return f'ERR {tic} {s} {ex!r}'
if __name__=='__main__':
    p=pd.read_csv('sec.csv'); d=pd.read_csv('/root/w/r/cand3.csv').set_index('TIC')
    p=p[(p['size']>0)&(p.sec>55)] if sys.argv[1]=='new' else p[(p['size']>0)&(p.sec<56)]
    if len(sys.argv)>2: p=p.head(int(sys.argv[2]))
    J=[(r.TIC,d.ra[r.TIC],d.dec[r.TIC],r.sec,r.cam,r.ccd,r.x,r.y,r.size_) for r in p.rename(columns={'size':'size_'}).itertuples()]; t=time.time()
    import collections; C=collections.Counter()
    with PP(8) as x:
        for r in x.map(one,J): C[r]+=1
    print(C,time.time()-t)
