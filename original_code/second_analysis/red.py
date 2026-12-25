# fresh photometry from TESScut: 3x3 aperture and central pixel, background = column+row-local median of faint pixels, Gaia not used
import zipfile,io,glob,numpy as np,warnings; warnings.filterwarnings('ignore')
from astropy.io import fits; from astropy.wcs import WCS
from concurrent.futures import ProcessPoolExecutor as PP
import csv
R={r['tic']:(float(r['ra']),float(r['dec'])) for r in csv.DictReader(open('stars.csv'))}
def one(fn):
    tic,s=fn[4:-4].split('_'); s=int(s); z=zipfile.ZipFile(fn); out=[]
    for nm in z.namelist():
        h=fits.open(io.BytesIO(z.read(nm))); d=h[1].data; w=WCS(h[2].header); x,y=w.all_world2pix(*R[tic],0)
        t=d['TIME']; F=d['FLUX'].astype(float); q=d['QUALITY']; ok=(q==0)&np.isfinite(t)&(np.nansum(F,(1,2))!=0)&np.isfinite(F).all((1,2)); t=t[ok];F=F[ok]
        if len(t)<200: continue
        # bin to 30 min for 200s/10min cadences
        cad=np.median(np.diff(t))
        if cad<.015:
            k=np.floor((t-t[0])*48).astype(int); u,i,c=np.unique(k,return_inverse=True,return_counts=True); B=np.zeros((len(u),)+F.shape[1:]); np.add.at(B,i,F); F=B/c[:,None,None]; t=np.bincount(i,t)/c; g=c>=max(1,.6*np.median(c)); t=t[g];F=F[g]
        M=np.median(F,0); lo=M<np.percentile(M,25); bg=np.median(F[:,lo],1); F=F-bg[:,None,None]
        out.append((t,F.astype("f4"),float(x),float(y),h[2].header.tostring()))
    return tic,s,out
if __name__=='__main__':
    import pickle; D={}
    with PP(4) as p:
        for tic,s,o in p.map(one,sorted(glob.glob('cut/*.zip'))):
            for a in o: D.setdefault(tic,[]).append((s,)+a)
    pickle.dump(D,open('red.pkl','wb'))
    for k,v in D.items(): print(k,len(v),sum(len(a[1]) for a in v),'xy0',v[0][3:],v[0][2].shape)
