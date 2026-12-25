"""TRICERATOPS+ false-positive probability from the folded TESS light curve; nearby stars excluded by pixel localisation"""
import sys,pickle,time,numpy as np,pandas as pd,warnings; warnings.filterwarnings('ignore')
import triceratops.triceratops as tr
from astropy.coordinates import SkyCoord
_c=pd.read_csv('/root/w/r/cand3.csv').set_index('TIC'); _r=_c.loc[int(sys.argv[1])]
tr.Catalogs.query_object=lambda name,radius,catalog: tr.Catalogs.query_region(SkyCoord(_r.ra,_r.dec,unit='deg'),radius=radius,catalog=catalog)   # name resolver host is not reachable here
tic,kind,N,rep=int(sys.argv[1]),sys.argv[2],int(sys.argv[3]),int(sys.argv[4]); t0=time.time()
J=pickle.load(open('/root/w/r/joint.pkl','rb'))[tic,kind]; F=pd.read_csv('/root/w/r/final3.csv').set_index('TIC').loc[tic]
P=F.P; Tc=np.median(J['Tc']+J['ch'][:,3]); x=(J['t']-Tc+P/2)%P-P/2; k=np.abs(x)<.15; x=x[k]; w=J['e'][k]**-2; y=J['y'][k]-J['best'][5]
bw=.0104; j=np.floor(x/bw).astype(int); u,i,c=np.unique(j,return_inverse=True,return_counts=True); W=np.bincount(i,w); g=c>5; bx=(np.bincount(i,w*x)/W)[g]; by=1+(np.bincount(i,w*y)/W)[g]; be=W[g]**-.5
o=np.abs(bx)>F.dur/48*1.15; err=max(np.median(be),np.std(by[o])); 
import os; fn=f'tg_{tic}.pkl'
if os.path.exists(fn): T=pickle.load(open(fn,'rb'))
else:
    T=tr.target(ID=tic,sectors=np.array([20 if tic!=272751709 else 20])); pickle.dump(T,open(fn,'wb'))
if rep==0: print(tic,T.stars[['ID','Tmag','mass','rad','Teff','plx','sep (arcsec)']].head(5).to_string(),T.trilegal_fname,'img',len(T.TESS_images),flush=True)
if len(sys.argv)>5: sys.exit()
T.stars['fluxratio']=0.; T.stars['tdepth']=0.; T.stars.loc[0,['fluxratio','tdepth']]=[1.,F.depth_pct/100*.92]   # neighbours excluded: difference images rule each out
np.random.seed(rep); T.calc_probs(time=bx,flux_0=by,flux_err_0=err,P_orb=float(P),N=N,parallel=True,verbose=0,exptime=.0208,contrast_curve_file='/root/w/tc/gaia_cc.csv',filt='TESS')
q=T.probs.groupby('scenario').prob.sum().sort_values(ascending=False); print(tic,kind,rep,'FPP %.4f NFPP %.4f'%(T.FPP,T.NFPP),'err %.2e'%err,q[q>.002].round(4).to_dict(),round(time.time()-t0),'s',flush=True)
