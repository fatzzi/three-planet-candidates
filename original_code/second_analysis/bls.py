# blind box search + fold. light curves: raw 3x3 sums, flattened with 1.5-d running median, no ephemeris supplied
import pickle,numpy as np,sys
from astropy.timeseries import BoxLeastSquares as B
from scipy.ndimage import median_filter
from concurrent.futures import ProcessPoolExecutor as PP
T={'237217148':15.27,'367855461':15.43,'272751709':15.67}
from scipy.special import erf
def eef(x,y,cx,cy,s=.72,h=1):
    f=lambda c,g:.5*(erf((g+h+.5-c)/s/2**.5)-erf((g-h-.5-c)/s/2**.5)); return f(x,cx)*f(y,cy)
def lc(tic,sel=lambda s:True,h=1):
    t=[];f=[];s_=[]
    for a in pickle.load(open('red.pkl','rb'))[tic]:
        s,tt,F,x,y=a[:5]
        if not sel(s): continue
        if np.median(F[:,6:9,6:9].sum((1,2)))<40: continue  # star off the illuminated detector
        cx,cy=int(round(x)),int(round(y)); a=F[:,cy-h:cy+h+1,cx-h:cx+h+1].sum((1,2)); f0=15000*10**(-.4*(T[tic]-10))*eef(x,y,cx,cy,h=h)
        g=np.zeros(len(a)); seg=np.cumsum(np.r_[0,np.diff(tt)>.4])
        ok=np.zeros(len(a),bool)
        for q in np.unique(seg):
            j=seg==q
            if j.sum()<60: continue
            g[j]=a[j]-median_filter(a[j],73,mode='nearest'); ok[j]=True; z=np.where(j)[0]; ok[z[:12]]=False; ok[z[-6:]]=False
        r=g/f0; sc=1.4826*np.median(np.abs(r[ok])); ok&=(r<4*sc)&(r>-.12)
        t.append(tt[ok]);f.append(r[ok]);s_.append(np.full(ok.sum(),sc))
    return np.concatenate(t),np.concatenate(f),np.concatenate(s_)
def job(a):
    tic,p0,p1=a; t,f,e=lc(tic); b=B(t,f,e); n=int((1/p0-1/p1)*(t[-1]-t[0])/.03*1.0); per=1/np.linspace(1/p1,1/p0,n)
    best=[]
    for c in np.array_split(per,max(1,n//4000)):
        r=b.power(c,[.08],oversample=4); i=np.argsort(r.depth_snr)[-3:]; best+=[(r.depth_snr[k],c[k],r.transit_time[k],r.depth[k]) for k in i]
    return tic,sorted(best)[-6:]
if __name__=='__main__':
    J=[]
    for tic in ('237217148','367855461','272751709'):
        ed=1/np.linspace(1/1.5,1/12,9); J+=[(tic,ed[i],ed[i+1]) for i in range(8)]
    R={}
    with PP(4) as p:
        for t,b in p.map(job,J): R.setdefault(t,[]).extend(b)
    for t,b in R.items(): 
        print(t)
        for x in sorted(b)[::-1][:8]: print('   snr %.1f P %.5f t0 %.3f depth %.4f'%x)
