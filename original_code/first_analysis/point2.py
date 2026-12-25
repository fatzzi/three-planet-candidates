import pandas as pd,numpy as np
import tess_stars2px as T
SEC=list(range(14,27))+[40,41]+list(range(47,56))
def locate(ra,dec,s):
    sc=T.TESS_Spacecraft_Pointing_Data(trySector=s); L=sc.fpgObjs[0]
    v=np.array(L.sphereToCart(ra,dec)); cam=np.zeros(len(ra),int); ccd=cam.copy(); X=np.zeros(len(ra)); Y=X.copy()
    for j in range(4):
        c=L.rmat4[j]@v; t2=(c[0]**2+c[1]**2)/c[2]**2; r=np.sqrt(t2)
        o=L.optcon[j]; R=o[0]*sum(o[k]*t2**(k-1) for k in range(1,6))   # mm per tan
        x=-c[0]/c[2]*R; y=-c[1]/c[2]*R
        q=np.where(x>=0,np.where(y>=0,0,3),np.where(y>=0,1,2))
        a=np.radians(L.ccdang[j][q]); dx=x-L.ccdxy0[j][q,0]; dy=y-L.ccdxy0[j][q,1]
        px=(np.cos(a)*dx+np.sin(a)*dy)/.015; py=(-np.sin(a)*dx+np.cos(a)*dy)/.015
        ok=(c[2]>.9)&(px>44)&(px<2092)&(py>0)&(py<2048)
        cam[ok]=j+1; ccd[ok]=q[ok]+1; X[ok]=px[ok]; Y[ok]=py[ok]
    return cam,ccd,X,Y
if __name__=='__main__':
    d=pd.read_parquet('targets.parquet'); out=[]
    from tess_stars2px import tess_stars2px_function_entry as tp
    for s in SEC:
        cam,ccd,X,Y=locate(d.ra.values,d.dec.values,s); k=cam>0
        out.append(pd.DataFrame(dict(i=np.where(k)[0],ID=d.ID.values[k],GAIA=d.GAIA.values[k],sec=s,cam=cam[k],ccd=ccd[k],x=X[k],y=Y[k])))
        if s in(14,50):
            r=tp(d.ID.values[:300],d.ra.values[:300],d.dec.values[:300],trySector=s); g=r[3]==s
            print('check',s,g.sum(),(cam[:300]>0).sum(),list(zip(r[0][g][:3],r[4][g][:3],r[5][g][:3],r[6][g][:3],r[7][g][:3])),out[-1].head(3).values.tolist())
    p=pd.concat(out); p.to_parquet('point.parquet'); print(len(p),p.groupby('sec').size().to_dict()); print(p.groupby('i').size().describe())
