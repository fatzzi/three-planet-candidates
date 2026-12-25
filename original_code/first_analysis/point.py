import pandas as pd,numpy as np,sys
from concurrent.futures import ProcessPoolExecutor
from tess_stars2px import tess_stars2px_function_entry as tp
SEC=list(range(14,27))+[40,41]+list(range(47,56))
def f(a):
    ids,ra,dec=a; out=[]
    for s in SEC:
        r=tp(ids,ra,dec,trySector=s)
        k=(r[3]==s)
        out.append(np.array([r[0][k],r[3][k],r[4][k],r[5][k]],dtype=np.int64))
    return np.concatenate(out,axis=1)
if __name__=='__main__':
    d=pd.read_parquet('tic_md.parquet'); d=d[(d.GAIA>0)&(d.d<600)].drop_duplicates('GAIA')
    for e in(60,65,70,75):
        for t in(15,15.5,16): print(e,t,((d.eclat>e)&(d.Tmag<t)).sum(),((d.eclat>e)&(d.Tmag<t)&~(d.contratio>.5)).sum())
    x=d[(d.eclat>62)&(d.Tmag<15.5)&~(d.contratio>1)].sample(frac=1,random_state=1).reset_index(drop=True)
    print(len(x)); x.to_parquet('targets.parquet')
    ch=[(x.ID.values[i:i+2000],x.ra.values[i:i+2000],x.dec.values[i:i+2000]) for i in range(0,len(x),2000)]
    with ProcessPoolExecutor(4) as ex: R=np.concatenate(list(ex.map(f,ch)),axis=1)
    p=pd.DataFrame(R.T,columns=['ID','sec','cam','ccd']); p.to_parquet('point.parquet'); print(len(p),p.groupby('sec').size().to_dict())
