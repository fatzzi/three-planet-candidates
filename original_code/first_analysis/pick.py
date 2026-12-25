import pandas as pd,numpy as np,glob; from sel import results
def picks(verbose=False):
    s=pd.concat([pd.read_parquet(f) for f in glob.glob('vetout/s1_*.parquet')],ignore_index=True)
    r=results().drop_duplicates('i').set_index('i')[['ID','GAIA','ra','dec','Tmag','Teff','rad','mass','d','contratio','known','nsec']]; s=s.join(r,on='i')
    s['Rc']=np.sqrt(s[['odd','even']].mean(axis=1).clip(0))*s.rad*9.95; s['sr']=s.snr/s.red; rho=s.mass/s.rad**3; s['Tx']=0.0759*(s.P/rho)**(1/3.)
    c={'snr':s.sr>7,'R':s.Rc<1.5,'oe':(s.oesig.abs()/s.red.clip(1)<4)|((s.odd/s.even-1).abs()<.1),'sec':((s.s5s<4.5)|(s.s5d<.08*s.even)),'secany':(s.secs<5)|(s.secd<.1*s.even),
       'flux':(s.dpsf/s.dap).between(.6,1.6),'dur':(s.T14/s.Tx).between(.25,1.7),'var':s.oos<.12*s.even,'nt':s.nt>=3}
    p=np.logical_and.reduce(list(c.values()))
    if verbose: print(len(s),{k:int(v.sum()) for k,v in c.items()},p.sum())
    return s,s[p]
if __name__=='__main__':
    s,p=picks(True); print(p.sort_values('sr',ascending=False)[['i','ID','Tmag','Teff','rad','nsec','P','depth','odd','even','Rc','T14','Tx','T12f','sr','oesig','s5s','secs','dpsf','dap','oos','nt','known']].round(3).to_string())
