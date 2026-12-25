import sys,asyncio,pandas as pd,numpy as np,pickle
import dl
p=pd.read_csv('sec.csv'); d=pd.read_csv('cand3.csv').set_index('TIC'); p=p[p.sec<117]
q=pd.DataFrame(dict(i=p.TIC,GAIA=d.Gaia_DR3.reindex(p.TIC).values,sec=p.sec,cam=p.cam,ccd=p.ccd))
out,miss=asyncio.run(dl.run(q)); pickle.dump(out,open('tglc.pkl','wb')); print('tglc',len(out),miss,{t:sorted(o[1] for o in out if o[0]==t) for t in d.index})
