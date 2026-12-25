import sys; sys.argv=['x']; import pandas as pd,numpy as np
d=pd.read_csv('cand3.csv').set_index('TIC'); F=pd.read_csv('final3.csv').set_index('TIC')
for t in d.index:
    P,T0=F.P[t],F.Tc[t]; g=pd.read_csv(f'dlk/{d.Gaia_DR3[t]}_EPOCH_PHOTOMETRY.csv'); tb=g.g_obs_time.values+55197+2400000.5-2457000; ph=(tb-T0+P/2)%P-P/2; f=g.g_flux/np.median(g.g_flux)-1; i=np.abs(ph)<F.dur[t]/48*.8; print(t,'Gaia n',len(g),'scatter %.2f%%'%(148*np.median(abs(f-np.median(f)))),'in-transit',(100*f[i]).round(2).tolist())
t=237217148; z=pd.read_csv(f'ztf_{t}.csv'); P,T0,T=F.P[t],F.Tc[t],F.dur[t]/24; X=[]
for o,g in z.groupby('oid'):
    if len(g)<25: continue
    y=1-10**(-.4*(g.mag-g.mag.median())); s=1.4826*np.median(abs(y-y.median())); X.append(np.c_[g.hjd+69.2/86400-2457000,y,np.hypot(g.magerr*.92,np.sqrt(max(s**2-(g.magerr*.92).median()**2,0)))])
x,y,e=np.concatenate(X).T; k=abs(y)<.5; x,y,e=x[k],y[k],e[k]; w=e**-2
def dep(t0): ph=(x-t0+P/2)%P-P/2; i=abs(ph)<T*.35; o=abs(ph)>T; return np.average(y[i],weights=w[i])-np.average(y[o],weights=w[o]),w[i].sum()**-.5,i.sum()
v=dep(T0); r=np.std([dep(T0+f*P)[0]/dep(T0+f*P)[1] for f in np.linspace(.08,.92,60)]); print('ZTF',t,'depth %.2f+-%.2f%% n_in %d of %d, %.1f sigma'%(100*v[0],100*v[1]*max(1,r),v[2],len(x),v[0]/v[1]/max(1,r)))
