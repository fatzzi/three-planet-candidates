import sys,os;sys.path.insert(0,'/root/w/rc');os.chdir('/root/w/rc')
import re,pickle,numpy as np
import warnings;warnings.filterwarnings('ignore')
src=open('bls.py').read().replace('<40: continue','<CUT*(15000*10**(-.4*(T[tic]-10))*FR+(1-FR)): continue')
ns={'__name__':'x'};ns.update(CUT=40,FR=0);exec(compile(src,'b','exec'),ns);import bls,fold
D=pickle.load(open('red.pkl','rb'));print({k:len(v) for k,v in D.items()})
for tic in ["272751709"]:
    P,T0,d=fold.C[tic];d/=24
    tot=15000*10**(-.4*(ns['T'][tic]-10)); med=[]
    for a in D[tic]:
        F=a[2];x,y=a[3:5];cx,cy=int(round(x)),int(round(y))
        med.append((a[0],np.median(F[:,6:9,6:9].sum((1,2))),tot*ns['eef'](x,y,cx,cy)))
    m=np.array(med);print('\n',tic,'expected star flux in 3x3: %.0f-%.0f e/s'%(m[:,2].min(),m[:,2].max()),'| sector fluxes sorted',np.sort(m[:,1]).round().astype(int).tolist())
    for cut in (-1e9,0,10,20,30,40,50,60,70,80,90,100,120):
        ns['CUT']=cut;L=[]
        for sel in (lambda s:True,lambda s:s>55):
            try:
                t,f,e=ns['lc'](tic,sel); a,s,R=fold.dep(t,f,e,P,T0,d)
                nul=np.array([fold.dep(t,f,e,P,T0+q*P,d)[:2] for q in np.linspace(.08,.92,40)]);red=max(1,np.std(nul[:,0]/nul[:,1]))
                L.append('n%d %.2f%% %.1fs(red %.2f)'%(len(R),100*a,a/s/red,red))
            except Exception as x: L.append(repr(x)[:40])
        print('  cut %6.0f sectors %d'%(cut,(m[:,1]>=cut).sum()),*L,sep=' | ')
