"""Combine the two independent fits, write the ExoFOP planet-parameter file, notes and one figure per star."""
import sys,json,pickle; sys.argv=['x']; import numpy as np,pandas as pd,batman
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT='/mnt/project-files/exofop-prep/'; R=pickle.load(open('joint.pkl','rb')); d=pd.read_csv('cand3.csv').set_index('TIC')
INK,MUT,GRID,C1,C2='#191919','#666666','#e1e0d9','#257de0','#f47230'
plt.rcParams.update({'font.size':9,'text.color':INK,'axes.labelcolor':MUT,'xtick.color':MUT,'ytick.color':MUT,'axes.edgecolor':GRID,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'#ffffff','axes.facecolor':'#ffffff'})
RE,AU=109.076,215.032   # Rsun in Rearth, AU in Rsun
def curve(k,b,ar,P,x,ex=None):
    m=batman.TransitParams(); m.t0=0;m.per=P;m.rp=k;m.a=ar;m.inc=np.degrees(np.arccos(b/ar));m.ecc=0;m.w=90;m.u=[.25,.3];m.limb_dark='quadratic'
    return (batman.TransitModel(m,x,supersample_factor=7,exp_time=ex) if ex else batman.TransitModel(m,x)).light_curve(m)-1
def summ(tic,kind):
    o=R[tic,kind]; c=o['ch']; k,b=c[:,0],c[:,1]; ar=4.2065*(o['P0']**2*np.exp(c[:,2]))**(1/3.)
    inc=np.degrees(np.arccos(b/ar)); T14=o['P0']/np.pi*np.arcsin(np.sqrt(np.clip((1+k)**2-b*b,0,None))/ar/np.sin(np.radians(inc)))*24
    dep=np.array([-curve(k[i],b[i],ar[i],o['P0'],np.zeros(1))[0] for i in range(0,len(k),8)])*1e6
    rho=1.408*np.exp(c[:,2]); return dict(k=k,b=b,ar=ar,inc=inc,dur=T14,depth=dep,dens=rho)
H=[l for l in open('/root/w/html/params_planet.txt') if l.startswith('target|')][0].strip().split('|'); rows=[]; tab=[]
star={t:{k:float(v) for k,v in json.load(open(f'/root/w/cat/t{t}.json'))['stellar_parameters'][1].items() if k in('teff','teff_e','srad','srad_e','mass','mass_e','dist') } for t in d.index}
for tic in d.index:
    A,B=summ(tic,'ffi'),summ(tic,'tglc'); v={}
    for q in A:
        a,b=np.median(A[q]),np.median(B[q]); v[q]=((a+b)/2,np.sqrt((A[q].std()**2+B[q].std()**2)/2+((a-b)/2)**2))
    o,g=R[tic,'ffi'],R[tic,'tglc']; P,eP=np.median(o['P0']+o['ch'][:,4]),(o['ch'][:,4]).std(); Tc,eT=np.median(o['Tc']+o['ch'][:,3]),o['ch'][:,3].std()
    Tg=np.median(g['Tc']+g['ch'][:,3]); n=round((Tc-Tg)/P); miss=Tc-n*P-Tg; sig=miss/np.hypot(g['ch'][:,3].std(),np.hypot(eT,n*eP)); eT2=max(eT,abs(miss)/2)
    s=star[tic]; rad=v['k'][0]*s['srad']*RE; er=rad*np.hypot(v['k'][1]/v['k'][0],s['srad_e']/s['srad'])
    sma=(s['mass']*(P/365.25)**2)**(1/3); es=sma*s['mass_e']/s['mass']/3; L=(s['teff']/5772)**4*s['srad']**2; ins=L/sma**2; ei=ins*np.sqrt((4*s['teff_e']/s['teff'])**2+(2*s['srad_e']/s['srad'])**2+(2*es/sma)**2); teq=278.5*ins**.25; et=teq*ei/ins/4
    note={272751709:'TESS FFI S14-84, repeats in S56+; giant planet candidate, M dwarf; no RV or imaging yet',237217148:'TESS FFI S14-86, repeats in S56+; giant planet candidate, M dwarf; no RV or imaging yet',367855461:'TESS FFI S14-86, repeats in S56+; M dwarf host looks over-luminous, maybe binary; no RV yet'}[tic]; assert len(note)<=120
    f=dict.fromkeys(H,''); f.update(target=f'TIC{tic}.01',flag='newctoi',disp='PC',discovery='TESS',period=f'{P:.6f}',period_unc=f'{eP:.6f}',epoch=f'{2457000+Tc:.5f}',epoch_unc=f'{eT2:.5f}',depth=f"{v['depth'][0]:.0f}",depth_unc=f"{v['depth'][1]:.0f}",duration=f"{v['dur'][0]:.3f}",duration_unc=f"{v['dur'][1]:.3f}",inc=f"{v['inc'][0]:.2f}",inc_unc=f"{v['inc'][1]:.2f}",imp=f"{v['b'][0]:.2f}",imp_unc=f"{v['b'][1]:.2f}",r_planet=f"{v['k'][0]:.4f}",r_planet_err=f"{v['k'][1]:.4f}",ar_star=f"{v['ar'][0]:.2f}",ar_star_err=f"{v['ar'][1]:.2f}",radius=f'{rad:.2f}',radius_unc=f'{er:.2f}',temp=f'{teq:.0f}',temp_unc=f'{et:.0f}',insol=f'{ins:.1f}',insol_unc=f'{ei:.1f}',dens=f"{v['dens'][0]:.2f}",dens_unc=f"{v['dens'][1]:.2f}",sma=f'{sma:.4f}',sma_unc=f'{es:.4f}',tag='FILL_IN_TAG',prop_period='0',paper='FILL_IN_PAPER_URL',notes=note)
    rows.append('|'.join(f[h] for h in H)); tab.append(dict(TIC=tic,P=P,eP=eP,Tc=Tc,eT=eT2,ephem_miss_min=miss*1440,miss_sig=sig,depth_pct=v['depth'][0]/1e4,edepth=v['depth'][1]/1e4,k_ffi=np.median(A['k']),k_tglc=np.median(B['k']),R_RE=rad,eR=er,R_RJ=rad/11.209,dur=v['dur'][0],ins=ins,teq=teq))
    # figure
    fig,ax=plt.subplots(1,3,figsize=(12,3.9),sharey=True,gridspec_kw=dict(width_ratios=[1.25,1,1]),constrained_layout=True)
    def fold(o,sel=None):
        x=(o['t']-Tc+P/2)%P-P/2; k=np.ones(len(x),bool) if sel is None else sel; bw=.25/24; j=np.floor(x[k]/bw).astype(int); u,i,c=np.unique(j,return_inverse=True,return_counts=True); w=o['e'][k]**-2; W=np.bincount(i,w); g=c>8
        return 24*(np.bincount(i,w*x[k])/W)[g],100*(np.bincount(i,w*(o['y'][k]-o['best'][5]))/W)[g],100*(W**-.5)[g]
    xs=np.linspace(-.17,.17,400)
    for a,(ttl,ser) in zip(ax,((('All TESS data, two separate reductions'),[('ffi',None,C1,'o','Pixel photometry (S14 to S%d)'%o['s'].max()),('tglc',None,C2,'s','TGLC light curves (S14 to S%d)'%g['s'].max())]),('Discovery and later sectors',[('ffi',o['s']<56,C1,'o','Sectors 14 to 55'),('ffi',o['s']>55,C2,'s','Sectors 56 and later, not used in the search')]),('Odd and even transits',[('ffi',np.round((o['t']-Tc)/P)%2==1,C1,'o','Odd'),('ffi',np.round((o['t']-Tc)/P)%2==0,C2,'s','Even')]))):
        for q,(kd,sel,col,mk,lb) in enumerate(ser):
            x,y,e=fold(R[tic,kd],sel); a.errorbar(x+(q-.5)*.05,y,e,fmt=mk,ms=4.5,color=col,mec='#ffffff',mew=.6,elinewidth=1,label=lb,zorder=3-q*.1)
        ar=v['ar'][0]; a.plot(xs*24,100*curve(v['k'][0],v['b'][0],ar,P,xs,.0208),color=MUT,lw=1.6,zorder=2,label='Model from the averaged parameters'); a.set_title(ttl,loc='left',fontsize=10,color=INK); a.grid(axis='y',color=GRID,lw=.7); a.set_axisbelow(True); a.set_xlim(-4,4); a.set_xlabel('Hours from mid-transit'); a.legend(frameon=False,fontsize=7.5,loc='upper center',bbox_to_anchor=(.5,-.17),ncol=1); a.tick_params(length=0)
    ax[0].set_ylabel('Brightness change (%)'); fig.suptitle(f'TIC {tic}: P = {P:.5f} d, depth {v["depth"][0]/1e4:.2f} ± {v["depth"][1]/1e4:.2f} %, radius {rad:.1f} ± {er:.1f} Earth radii (planet candidate, not confirmed)',x=.01,ha='left',fontsize=11,color=INK)
    fig.savefig(OUT+f'TIC{tic}_transit.png',dpi=150); plt.close(fig)
open(OUT+'params_planet_20261224_001.txt','w').write('|'.join(H)+'\n'+'\n'.join(rows)+'\n'); T=pd.DataFrame(tab); T.to_csv('final3.csv',index=False); print(T.round(5).T.to_string()); print('\n'.join(rows))
