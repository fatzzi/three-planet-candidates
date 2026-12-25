import sys; from vet import *; from pick import picks; import pickle
def f(q):
    fn=f'vetout/s2_{q["i"]}_{q["k"]}.pkl'
    if os.path.exists(fn): return pickle.load(open(fn,'rb'))
    try:
        G=gaia(q['ra'],q['dec'],220); p=pd.read_parquet('point.parquet',filters=[('i','==',q['i'])]); secs=sorted(p.sec.tolist())
        secs=secs[:2]+secs[2:][::max(1,len(secs[2:])//5)]
        R=diffim(q['ra'],q['dec'],q['P'],q['t0'],q['T14'],secs,G,5); V=vsx(q['ra'],q['dec'])
        o=dict(q=q,G=G,R=R,V=V); 
        w=[(a['dE'],a['dN'],a['eoff'],a['off'],a['s'],a['sn']) for a in R if a['cor']>.8 and a['sn']>3 and abs(a['dE'])<100]
        if w:
            w=np.array(w); we=1/(w[:,2]**2+.12**2); E,N=(w[:,0]*we).sum()/we.sum(),(w[:,1]*we).sum()/we.sum(); o['cen']=(E,N,21*max(we.sum()**-.5,.12*1.0/np.sqrt(len(w))))
            gE=(G.ra-q['ra'])*3600*np.cos(np.radians(q['dec'])); gN=(G.dec-q['dec'])*3600; dF=q['even']*10**(-.4*G['T'][0]); 
            cc=G.assign(r=np.hypot(gE-E,gN-N)); cc=cc[(cc.r<max(3*o['cen'][2],10))&(cc.index>0)&(10**(-.4*cc['T'])>dF)]; o['others']=[(round(a.sep,1),round(a.r,1),round(a.T,1)) for a in cc.itertuples()]
        pickle.dump(o,open(fn,'wb')); return o
    except Exception as e: print('ERR',q['i'],repr(e)); return None
def show(o):
    q=o['q'];g=o['G'].iloc[0]; c=o.get('cen'); MG=g.phot_g_mean_mag+5*np.log10(max(g.parallax,.1)/100)
    return dict(i=q['i'],ID=q['ID'],T=round(q['Tmag'],2),R=round(q['rad'],2),P=round(q['P'],4),dep=round((q['odd']+q['even'])/2,4),Rc=round(q['Rc'],2),f=round(q['T12f'],2),sr=round(q['sr'],1),oe=round(q['oesig'],1),s5=round(q['s5s'],1),nt=q['nt'],cen=None if c is None else round(np.hypot(c[0],c[1]),1),ecen=None if c is None else round(c[2],1),oth=str(o.get('others')),ruwe=round(g.ruwe,2),MG=round(MG,2),bprp=round(g.phot_bp_mean_mag-g.phot_rp_mean_mag,2),nss=g.non_single_star,vsx=str([v[:3] for v in(o['V'] or [])]) if o['V'] is not None else 'fail',known=q['known'][:40])
if __name__=='__main__':
    s,p=picks(True); L=p.to_dict('records')
    with ProcessPoolExecutor(3) as ex: R=[o for o in ex.map(f,L) if o]
    pd.set_option('display.width',400); print(pd.DataFrame(map(show,R)).to_string())
