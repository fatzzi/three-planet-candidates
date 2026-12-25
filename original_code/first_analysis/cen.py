from ph import *
def one(tic):
    r=d.loc[tic]; o=pickle.load(open(f'ph_{tic}.pkl','rb')); P=r.period_d;t0=r.T0_BJD_minus_2457000; T=r.T14_h/24
    G=nb[nb.TIC==tic]; gx=((G.ra-r.ra)*np.cos(np.radians(r.dec))*3600).values; gy=((G.dec-r.dec)*3600).values; me=(G.source_id==r.Gaia_DR3).values; gx=gx-gx[me]; gy=gy-gy[me]; gT=G['T'].values
    sh=[('old',o.get('old')),('new',o.get('new'))]; rows=[]; prof=[]
    for f in sorted(glob.glob(f'px/{tic}_*.npz')):
        s=int(f.split('_')[-1][:-4]); v=o.get('new' if s>55 else 'old')
        try: z=load(tic,s)
        except Exception: continue
        t=z['t']; dt=v['dt_h']/24; n=np.round((t-t0-dt)/P); x=t-t0-dt-n*P; H=min(max(2.5*T,.2),P*.45); I=[];V=[]
        for m in np.unique(n[np.abs(x)<H]):
            j=(np.abs(x)<H)&(n==m); a=x[j]; B=z['A'][:,:,j]; i=np.abs(a)<T*.33; u=np.abs(a)>T*.62
            if i.sum()<3 or (u&(a<0)).sum()<6 or (u&(a>0)).sum()<6: continue
            M=np.c_[np.ones(u.sum()),a[u]]; q=np.linalg.pinv(M); c=np.einsum('kt,yxt->kyx',q,B[:,:,u]); mod=c[0][:,:,None]+c[1][:,:,None]*a; R=mod-B; e=1.4826*np.median(np.abs(R[:,:,u]-np.median(R[:,:,u],2)[:,:,None]),2)
            I.append(R[:,:,i].mean(2)); V.append(e**2/i.sum()*1.2)
        if not I: continue
        I=np.array(I);V=np.array(V); w=1/np.median(V.reshape(len(V),-1),1); g=w<np.inf
        # drop scattered-light transits
        bg=np.array([1.4826*np.median(np.abs(q-np.median(q))) for q in I]); g=bg<3*np.median(bg)
        D=np.average(I[g],0,weights=w[g]); E=np.sqrt((w[g][:,None,None]**2*V[g]).sum(0))/w[g].sum(); E=np.maximum(E,np.median(E)); far=np.hypot(xx-z['x'],yy-z['y'])>4; E*=max(1,1.4826*np.median(np.abs((D/E)[far]-np.median((D/E)[far]))))
        Bk=np.stack([np.ones(169),xx.ravel()/6-1,yy.ravel()/6-1],1)
        rows.append((s,z,D,E,Bk))
    Ji=[np.linalg.inv(q[1]['J']) for q in rows]
    def chi(ox,oy,full=False):
        c2=0; am=[]
        for (s,z,D,E,Bk) in rows:
            p=z['J']@[ox,oy]; M=np.c_[psf(z['x']+p[0],z['y']+p[1],z['sg']).ravel(),Bk]/E.ravel()[:,None]; y=(D/E).ravel(); C=np.linalg.pinv(M.T@M); c=C@(M.T@y); c2+=((y-M@c)**2).sum(); am.append((c[0],C[0,0]**.5,z['F']))
        return (c2,am) if full else c2
    g=np.arange(-60,61,6.); S=np.array([[chi(a,b) for a in g] for b in g]); i=np.unravel_index(S.argmin(),S.shape)
    from scipy.optimize import minimize
    m=min((minimize(lambda p:chi(*p),q,method='Nelder-Mead',options=dict(xatol=.02,fatol=.01,initial_simplex=[q,(q[0]+5,q[1]),(q[0],q[1]+5)])) for q in((0,0),(g[i[1]],g[i[0]]))),key=lambda m:m.fun); bx,by=m.x; h=1.5
    Hh=np.array([[chi(bx+h,by)+chi(bx-h,by)-2*m.fun,(chi(bx+h,by+h)-chi(bx+h,by-h)-chi(bx-h,by+h)+chi(bx-h,by-h))/4],[0,chi(bx,by+h)+chi(bx,by-h)-2*m.fun]])/h**2; Hh[1,0]=Hh[0,1]; C=np.linalg.inv(Hh/2); dof=len(rows)*169-4*len(rows)-2; rc=max(1,m.fun/dof)
    # per sector position scatter
    ps=[]
    al=rows
    for q in al:
        rows=[q]; mm=minimize(lambda p:chi(*p),(bx,by),method='Nelder-Mead',options=dict(xatol=.05,fatol=.05,initial_simplex=[(bx,by),(bx+5,by),(bx,by+5)])); ps.append((q[0],*np.round(mm.x,1)))
    rows=al; c0,am=chi(0,0,True); am=np.array(am); dep=(am[:,0]/am[:,2]); de=am[:,1]/am[:,2]; w=de**-2; depth=(w*dep).sum()/w.sum(); 
    H=[]
    for k in range(len(gx)):
        if gT[k]<21 and np.hypot(gx[k],gy[k])<60:
            need=depth*10**(.4*(gT[k]-gT[me][0])); 
            H.append((round(float((chi(gx[k],gy[k])-m.fun)/rc),1),round(float(np.hypot(gx[k],gy[k])),1),round(float(gT[k]),1),round(float(need*100)),bool(me[k])))
    H.sort(); return dict(tic=tic,off=(bx,by),err=(C[0,0]**.5*rc**.5,C[1,1]**.5*rc**.5),dchi_target=(c0-m.fun)/rc,rc=rc,depth_on=depth,ps=ps,H=H,sn=(chi(200,200)-m.fun)**.5,rows=[(q[0],q[2],q[3],q[1]['x'],q[1]['y'],q[1]['sg']) for q in rows])
if __name__=='__main__':
    with PP(4) as x:
        for o in x.map(one,d.index):
            pickle.dump(o,open(f'cen_{o["tic"]}.pkl','wb')); p=np.array([q[1:] for q in o['ps']]); n=len(p)
            print(f"{o['tic']} offset E {o['off'][0]:+.1f}±{o['err'][0]:.1f} N {o['off'][1]:+.1f}±{o['err'][1]:.1f}\" | sector medians {np.median(p,0).round(1)} ± {(1.4826*np.median(np.abs(p-np.median(p,0)),0)/n**.5).round(1)} n={n} | dchi2 target {o['dchi_target']:.1f} rc {o['rc']:.2f} depth {100*o['depth_on']:.2f}% S/N {o['sn']:.0f} | hosts (dchi2,sep,T,need%): {o['H'][:4]}",flush=True)
