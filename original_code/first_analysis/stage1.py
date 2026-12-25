import sys; from vet import *; from sel import results
def f(a):
    b,g=a; fn=f'vetout/s1_{b:03d}.parquet'; D=load(b); o=[]
    for q in g.itertuples():
        for k in range(3):
            z,sn,P,t0,du,nt,mf=[getattr(q,x+str(k),np.nan) for x in('Z','snr','P','t0','dur','nt','maxf')]
            if not(z>8 and sn>8.5 and nt>=3 and mf<.75): continue
            if k and any(abs(getattr(q,f'P{j}')/P/h-1)<.004 for j in range(k) for h in(1,2,.5,3,1/3,1.5,2/3)): continue
            try: v,(x,y,e,n,ph)=lcvet(D[q.i],P,t0,du)
            except Exception as ex: continue
            pb=np.floor(ph*24).astype(int); w=e**-2; out=np.abs(x)>v['T14']*.6; c=np.bincount(pb[out],w[out],24); m=np.bincount(pb[out],(w*y)[out],24)/np.maximum(c,1e-9); v['oos']=np.std(m[c>0])
            v['persec']=json.dumps([[int(a[0]),float(a[1]),float(a[2])] for a in v['persec']]); o.append(dict(i=q.i,k=k,P=P,t0=t0+v['dt'],Z=z,**v))
    pd.DataFrame(o).to_parquet(fn); return b
if __name__=='__main__':
    r=results(); r=r[(r[['Z0','Z1','Z2']].max(axis=1)>8)]; r['b']=r.i//1000
    done=[b for b in range(110) if os.path.exists(f'out/r{b:03d}_0.parquet') and os.path.exists(f'out/r{b:03d}_1.parquet') and not os.path.exists(f'vetout/s1_{b:03d}.parquet')]
    with ProcessPoolExecutor(int(sys.argv[1])) as ex: print(list(ex.map(f,[(b,r[r.b==b]) for b in done])))
