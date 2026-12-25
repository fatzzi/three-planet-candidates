import asyncio,aiohttp,time,ssl,os,re,sys,numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor
DT=np.dtype([('t','>f8'),('psf','>f4'),('ap','>f4'),('cp','>f4'),('ca','>f4'),('bg','>f4'),('n','>i4'),('q','>i2'),('g','>i2')])
def url(g,s,c,k):
    h=f'{g:021d}'
    return f'https://stpubdata.s3.amazonaws.com/mast/hlsp/tglc/s{s:04d}/cam{c}-ccd{k}/{h[0:4]}/{h[4:8]}/{h[8:12]}/{h[12:16]}/hlsp_tglc_tess_ffi_gaiaid-{g}-s{s:04d}-cam{c}-ccd{k}_tess_v1_llc.fits'
def parse(b):
    i=b.find(b"XTENSION"); n=int(re.search(rb"NAXIS2  = *(\d+)",b[i:i+2880]).group(1))
    w=int(re.search(rb"NAXIS1  = *(\d+)",b[i:i+2880]).group(1))
    if w!=DT.itemsize: raise ValueError('width %d'%w)
    e=re.search(rb"END {77}",b[i:]).end(); j=i+(e+2879)//2880*2880
    d=np.frombuffer(b,DT,n,j)
    ok=(d['q']==0)&(d['g']==0)&np.isfinite(d['t'])&np.isfinite(d['ap'])&np.isfinite(d['psf'])
    d=d[ok]
    if len(d)<200: return None
    t=d['t'].astype(float); cad=np.median(np.diff(t))
    if cad>.015: return t,d['psf'].astype('f4'),d['ap'].astype('f4')
    k=np.floor((t-t[0])/(1/48)).astype(int); c=np.bincount(k); m=c>=max(1,round((1/48)/cad)-1)
    f=lambda x:(np.bincount(k,x)[m]/c[m])
    return f(t),f(d['psf'].astype(float)).astype('f4'),f(d['ap'].astype(float)).astype('f4')
async def run(df):
    sem=asyncio.Semaphore(70); out=[]; miss=[0,0]
    ctx=ssl.create_default_context(cafile=os.path.expanduser('~/.ccr/ca-bundle.crt'))
    async with aiohttp.ClientSession(trust_env=True,connector=aiohttp.TCPConnector(limit=70,ssl=ctx)) as s:
        async def g(i,G,sec,c,k):
            async with sem:
                for a in range(4):
                    try:
                        async with s.get(url(G,sec,c,k),timeout=aiohttp.ClientTimeout(total=60)) as r:
                            if r.status in(403,404): miss[0]+=1; return
                            if r.status==200:
                                p=parse(await r.read())
                                if p: out.append((i,sec,*p))
                                return
                    except ValueError: miss[1]+=1; return
                    except Exception as e: pass
                    await asyncio.sleep(1+a)
                miss[1]+=1
        await asyncio.gather(*[g(*x) for x in zip(df.i.tolist(),df.GAIA.tolist(),df.sec.tolist(),df.cam.tolist(),df.ccd.tolist())])
    return out,miss
def work(b):
    fn=f'lc/b{b:03d}.npz'
    if os.path.exists(fn): return
    p=pd.read_parquet('point.parquet'); df=p[(p.i//1000)==b]; t=time.time()
    out,miss=asyncio.run(run(df)); out.sort(key=lambda x:(x[0],x[2][0]))
    np.savez(fn+'.tmp.npz',i=np.array([o[0] for o in out]),s=np.array([o[1] for o in out]),n=np.array([len(o[2]) for o in out]),
      t=np.concatenate([o[2] for o in out]),psf=np.concatenate([o[3] for o in out]),ap=np.concatenate([o[4] for o in out]))
    os.rename(fn+'.tmp.npz',fn); print(b,len(df),len(out),miss,round(time.time()-t),'s',flush=True)
if __name__=='__main__':
    a,b=int(sys.argv[1]),int(sys.argv[2])
    with ProcessPoolExecutor(3) as ex: list(ex.map(work,range(a,b)))
