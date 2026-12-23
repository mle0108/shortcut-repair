
import sys, os, json, time, pickle, numpy as np, traceback
import explib as ex, bm_lib as bl
from sklearn.neighbors import NearestNeighbors
from multiprocessing import get_context
K=60; TL=.02; GRID=bl.GRID; OUT='.cache/rerun/'; os.makedirs(OUT,exist_ok=True)
def qstar(th): return K*th/(1-th)
def size(fr,th): q=fr*qstar(th); return 0 if fr==0 else max(2,int(np.floor(q)) if fr<1 else int(np.ceil(q)))
def sub(D,seed):
    rng=np.random.default_rng(seed); N=len(D['Z']); ix=np.sort(rng.choice(N,int(.9*N),replace=False)); S=rng.choice(np.where(D['src'][ix])[0],10,replace=False)
    Z=D['Z'][ix]; I=NearestNeighbors(n_neighbors=K+1).fit(Z).kneighbors(Z)[1]; I=np.array([r[r!=i][:K] for i,r in enumerate(I)]); return rng,ix,Z,S,I
def ratio(a,b,m=4):
    ok=np.isfinite(a)&np.isfinite(b)&(a>=m); r=b[ok]/a[ok]; return float(np.quantile(r,.99)/np.median(r)) if len(r)>50 else np.inf
def build(D,seed,frac,th):
    rng,ix,Z,S,I=sub(D,seed); n=len(ix); q=size(frac,th); F=None
    if q:
        pa=rng.choice(np.where(D['src'][ix])[0]); pb=rng.choice(np.where(D['far'][ix])[0]); a_=np.argsort(((Z-Z[pa])**2).sum(1))[:q]; b_=np.argsort(((Z-Z[pb])**2).sum(1))[:q]
        p,r=np.meshgrid(a_,b_); F=np.c_[p.ravel(),r.ravel()]; F=F[F[:,0]!=F[:,1]]
    A=bl.directed(I,n,F); E=bl.und(A); B=((A+A.T)>0).astype(np.float32).tocsr()
    key=lambda e:np.minimum(e[:,0],e[:,1])*n+np.maximum(e[:,0],e[:,1]); kn=np.c_[np.repeat(np.arange(n),K),I.ravel()]
    spur=np.isin(key(E),key(F))&~np.isin(key(E),key(kn)) if q else np.zeros(len(E),bool)
    return dict(ix=ix,Z=Z,S=S,I=I,A=A,E=E,B=B,spur=spur,q=q,n=n)
def pick(D,s0):
    cv=np.zeros(len(GRID))
    for r in range(8):
        _,ix,Z,S,I=sub(D,s0+r); A=bl.directed(I,len(ix)); cv+=[np.isfinite(bl.casc(A,S,t,I)).mean() for t in GRID]
    cv/=8; return next((t for t,c in zip(GRID,cv) if c>=.95),GRID[-1])
def stats(G,th,lam=None,lamJ=None):
    A,E,B,S,I=G['A'],G['E'],G['B'],G['S'],G['I']
    a=bl.casc(A,S,TL,I); b=bl.casc(A,S,th,I); g=bl.gap(b,E); J=bl.jacc(B,E)
    o=dict(g99=float(np.quantile(g,.99)),J01=float(np.quantile(J,.01)),delta=ratio(a,b))
    if lam is not None:
        cut=g>lam; cutJ=J<lamJ
        o['dmove']=ex.q95ratio(a,bl.casc(ex.prune_dir(A,E,cut),S,TL,I)); o['dmoveJ']=ex.q95ratio(a,bl.casc(ex.prune_dir(A,E,cutJ),S,TL,I))
        o.update(cut=cut,cutJ=cutJ)
    return o
def iso(G,cut,D):
    Bk=ex.sym_from(G['E'],~cut,G['n']); Dg=ex.geod(Bk,G['Z']); Y=ex.cmds(Dg); Dt=ex.truth(D,G['ix'],G['ix'][G['S']])
    return ex.colrho(ex.pd_(Y,np.arange(G['n']),G['S']),Dt), ex.colrho(Dg[:,G['S']],Dt)
def run(nm,s0=7000,R=39,NT=10):
    out=f'{OUT}{nm}.pkl'
    if os.path.exists(out): return
    t0=time.time(); D=ex.load(nm); th=pick(D,s0)
    ref=[stats(build(D,s0+100+r,0,th),th) for r in range(R)]
    lam=float(np.mean([x['g99'] for x in ref])); lamJ=float(np.mean([x['J01'] for x in ref]))
    ref2=[]
    for r in range(R):
        x=stats(build(D,s0+100+r,0,th),th,lam,lamJ); x.pop('cut'); x.pop('cutJ'); ref2.append(x)
    lev={k:float(np.sort([x[k] for x in ref2])[-2]) for k in ('dmove','dmoveJ','delta')}
    rows=[]
    for rep in range(NT):
        for fr in (0,.6,1.5):
            G=build(D,s0+1000+rep,fr,th); x=stats(G,th,lam,lamJ); sp=G['spur']
            i0,g0=iso(G,np.zeros(len(G['E']),bool),D); i1,g1=iso(G,x['cut'],D); i2,g2=iso(G,x['cutJ'],D); i3,g3=iso(G,sp,D) if sp.any() else (i0,g0)
            rows.append(dict(data=nm,rep=rep,frac=fr,q=G['q'],qstar=qstar(th),th=th,lam=lam,lamJ=lamJ,iso_none=i0,iso_ours=i1,iso_jacc=i2,iso_key=i3,geo_none=g0,geo_ours=g1,geo_jacc=g2,geo_key=g3,
                 removed=x['cut'].mean(),removedJ=x['cutJ'].mean(),found=x['cut'][sp].mean() if sp.any() else np.nan,lost=x['cut'][~sp].mean(),foundJ=x['cutJ'][sp].mean() if sp.any() else np.nan,lostJ=x['cutJ'][~sp].mean(),
                 dmove=x['dmove'],dmoveJ=x['dmoveJ'],delta=x['delta'],flag=x['dmove']>lev['dmove'],flagJ=x['dmoveJ']>lev['dmoveJ'],flagD=x['delta']>lev['delta']))
    pickle.dump(dict(nm=nm,th=th,lam=lam,lamJ=lamJ,lev=lev,ref=ref2,rows=rows,t=time.time()-t0),open(out,'wb')); print('done',nm,round(time.time()-t0),flush=True)
def go(nm):
    try: run(nm)
    except Exception: print('FAIL',nm,traceback.format_exc(),flush=True)
if __name__=='__main__':
    with get_context('fork').Pool(3) as p: list(p.imap_unordered(go,['pancreas','dentate','weather','wifi2','wifi0']))
    print('ALL DONE',flush=True)
