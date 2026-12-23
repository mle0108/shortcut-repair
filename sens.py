import sys, os, pickle, time, numpy as np, traceback
import explib as ex, bm_lib as bl, rerun as rr
from sklearn.neighbors import NearestNeighbors
OUT='.cache/sens/'; os.makedirs(OUT,exist_ok=True)
GRID=list(bl.GRID)
def sub(D,seed,K,ns):
    rng=np.random.default_rng(seed); N=len(D['Z']); ix=np.sort(rng.choice(N,int(.9*N),replace=False)); S=rng.choice(np.where(D['src'][ix])[0],ns,replace=False)
    Z=D['Z'][ix]; I=NearestNeighbors(n_neighbors=K+1).fit(Z).kneighbors(Z)[1]; I=np.array([r[r!=i][:K] for i,r in enumerate(I)]); return rng,ix,Z,S,I
def build(D,seed,q,K,ns):
    rng,ix,Z,S,I=sub(D,seed,K,ns); n=len(ix); F=None
    if q:
        pa=rng.choice(np.where(D['src'][ix])[0]); pb=rng.choice(np.where(D['far'][ix])[0]); a_=np.argsort(((Z-Z[pa])**2).sum(1))[:q]; b_=np.argsort(((Z-Z[pb])**2).sum(1))[:q]
        p,r=np.meshgrid(a_,b_); F=np.c_[p.ravel(),r.ravel()]; F=F[F[:,0]!=F[:,1]]
    A=bl.directed(I,n,F); E=bl.und(A); B=((A+A.T)>0).astype(np.float32).tocsr()
    key=lambda e:np.minimum(e[:,0],e[:,1])*n+np.maximum(e[:,0],e[:,1]); kn=np.c_[np.repeat(np.arange(n),K),I.ravel()]
    spur=np.isin(key(E),key(F))&~np.isin(key(E),key(kn)) if q else np.zeros(len(E),bool)
    return dict(ix=ix,Z=Z,S=S,I=I,A=A,E=E,B=B,spur=spur,q=q,n=n)
def gaps(G,th): return bl.gap(bl.casc(G['A'],G['S'],th,G['I']),G['E'])
def run(nm,s0=9000,reps=5,R=5):
    out=f'{OUT}{nm}.pkl'
    if os.path.exists(out): return
    D=ex.load(nm); th0=pickle.load(open(f'.cache/rerun/{nm}.pkl','rb'))['th']; i0=GRID.index(th0)
    q0=max(2,int(np.floor(.6*60*th0/(1-th0))))
    sets=[('base',th0,60,10,99)]
    if i0>0: sets.append(('theta up',GRID[i0-1],60,10,99))
    if i0<len(GRID)-1: sets.append(('theta down',GRID[i0+1],60,10,99))
    sets+= [('k=30',th0,30,10,99),('k=90',th0,90,10,99),('5 sources',th0,60,5,99),('20 sources',th0,60,20,99),('p=98',th0,60,10,98),('p=99.5',th0,60,10,99.5)]
    rows=[]
    for name,th,K,ns,p in sets:
        q=max(2,int(np.floor(.6*K*th0/(1-th0)))) if K!=60 else q0
        lam=float(np.mean([np.percentile(gaps(build(D,s0+100+r,0,K,ns),th),p) for r in range(R)]))
        for rep in range(reps):
            G=build(D,s0+1000+rep,q,K,ns); g=gaps(G,th); cut=g>lam; sp=G['spur']
            i_none,_=rr.iso(G,np.zeros(len(G['E']),bool),D); i_rep,_=rr.iso(G,cut,D)
            rows.append(dict(data=nm,setting=name,th=th,K=K,ns=ns,p=p,q=q,qstar=K*th/(1-th),rep=rep,iso_none=i_none,iso_rep=i_rep,found=cut[sp].mean(),lost=cut[~sp].mean()))
        print(nm,name,flush=True)
    pickle.dump(rows,open(out,'wb'))
if __name__=='__main__':
    from multiprocessing import get_context
    def go(nm):
        try: run(nm)
        except Exception: print('FAIL',nm,traceback.format_exc(),flush=True)
    with get_context('fork').Pool(3) as P: list(P.imap_unordered(go,['pancreas','weather','dentate']))
    print('ALL DONE',flush=True)
