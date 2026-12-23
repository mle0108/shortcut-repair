"""Natural shortcuts between rotated views of the scikit-learn dahlia photo (Section: natural shortcuts from near-symmetry)."""
import numpy as np, scipy.sparse as sp, pandas as pd
import bm_lib as bl
from sklearn.datasets import load_sample_image
from sklearn.neighbors import NearestNeighbors
from scipy.sparse.csgraph import dijkstra, connected_components
from scipy.stats import spearmanr
from PIL import Image
g=Image.fromarray(load_sample_image('flower.jpg')).convert('L'); cx,cy=307,222
GRID=[.3,.25,.2,.15,.1,.075,.05]
def view(a,rng,R=150,s=40):
    dx,dy=rng.normal(0,3,2)
    w=g.crop((int(cx+dx-R),int(cy+dy-R),int(cx+dx+R),int(cy+dy+R))).rotate(a,resample=Image.BILINEAR)
    m=int(R*(1-1/np.sqrt(2)))+2; w=w.crop((m,m,2*R-m,2*R-m)).resize((s,s),Image.BILINEAR)
    return np.asarray(w,float).ravel()/255
def georho(X,E,keep,ang,S):
    n=len(X); e=E[keep]; w=np.linalg.norm(X[e[:,0]]-X[e[:,1]],axis=1)
    W=sp.coo_matrix((w,(e[:,0],e[:,1])),shape=(n,n)).tocsr(); W=W.maximum(W.T); Dg=dijkstra(W,indices=S); r=[]
    for j,s_ in enumerate(S):
        t=np.abs(ang-ang[s_]); t=np.minimum(t,360-t); ok=np.isfinite(Dg[j]); r.append(spearmanr(Dg[j][ok],t[ok])[0] if ok.mean()>.5 else 0)
    return float(np.mean(r))
def one(seed,sig,even,k=20,N=2000,budget=.01):
    rng=np.random.default_rng(seed)
    ang=(np.arange(N)*360/N+rng.uniform(0,360/N,N))%360 if even else rng.uniform(0,360,N)
    X=np.array([view(a,rng) for a in ang]); X+=rng.normal(0,sig,X.shape)
    I=NearestNeighbors(n_neighbors=k+1).fit(X).kneighbors(X)[1]; I=np.array([r[r!=i][:k] for i,r in enumerate(I)])
    A=bl.directed(I,N); E=bl.und(A); B=((A+A.T)>0).astype(np.float32).tocsr()
    d=np.abs(ang[E[:,0]]-ang[E[:,1]]); d=np.minimum(d,360-d); spur=d>20
    S=rng.choice(N,10,replace=False); Sv=rng.choice(N,20,replace=False)
    th=next((t for t in GRID if np.isfinite(bl.casc(A,S,t,I)).mean()>=.95),GRID[-1])
    gp=bl.gap(bl.casc(A,S,th,I),E); J=bl.jacc(B,E); m=int(budget*len(E))
    cuts={'none':np.zeros(len(E),bool),'ours':np.isin(np.arange(len(E)),np.argsort(-gp)[:m]),'jaccard':np.isin(np.arange(len(E)),np.argsort(J)[:m]),'key':spur}
    out=[]
    for nm,c in cuts.items():
        kk=~c; nc=connected_components(sp.coo_matrix((np.ones(kk.sum()),(E[kk,0],E[kk,1])),shape=(N,N)),directed=False)[0]
        out.append(dict(seed=seed,sig=sig,even=even,th=th,spur_frac=spur.mean(),method=nm,found=c[spur].mean(),lost=c[~spur].mean(),geo=georho(X,E,kk,ang,Sv),comps=nc))
    return out
if __name__=='__main__':
    rows=[r for even in (True,False) for sig in (.02,.05) for seed in range(5) for r in one(100+seed,sig,even)]
    pd.DataFrame(rows).to_csv('natural_dahlia_even.csv',index=False)
