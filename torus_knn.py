"""Radius versus k-nearest-neighbour graphs on the flat torus with one planted bridge (Section 6.1)."""
import numpy as np, scipy.sparse as sp, pandas as pd
from sklearn.neighbors import NearestNeighbors
from scipy.stats import spearmanr
import bm_lib as bl
def tdist(a,b):
    d=np.abs(a-b); d=np.minimum(d,1-d); return np.sqrt((d**2).sum(-1))
def emb(X): return np.c_[np.cos(2*np.pi*X),np.sin(2*np.pi*X)]
def run(seed,kind,n=8000,k=60,th=.25,frac=.6):
    rng=np.random.default_rng(seed); X=rng.uniform(0,1,(n,2)); Y=emb(X)
    if kind=='knn':
        I=NearestNeighbors(n_neighbors=k+1).fit(Y).kneighbors(Y)[1]; I=np.array([r[r!=i][:k] for i,r in enumerate(I)])
    else:
        r=np.sqrt(k/(n*np.pi)); nb=NearestNeighbors(radius=2*np.sin(np.pi*r)).fit(Y).radius_neighbors(Y,return_distance=False)
        L=max(len(x) for x in nb); lists=[x[x!=i] for i,x in enumerate(nb)]
    S=rng.choice(n,10,replace=False); q=int(np.floor(frac*k*th/(1-th)))
    P=np.argsort(tdist(X,np.array([.5,.65])))[:q]; Q=np.argsort(tdist(X,np.array([.5,.15])))[:q]
    F=np.array([(a,b) for a in P for b in Q])
    if kind=='knn': A=bl.directed(I,n,F)
    else:
        rows=np.concatenate([np.full(len(l),i) for i,l in enumerate(lists)]); cols=np.concatenate(lists)
        rows=np.r_[rows,F[:,0],F[:,1]]; cols=np.r_[cols,F[:,1],F[:,0]]
        A=sp.csr_matrix((np.ones(len(rows),np.float32),(rows,cols)),shape=(n,n)); A.data[:]=1
        I=np.array([np.r_[l,np.full(L-len(l),l[0])][:L] for l in lists])
    E=bl.und(A); key=lambda e:np.minimum(e[:,0],e[:,1])*n+np.maximum(e[:,0],e[:,1]); spur=np.isin(key(E),key(F))
    if kind=='knn': spur&=~np.isin(key(E),key(np.c_[np.repeat(np.arange(n),k),I.ravel()]))
    T=bl.casc(A,S,th,I); g=bl.gap(T,E)
    rho=np.mean([spearmanr(T[np.isfinite(T[:,j]),j],tdist(X[np.isfinite(T[:,j])],X[S[j]]))[0] for j in range(len(S))])
    return dict(seed=seed,kind=kind,deg=np.asarray(((A+A.T)>0).sum(1)).ravel().mean(),rho_time_dist=rho,true_gap_max=g[~spur].max(),spur_gap_min=g[spur].min())
if __name__=='__main__':
    pd.DataFrame([run(s,kd) for s in range(5) for kd in ('radius','knn')]).to_csv('torus_knn_check.csv',index=False)
