
import numpy as np, scipy.sparse as sp, pandas as pd, time, ot, warnings
from scipy.sparse.csgraph import dijkstra, minimum_spanning_tree, connected_components, breadth_first_order
from scipy.spatial import cKDTree
from scipy.stats import rankdata, spearmanr, gaussian_kde
from multiprocessing import get_context
warnings.filterwarnings('ignore')
GRID=(.3,.25,.2,.15,.1,.075,.05)
def arc(t): return .5*(t*np.sqrt(1+t*t)+np.arcsinh(t))
_tt=np.linspace(1.5*np.pi,4.5*np.pi,20000);_ss=arc(_tt)
def cassini():
    a,b=1.,1.02;ph=np.linspace(0,2*np.pi,40001);r=np.sqrt(a*a*np.cos(2*ph)+np.sqrt(b**4-a**4*np.sin(2*ph)**2));X=np.c_[r*np.cos(ph),r*np.sin(ph)];s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(X,axis=0),axis=1))];return X,s
_cx,_cs=cassini()
def make(nm,n,sig,seed):            # returns noisy points and a function giving the true distance on the shape
    g=np.random.default_rng(seed);z=lambda X:X+sig*g.standard_normal(X.shape)
    if nm in('swiss','spiral','swiss50'):
        s=g.uniform(_ss[0],_ss[-1],n);t=np.interp(s,_ss,_tt);C=np.c_[t*np.cos(t),t*np.sin(t)]
        if nm=='spiral': return z(C),lambda a,b:np.abs(s[a]-s[b])
        h=g.uniform(0,21,n);X=np.c_[C,h]
        if nm=='swiss50': Q=np.linalg.qr(g.standard_normal((50,50)))[0][:3];X=X@Q
        return z(X),lambda a,b:np.hypot(s[a]-s[b],h[a]-h[b])
    if nm=='scurve':
        t=g.uniform(-1.5*np.pi,1.5*np.pi,n);h=g.uniform(0,2,n);return z(np.c_[np.sin(t),h,np.sign(t)*(np.cos(t)-1)]),lambda a,b:np.hypot(t[a]-t[b],h[a]-h[b])
    if nm=='cassini':
        L=_cs[-1];s=g.uniform(0,L,n);X=np.c_[np.interp(s,_cs,_cx[:,0]),np.interp(s,_cs,_cx[:,1])]
        def d(a,b): q=np.abs(s[a]-s[b]);return np.minimum(q,L-q)
        return z(X),d
    c=np.arange(n)%2
    if nm=='moons':
        t=g.uniform(0,np.pi,n);X=np.where(c[:,None]==0,np.c_[np.cos(t),np.sin(t)],np.c_[1-np.cos(t),.5-np.sin(t)]);f=lambda a,b:np.where(c[a]==c[b],np.abs(t[a]-t[b]),np.inf)
    else:
        t=g.uniform(0,2*np.pi,n);r=np.where(c==0,1.,.5);X=np.c_[r*np.cos(t),r*np.sin(t)]
        def f(a,b): q=np.abs(t[a]-t[b]);return np.where(c[a]==c[b],r[a]*np.minimum(q,2*np.pi-q),np.inf)
    return z(X),f
def knn(X,k):
    D,I=cKDTree(X).query(X,k+1);return D[:,1:],I[:,1:]
def sym(I,n): A=sp.csr_matrix((np.ones(I.size,np.float32),(np.repeat(np.arange(n),I.shape[1]),I.ravel())),shape=(n,n));A=((A+A.T)>0).astype(np.float32).tocsr();return A
def directed(I,n,F=None):
    r=np.repeat(np.arange(n),I.shape[1]);c=I.ravel()
    if F is not None: r=np.r_[r,F[:,0],F[:,1]];c=np.r_[c,F[:,1],F[:,0]]
    A=sp.csr_matrix((np.ones(len(r),np.float32),(r,c)),shape=(n,n));A.data[:]=1;return A
def casc(A,S,th,I):
    n=A.shape[0];X=np.zeros((n,len(S)),np.float32);T=np.full((n,len(S)),np.inf);need=np.maximum(1,np.asarray(A.sum(1)).ravel()*th-1e-6)[:,None]
    for j,s in enumerate(S): X[I[s],j]=1;X[s,j]=1;T[I[s],j]=1;T[s,j]=0
    for t in range(2,6000):
        N=(A@X>=need)&(X==0)
        if not N.any(): break
        X[N]=1;T[N]=t
    return T
def und(A): C=sp.triu(((A+A.T)>0).astype(np.int8),1).tocoo();return np.c_[C.row,C.col]
def gap(T,E):
    with np.errstate(invalid='ignore'): d=np.abs(T[E[:,0]]-T[E[:,1]])
    return np.where(np.isfinite(d),d,0).max(1)
def strict(A,S,I):                  # largest strict threshold that still reaches 95% of the points
    for th in GRID:
        T=casc(A,S,th,I);c=np.isfinite(T).mean()
        if c>=.95: break
    return T,th,c
def jacc(B,E): d=np.asarray(B.sum(1)).ravel();o=np.concatenate([np.asarray(B[e[:,0]].multiply(B[e[:,1]]).sum(1)).ravel() for e in np.array_split(E,max(1,len(E)//20000))]);return o/(d[E[:,0]]+d[E[:,1]]-o)
def _orc(e):
    i,j=e;a=_N[i];b=_N[j];a=a[a!=j];b=b[b!=i]
    if not len(a) or not len(b): return 0.
    H=_H[np.ix_(a,b)].astype(float);return 1-ot.emd2(np.full(len(a),1/len(a)),np.full(len(b),1/len(b)),H)
def orc(B,E,procs=4):               # Ollivier-Ricci curvature on hop distances; hops between neighbours of a linked pair are at most 3
    global _N,_H
    n=B.shape[0];_N=[B.indices[B.indptr[i]:B.indptr[i+1]] for i in range(n)];H=np.full((n,n),3,np.int8);H[((B@B)>0).toarray()]=2;H[B.toarray()>0]=1;np.fill_diagonal(H,0);_H=H
    if procs==1: return np.array([_orc(e) for e in E])
    with get_context('fork').Pool(procs) as p: return np.array(p.map(_orc,E,chunksize=400))
def wgraph(E,w,n): return sp.csr_matrix((np.r_[w,w],(np.r_[E[:,0],E[:,1]],np.r_[E[:,1],E[:,0]])),shape=(n,n))
def mst2(E,w,n):
    W=wgraph(E,w,n);m1=minimum_spanning_tree(W).tocoo();key=lambda a,b:np.minimum(a,b)*n+np.maximum(a,b);k=np.isin(key(E[:,0],E[:,1]),key(m1.row,m1.col));W2=wgraph(E[~k],w[~k],n);m2=minimum_spanning_tree(W2);M=m1.tocsr()+m2;M=M+M.T;u=np.unique(E[:,0]);D=dijkstra(M,indices=u,directed=False);return np.minimum(D[np.searchsorted(u,E[:,0]),E[:,1]],1e9)
def between(B,E,g,m=100):           # sampled shortest-path-tree edge betweenness
    n=B.shape[0];cnt={};C=np.zeros(len(E));key=E[:,0]*n+E[:,1];o=np.argsort(key);ks=key[o]
    for s in g.choice(n,min(m,n),replace=False):
        order,pred=breadth_first_order(B,s,directed=False);w=np.ones(n)
        for v in order[:0:-1]: w[pred[v]]+=w[v]
        v=order[1:];p=pred[v];q=np.searchsorted(ks,np.minimum(v,p)*n+np.maximum(v,p));C[o[q]]+=w[v]
    return C
def auc(s,y): r=rankdata(s);p=y.sum();q=len(y)-p;return (r[y].sum()-p*(p+1)/2)/(p*q)
def cutat(s,y,loss=.01):            # remove the most suspicious links, losing at most this share of real ones
    c=np.sort(s[~y])[::-1][int(loss*(~y).sum())];return s>c
def med_spear(D,T): return float(np.mean([spearmanr(np.where(np.isfinite(D[:,j]),D[:,j],1e9),T[:,j])[0] for j in range(T.shape[1])]))
