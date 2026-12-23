
import numpy as np, scipy.sparse as sp, csv, time, pandas as pd
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.stats import spearmanr
from sklearn.neighbors import NearestNeighbors
EXT='.cache/ext/'; K=60; TL=.02; GRID=(.3,.25,.2,.15,.1,.075,.05)
def pcs(X,d):
    X=np.asarray(X,np.float64);X=X-X.mean(0);C=X.T@X;w,V=np.linalg.eigh(C);return X@V[:,::-1][:,:d]
def load(nm):
    b,fl={'wifi2':(2,3),'wifi0':(0,1),'wifi1':(1,1)}[nm];R=[];P=[]
    for i,r in enumerate(csv.reader(open(EXT+'uji.csv'))):
        if i and int(float(r[523]))==b and int(float(r[522]))==fl: R.append(np.array(r[:520],np.float32));P.append((float(r[520]),float(r[521])))
    R=np.array(R);P=np.array(P);R[R==100]=-105;R+=105;R=R[:,R.max(0)>0];up,iv=np.unique(np.round(P-P.mean(0),1),axis=0,return_inverse=True);iv=np.ravel(iv);E=np.sqrt(((up[:,None]-up[None])**2).sum(2))
    rad=next(q for q in range(10,200) if connected_components(sp.csr_matrix(np.where(E<=q,E,0)))[0]==1);W=dijkstra(sp.csr_matrix(np.where(E<=rad,E,0)));far=W[np.argmax(W.max(1))][iv]
    return dict(Z=pcs(R,30),W=W,iv=iv,src=far<=15,far=far>=.7*far.max(),kind='walk',rad=rad)
def truth(D,a,b): return D['W'][np.ix_(D['iv'][a],D['iv'][b])]
def subs(D,seed):
    rng=np.random.default_rng(seed);n=len(D['Z']);ix=np.sort(rng.choice(n,int(.9*n),replace=False));S=rng.choice(np.where(D['src'][ix])[0],10,replace=False)
    Z=D['Z'][ix];I=NearestNeighbors(n_neighbors=K+1).fit(Z).kneighbors(Z)[1];I=np.array([r[r!=i][:K] for i,r in enumerate(I)]);return rng,ix,Z,S,I
def graph(I,F=None):
    n=len(I);r=np.repeat(np.arange(n),I.shape[1]);c=I.ravel()
    if F is not None: r=np.r_[r,F[:,0],F[:,1]];c=np.r_[c,F[:,1],F[:,0]]
    A=sp.csr_matrix((np.ones(len(r),np.float32),(r,c)),shape=(n,n));A.data[:]=1;return A
def edges(A): C=A.tocoo();return np.c_[C.row,C.col]
def casc(A,S,th,I):
    n=A.shape[0];X=np.zeros((n,len(S)),np.float32);T=np.full((n,len(S)),np.inf);need=np.maximum(1,np.asarray(A.sum(1)).ravel()*th-1e-6)[:,None]
    for j,s in enumerate(S): X[I[s],j]=1;X[s,j]=1;T[I[s],j]=1;T[s,j]=0
    for t in range(2,4000):
        N=(A@X>=need)&(X==0)
        if not N.any(): break
        X[N]=1;T[N]=t
    return T
def gap(T,E):
    a=T[E[:,0]];b=T[E[:,1]]
    with np.errstate(invalid='ignore'): d=np.abs(a-b)
    return np.where(np.isfinite(d),d,0).max(1)
def jacc(A,E):
    B=((A+A.T)>0).astype(np.float32).tocsr();d=np.asarray(B.sum(1)).ravel();o=np.empty(len(E))
    for k in range(0,len(E),20000): e=E[k:k+20000];o[k:k+20000]=np.asarray(B[e[:,0]].multiply(B[e[:,1]]).sum(1)).ravel()
    return o/(d[E[:,0]]+d[E[:,1]]-o)
def spr(T,TT):
    v=[]
    for j in range(T.shape[1]): x=np.where(np.isfinite(T[:,j]),T[:,j],1e6);v.append(spearmanr(x,TT[:,j])[0])
    return float(np.nanmean(v))
def prune(A,E,cut): k=~cut;return sp.csr_matrix((np.ones(k.sum(),np.float32),(E[k,0],E[k,1])),shape=A.shape)
def ratio(a,b,m):
    ok=np.isfinite(a)&np.isfinite(b)&(a>=m);r=b[ok]/a[ok];return np.quantile(r,.99)/np.median(r) if len(r)>50 else np.inf
def qstar(th): return K*th/(1-th)
def bridge(D,rng,ix,Z,q):
    pa=rng.choice(np.where(D['src'][ix])[0]);pb=rng.choice(np.where(D['far'][ix])[0]);a=np.argsort(((Z-Z[pa])**2).sum(1))[:q];b=np.argsort(((Z-Z[pb])**2).sum(1))[:q]
    p,r=np.meshgrid(a,b);F=np.c_[p.ravel(),r.ravel()];return F[F[:,0]!=F[:,1]]
FR=(0,.3,.6,.9,1.5,3)
def size(fr,th): q=fr*qstar(th);return 0 if fr==0 else max(2,int(np.floor(q)) if fr<1 else int(np.ceil(q)))
def pick(D,s0):
    cv=np.zeros(len(GRID))
    for r in range(8):
        _,ix,Z,S,I=subs(D,s0+r);A=graph(I);cv+=[np.isfinite(casc(A,S,t,I)).mean() for t in GRID]
    cv/=8;return next((t for t,c in zip(GRID,cv) if c>=.95),GRID[-1]),cv
def far(a,b,m=3,q=.95):
    ok=np.isfinite(a)&(a>=m)&(a>0);r=np.where(np.isfinite(b[ok]),b[ok],1e6)/a[ok];return float(np.quantile(r,q))
def one(A,S,I,th,lam,lamJ,rng):
    E=edges(A);a=casc(A,S,TL,I);b=casc(A,S,th,I);g=gap(b,E);B=prune(A,E,g>lam);a2=casc(B,S,TL,I);b2=casc(B,S,th,I);h=casc(A,S,1e-9,I);J=jacc(A,E)
    C=prune(A,E,J<lamJ);D=prune(A,E,rng.random(len(E))<.5)
    o={'two_cascades':ratio(a,b,4),'repair_compare':far(a,a2),'gap_tail':float((g>1.5*lam).mean()),'jaccard_compare':far(h,casc(C,S,1e-9,I)),'random_half':ratio(h,casc(D,S,1e-9,I),3)}
    E2=edges(B);a3=casc(prune(B,E2,gap(b2,E2)>lam),S,TL,I)
    return o,dict(again_rc=far(a2,a3),E=E,g=g,J=J,a=a,a2=a2,b=b,b2=b2,h=h,again=ratio(a2,b2,4),B=B,C=C)
def study(nm,s0,nref=39,nt=20,fr=FR):
    t0=time.time();D=load(nm);th,cv=pick(D,s0);L=[];R=[]
    for r in range(nref):
        rng,ix,Z,S,I=subs(D,s0+100+r);A=graph(I);E=edges(A);b=casc(A,S,th,I);L.append((np.quantile(gap(b,E),.99),np.quantile(jacc(A,E),.01)))
    lam,lamJ=np.mean(L,0)
    for r in range(nref):
        rng,ix,Z,S,I=subs(D,s0+100+r);o,x=one(graph(I),S,I,th,lam,lamJ,rng);TT=truth(D,ix,ix[S]);o.update(c_low=spr(x['a'],TT),c_hop=spr(x['h'],TT));R.append(o)
    R=pd.DataFrame(R);lev=R.drop(columns=['c_low','c_hop']).apply(lambda v:np.sort(v)[-2]);bar,barh=R.c_low.min(),R.c_hop.min();out=[]
    fr=[f for i,f in enumerate(fr) if size(f,th) not in [size(g,th) for g in fr[:i]]]
    for r in range(nt):
        for f in fr:
            rng,ix,Z,S,I=subs(D,s0+1000+r);TT=truth(D,ix,ix[S]);q=size(f,th);F=bridge(D,rng,ix,Z,q) if q else None;A=graph(I,F);o,x=one(A,S,I,th,lam,lamJ,rng);n=len(ix)
            key=lambda e:e[:,0]*n+e[:,1];P=np.isin(key(x['E']),key(np.r_[F,F[:,::-1]]))&~np.isin(key(x['E']),key(np.c_[np.repeat(np.arange(n),K),I.ravel()])) if q else np.zeros(len(x['E']),bool)
            c=dict(c_low=spr(x['a'],TT),c_after=spr(x['a2'],TT),c_strict=spr(x['b'],TT),c_hop=spr(x['h'],TT))
            out.append(dict(data=nm,rep=r,frac=f,q=q,qstar=qstar(th),th=th,lam=lam,**c,wrong=c['c_low']<bar,wrong_after=c['c_after']<bar,wrong_hop=c['c_hop']<barh,found=(x['g'][P]>lam).mean() if q else np.nan,lost=(x['g'][~P]>lam).mean(),foundJ=(x['J'][P]<lamJ).mean() if q else np.nan,lostJ=(x['J'][~P]<lamJ).mean(),second=x['again']>lev['two_cascades'],second_rc=x['again_rc']>lev['repair_compare'],**{'s_'+k:v for k,v in o.items()},**{'w_'+k:bool(v>lev[k]) for k,v in o.items()}))
    d=pd.DataFrame(out);d.to_csv(f'audit_{nm}_{s0}.csv',index=False);print(nm,'n',len(D['Z']),'rad',D['rad'],'src',D['src'].sum(),'far',D['far'].sum(),'cov',cv.round(2),'th',th,'q*',round(qstar(th),1),'lam',round(lam,1),'levels',lev.round(3).to_dict(),'bar',round(bar,2),round(time.time()-t0),'s',flush=True)
    s=d.groupby('frac').agg(q=('q','first'),c_low=('c_low','mean'),c_after=('c_after','mean'),found=('found','mean'),lost=('lost','mean'),foundJ=('foundJ','mean'),wrong=('wrong','sum'),after=('wrong_after','sum'),hopw=('wrong_hop','sum'),**{k[2:]:(k,'sum') for k in d if k.startswith('w_')});print(s.round(3).to_string(),flush=True);return d
