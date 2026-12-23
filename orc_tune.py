
import sys,os,time,pickle,logging,numpy as np,pandas as pd,networkx as nx,scipy.sparse as sp
import GraphRicciCurvature.util as U
U.cut_graph_by_cutoff=lambda *a,**k:None; U.get_rf_metric_cutoff=lambda *a,**k:None
logging.Logger.trace=lambda self,*a,**k:None
sys.path.insert(0,os.getcwd()); sys.path.insert(0,os.path.abspath('.cache/orcml_src/orcml-main'))
from src.orcmanl import ORCManL
import explib as ex, rerun as rr
OUTD='.cache/orctune/'; os.makedirs(OUTD,exist_ok=True)
def official(G,K=60):
    E,Z,n=G['E'],G['Z'],G['n']; d=np.linalg.norm(Z[E[:,0]]-Z[E[:,1]],axis=1)
    A=sp.coo_matrix((d,(E[:,0],E[:,1])),shape=(n,n)).tocsr(); A=A.maximum(A.T).tocsr()
    eps=np.array([np.sort(A.getrow(i).data)[1:K+1].mean() for i in range(n)])
    Gx=nx.Graph(); Gx.add_nodes_from(range(n))
    for (i,j),w in zip(E,d): Gx.add_edge(int(i),int(j),weight=float(w),effective_eps=float(max(eps[i],eps[j])))
    m=ORCManL(exp_params=dict(mode='nbrs',n_neighbors=K,epsilon=None,lda=0.01,delta=0.8),reattach=False); m.X=Z; m.G=Gx; m._fit()
    kap=np.array([m.G[int(i)][int(j)]['ricciCurvature'] for i,j in E])
    rat=np.array([m.G_ann[int(i)][int(j)].get('G_prime_dist',np.nan)/m.G[int(i)][int(j)]['effective_eps'] for i,j in E])
    return kap,rat
for nm in ['pancreas','dentate','weather','wifi2','wifi0']:
    D=ex.load(nm); th=pickle.load(open(f'.cache/rerun/{nm}.pkl','rb'))['th']
    jobs=[('ref',r,0) for r in range(2)]+[('test',r,f) for r in range(2) for f in (.6,1.5)]
    for kind,r,fr in jobs:
        fn=f'{OUTD}{nm}_{kind}_{r}_{fr}.pkl'
        if os.path.exists(fn): continue
        seed=(8500+r) if kind=='ref' else (8000+r)
        G=rr.build(D,seed,fr,th); kap,rat=official(G)
        pickle.dump(dict(kap=kap,rat=rat,spur=G['spur'],seed=seed,fr=fr,th=th),open(fn,'wb')); print(fn,flush=True)
print('ALL DONE')
