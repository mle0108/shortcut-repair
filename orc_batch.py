
import sys,os,time,pickle,logging,numpy as np,pandas as pd,networkx as nx,scipy.sparse as sp
import GraphRicciCurvature.util as U
U.cut_graph_by_cutoff=lambda *a,**k:None; U.get_rf_metric_cutoff=lambda *a,**k:None
logging.Logger.trace=lambda self,*a,**k:None
sys.path.insert(0,os.getcwd()); sys.path.insert(0,os.path.abspath('.cache/orcml_src/orcml-main'))
from src.orcmanl import ORCManL
import explib as ex, rerun as rr
OUT='orcmanl_official.csv'
def official(G,K=60):
    E,Z,n=G['E'],G['Z'],G['n']; d=np.linalg.norm(Z[E[:,0]]-Z[E[:,1]],axis=1)
    A=sp.coo_matrix((d,(E[:,0],E[:,1])),shape=(n,n)).tocsr(); A=A.maximum(A.T).tocsr()
    eps=np.array([np.sort(A.getrow(i).data)[1:K+1].mean() for i in range(n)])
    Gx=nx.Graph(); Gx.add_nodes_from(range(n))
    for (i,j),w in zip(E,d): Gx.add_edge(int(i),int(j),weight=float(w),effective_eps=float(max(eps[i],eps[j])))
    m=ORCManL(exp_params=dict(mode='nbrs',n_neighbors=K,epsilon=None,lda=0.01,delta=0.8),reattach=False); m.X=Z; m.G=Gx; m._fit()
    keep=set(map(tuple,np.sort(np.array(list(m.G_pruned.edges())),1)))
    cut=np.array([(min(i,j),max(i,j)) not in keep for i,j in E])
    kap=np.array([m.G[int(i)][int(j)]['ricciCurvature'] for i,j in E])
    rat=np.array([m.G_ann[int(i)][int(j)].get('G_prime_dist',np.nan)/m.G[int(i)][int(j)]['effective_eps'] for i,j in E])
    return cut,kap,rat,m.dist_threshold
done=set()
if os.path.exists(OUT):
    D0=pd.read_csv(OUT); done=set(zip(D0.data,D0.rep,D0.frac))
for nm in ['pancreas','dentate','weather','wifi2','wifi0']:
    D=ex.load(nm); th=pickle.load(open(f'.cache/rerun/{nm}.pkl','rb'))['th']
    for rep in range(2):
        for fr in (.6,1.5):
            if (nm,rep,fr) in done: continue
            G=rr.build(D,8000+rep,fr,th); spm=G['spur']; t0=time.time(); cut,kap,rat,thr=official(G)
            i0,_=rr.iso(G,np.zeros(len(G['E']),bool),D); i1,_=rr.iso(G,cut,D); iK,_=rr.iso(G,spm,D)
            row=dict(data=nm,rep=rep,frac=fr,q=G['q'],removed=cut.mean(),found=cut[spm].mean(),lost=cut[~spm].mean(),spur_in_C=(kap[spm]<-0.2).mean(),true_in_C=(kap[~spm]<-0.2).mean(),
                spur_ratio_med=np.nanmedian(rat[spm]),spur_ratio_max=np.nanmax(rat[spm]),thr=thr,iso_none=i0,iso_orc=i1,iso_key=iK,secs=time.time()-t0)
            pd.DataFrame([row]).to_csv(OUT,mode='a',header=not os.path.exists(OUT),index=False); print(row,flush=True)
print('ALL DONE')
