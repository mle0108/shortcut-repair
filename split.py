
import pickle, numpy as np, time, os, traceback
import rerun as rr, explib as ex
from multiprocessing import get_context
def go(nm):
    try:
        out=f'.cache/rerun/{nm}_split.pkl'
        if os.path.exists(out): return
        t0=time.time(); P=pickle.load(open(f'.cache/rerun/{nm}.pkl','rb')); D=ex.load(nm); th,lam,lamJ=P['th'],P['lam'],P['lamJ']
        refB=[]
        for r in range(39):
            x=rr.stats(rr.build(D,7000+200+r,0,th),th,lam,lamJ); x.pop('cut'); x.pop('cutJ'); refB.append(x)
        lev={k:float(np.sort([x[k] for x in refB])[-2]) for k in ('dmove','dmoveJ','delta')}
        pickle.dump(dict(nm=nm,levB=lev,refB=refB,t=time.time()-t0),open(out,'wb')); print('done',nm,round(time.time()-t0),flush=True)
    except Exception: print('FAIL',nm,traceback.format_exc(),flush=True)
if __name__=='__main__':
    with get_context('fork').Pool(3) as p: list(p.imap_unordered(go,['pancreas','dentate','weather','wifi2','wifi0']))
    print('ALL DONE',flush=True)
