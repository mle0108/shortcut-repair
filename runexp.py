
import sys, os, json, time, numpy as np, traceback
import explib as ex, bm_lib as bl
from sklearn.neighbors import NearestNeighbors
from multiprocessing import get_context
SIG = json.load(open('.cache/exp/sigmas.json')); OUT = '.cache/exp/'
K = 60; _D = {}
def data(nm):
    if nm not in _D: _D[nm] = ex.load(nm)
    return _D[nm]
def qstar(th): return K * th / (1 - th)
def size(fr, th): q = fr * qstar(th); return 0 if fr == 0 else max(2, int(np.floor(q)) if fr < 1 else int(np.ceil(q)))
def shape_job(nm, lv, seed):
    out = f'{OUT}shape_{nm}_{lv}_{seed}.pkl'
    if os.path.exists(out): return
    n, k = 3000, 20; X, d, y = ex.make2(nm, n, SIG[nm][lv], seed); _, I = bl.knn(X, k); A = bl.directed(I, n); E = bl.und(A); spur = ex.spur_of(X, d, E)
    S = np.random.default_rng(seed + 11).choice(n, 10, replace=False)
    meta = dict(data=nm, kind='shape', level=lv, seed=seed, k=k)
    ex.run_graph(meta, X, A, I, S, spur, d, y, seed < 3, 'shape', out, exp3=(lv in ('mild', 'clean')))
def real_job(nm, frac, rep):
    out = f'{OUT}real_{nm}_{frac}_{rep}.pkl'
    if os.path.exists(out): return
    D = data(nm); rng = np.random.default_rng(5000 + rep); N = len(D['Z']); ix = np.sort(rng.choice(N, int(.9 * N), replace=False)); S = rng.choice(np.where(D['src'][ix])[0], 10, replace=False)
    Z = D['Z'][ix]; I = NearestNeighbors(n_neighbors=K + 1).fit(Z).kneighbors(Z)[1]; I = np.array([r[r != i][:K] for i, r in enumerate(I)]); n = len(ix)
    _, th, _ = bl.strict(bl.directed(I, n), S, I); q = size(frac, th); F = None
    if q:
        pa = rng.choice(np.where(D['src'][ix])[0]); pb = rng.choice(np.where(D['far'][ix])[0]); a = np.argsort(((Z - Z[pa]) ** 2).sum(1))[:q]; b = np.argsort(((Z - Z[pb]) ** 2).sum(1))[:q]
        p, r = np.meshgrid(a, b); F = np.c_[p.ravel(), r.ravel()]; F = F[F[:, 0] != F[:, 1]]
    A = bl.directed(I, n, F); E = bl.und(A); key = lambda e: np.minimum(e[:, 0], e[:, 1]) * n + np.maximum(e[:, 0], e[:, 1])
    kn = np.c_[np.repeat(np.arange(n), K), I.ravel()]
    spur = np.isin(key(E), key(F)) & ~np.isin(key(E), key(kn)) if q else np.zeros(len(E), bool)
    meta = dict(data=nm, kind='real', level=str(frac), seed=rep, k=K, q=q, th_pick=th)
    ex.run_graph(meta, Z, A, I, S, spur, ex.truth(D, ix, ix[S]), D['lab'][ix], rep < 3, 'real', out)
def go(job):
    t = time.time()
    try:
        (shape_job if job[0] == 's' else real_job)(*job[1:]); print('done', job, round(time.time() - t), flush=True)
    except Exception: print('FAIL', job, traceback.format_exc(), flush=True)
if __name__ == '__main__':
    jobs = []
    for rep in range(6):
        for nm in ['pancreas', 'dentate', 'weather', 'wifi2', 'wifi0']:
            for fr in (0, .6, 1.5): jobs.append(('r', nm, fr, rep))
    for seed in range(10):
        for nm in ['swiss', 'scurve', 'spiral', 'cassini']:
            for lv in ('clean', 'light', 'mild', 'strong'): jobs.append(('s', nm, lv, seed))
        for nm in ['moons', 'circles']: jobs.append(('s', nm, 'mild', seed))
    print(len(jobs), 'jobs', flush=True)
    with get_context('fork').Pool(int(sys.argv[1])) as p:
        for _ in p.imap_unordered(go, jobs): pass
    print('ALL DONE', flush=True)
