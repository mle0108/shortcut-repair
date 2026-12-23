
import numpy as np, scipy.sparse as sp, h5py, csv, time, os, pickle, warnings
from scipy.sparse.csgraph import dijkstra, connected_components, breadth_first_order
from scipy.sparse.linalg import eigsh
from scipy.stats import spearmanr, rankdata
from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
import bm_lib as bl
warnings.filterwarnings('ignore')
EXT = '.cache/ext/'
TL = .02

def make2(nm, n, sig, seed):
    g = np.random.default_rng(seed); z = lambda X: X + sig * g.standard_normal(X.shape)
    q6 = lambda v: np.minimum((rankdata(v) - 1) * 6 // len(v), 5).astype(int)
    q3 = lambda v: np.minimum((rankdata(v) - 1) * 3 // len(v), 2).astype(int)
    if nm in ('swiss', 'spiral'):
        s = g.uniform(bl._ss[0], bl._ss[-1], n); t = np.interp(s, bl._ss, bl._tt); C = np.c_[t * np.cos(t), t * np.sin(t)]
        if nm == 'spiral': return z(C), (lambda a, b: np.abs(s[a] - s[b])), q6(s)
        h = g.uniform(0, 21, n); X = np.c_[C, h]
        return z(X), (lambda a, b: np.hypot(s[a] - s[b], h[a] - h[b])), q6(s)
    if nm == 'scurve':
        t = g.uniform(-1.5 * np.pi, 1.5 * np.pi, n); h = g.uniform(0, 2, n)
        return z(np.c_[np.sin(t), h, np.sign(t) * (np.cos(t) - 1)]), (lambda a, b: np.hypot(t[a] - t[b], h[a] - h[b])), q6(t)
    if nm == 'cassini':
        L = bl._cs[-1]; s = g.uniform(0, L, n); X = np.c_[np.interp(s, bl._cs, bl._cx[:, 0]), np.interp(s, bl._cs, bl._cx[:, 1])]
        def d(a, b): q = np.abs(s[a] - s[b]); return np.minimum(q, L - q)
        return z(X), d, q6(s)
    c = np.arange(n) % 2
    if nm == 'moons':
        t = g.uniform(0, np.pi, n); X = np.where(c[:, None] == 0, np.c_[np.cos(t), np.sin(t)], np.c_[1 - np.cos(t), .5 - np.sin(t)])
        f = lambda a, b: np.where(c[a] == c[b], np.abs(t[a] - t[b]), np.inf)
    else:
        t = g.uniform(0, 2 * np.pi, n); r = np.where(c == 0, 1., .5); X = np.c_[r * np.cos(t), r * np.sin(t)]
        def f(a, b): q = np.abs(t[a] - t[b]); return np.where(c[a] == c[b], r[a] * np.minimum(q, 2 * np.pi - q), np.inf)
    return z(X), f, (c * 3 + q3(t)).astype(int)

def spur_of(X, d, E):
    el = np.linalg.norm(X[E[:, 0]] - X[E[:, 1]], axis=1); return d(E[:, 0], E[:, 1]) > 10 * np.median(el)
def spurious_share(nm, sig, seed=999, n=3000, k=20):
    X, d, _ = make2(nm, n, sig, seed); D, I = bl.knn(X, k); A = bl.directed(I, n); E = bl.und(A); return spur_of(X, d, E).mean()
def calibrate(nm, target):
    lo, hi = -4., 1.5
    for _ in range(18):
        m = (lo + hi) / 2; s = spurious_share(nm, 10 ** m)
        if s < target: lo = m
        else: hi = m
    return 10 ** ((lo + hi) / 2)

def pcs(X, d):
    X = np.asarray(X, np.float64); X = X - X.mean(0); C = X.T @ X; w, V = np.linalg.eigh(C); return X @ V[:, ::-1][:, :d]
def cat(f, k):
    o = f['obs'][k] if 'obs' in f and not isinstance(f['obs'], h5py.Dataset) else None
    if o is not None and isinstance(o, h5py.Group): c = o['categories'][()]; v = o['codes'][()]
    elif o is not None and '__categories' in f['obs']: c = f['obs']['__categories'][k][()]; v = o[()]
    else: c = f['uns'][k + '_categories'][()]; v = f['obs'][k]
    c = np.array([x.decode() if isinstance(x, bytes) else x for x in c]); return c[np.asarray(v).astype(int)]
def load(nm):
    if nm == 'pancreas':
        f = h5py.File(EXT + 'panc.h5ad', 'r'); c = cat(f, 'clusters'); o = {'Ductal': 0, 'Ngn3 low EP': 1, 'Ngn3 high EP': 2, 'Pre-endocrine': 3, 'Alpha': 4, 'Beta': 4, 'Delta': 4, 'Epsilon': 4}
        t = np.array([o[x] for x in c], float); return dict(Z=f['obsm']['X_pca'][()][:, :30], t=t, src=c == 'Ductal', far=c == 'Beta', kind='line', lab=np.unique(c, return_inverse=True)[1])
    if nm == 'dentate':
        f = h5py.File(EXT + 'dentate.h5ad', 'r'); c = cat(f, 'clusters'); o = {'nIPC': 0, 'Neuroblast': 1, 'Granule immature': 2, 'Granule mature': 3}
        ok = np.array([x in o for x in c]); c = c[ok]; t = np.array([o[x] for x in c], float)
        if 'X_pca' in f['obsm']: Z = f['obsm']['X_pca'][()][:, :30][ok]
        else:
            X = f['X']; M = sp.csr_matrix((X['data'][()].astype(np.float32), X['indices'][()], X['indptr'][()]))[ok]; lib = np.asarray(M.sum(1)).ravel(); M = sp.diags(np.median(lib) / lib) @ M; M.data = np.log1p(M.data); M = M.tocsc()
            m = np.asarray(M.mean(0)).ravel(); v = np.asarray(M.multiply(M).mean(0)).ravel() - m * m; h = np.argsort(-v)[:2000]; Z = pcs(M[:, h].toarray(), 30)
        return dict(Z=Z, t=t, src=t <= 1, far=t == 3, kind='line', lab=t.astype(int))
    if nm == 'weather':
        from scipy.io import netcdf_file
        try: f = netcdf_file(EXT + 'air.nc', 'r', mmap=False); a = f.variables['air']; X = a.data.astype(float) * getattr(a, 'scale_factor', 1)
        except Exception: f = h5py.File(EXT + 'air.nc', 'r'); X = f['air'][()].astype(float) * float(np.ravel(f['air'].attrs.get('scale_factor', 1))[0])
        n = len(X); t = (np.arange(n) / 4) % 365
        return dict(Z=pcs(X.reshape(n, -1), 30), t=t, src=(t < 15) | (t >= 350), far=(t > 135) & (t < 230), kind='circle', lab=(((t + 45) % 365) // 91.25).astype(int))
    b, fl = {'wifi2': (2, 3), 'wifi0': (0, 1)}[nm]; R = []; P = []
    for i, r in enumerate(csv.reader(open(EXT + 'uji.csv'))):
        if i and int(float(r[523])) == b and int(float(r[522])) == fl: R.append(np.array(r[:520], np.float32)); P.append((float(r[520]), float(r[521])))
    R = np.array(R); P = np.array(P); R[R == 100] = -105; R += 105; R = R[:, R.max(0) > 0]; up, iv = np.unique(np.round(P - P.mean(0), 1), axis=0, return_inverse=True); iv = np.ravel(iv); E = np.sqrt(((up[:, None] - up[None]) ** 2).sum(2))
    rad = next(q for q in range(10, 200) if connected_components(sp.csr_matrix(np.where(E <= q, E, 0)))[0] == 1); W = dijkstra(sp.csr_matrix(np.where(E <= rad, E, 0))); far = W[np.argmax(W.max(1))][iv]
    lab = KMeans(6, n_init=10, random_state=0).fit_predict(up[iv])
    return dict(Z=pcs(R, 30), W=W, iv=iv, src=far <= 15, far=far >= .7 * far.max(), kind='walk', lab=lab)
def truth(D, a, b):
    if D['kind'] == 'walk': return D['W'][np.ix_(D['iv'][a], D['iv'][b])]
    d = np.abs(D['t'][a][:, None] - D['t'][b][None]); return np.minimum(d, 365 - d) if D['kind'] == 'circle' else d

def prune_dir(A, E, cut):
    n = A.shape[0]; C = A.tocoo(); kr = np.minimum(C.row, C.col) * n + np.maximum(C.row, C.col)
    bad = np.isin(kr, E[cut, 0] * n + E[cut, 1]); return sp.csr_matrix((C.data[~bad], (C.row[~bad], C.col[~bad])), shape=A.shape)
def sym_from(E, keep, n):
    e = E[keep]; return sp.csr_matrix((np.ones(2 * len(e), np.float32), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n))
def two_stage(B, E, kap, cut=-.2, hop=3):
    cand = kap <= cut; n = B.shape[0]; P = sym_from(E, ~cand, n); rm = cand.copy()
    if cand.any():
        src = np.unique(E[cand, 0]); Dm = dijkstra(P, unweighted=True, indices=src, limit=hop + .5)
        d = Dm[np.searchsorted(src, E[cand, 0]), E[cand, 1]]; rm[np.where(cand)[0][d <= hop]] = False
    return rm
def topk(s, frac):
    m = int(round(frac * len(s))); o = np.argsort(-s, kind='stable'); r = np.zeros(len(s), bool); r[o[:m]] = True; return r

def geod(B, X, src=None):
    C = B.tocoo(); w = np.linalg.norm(X[C.row] - X[C.col], axis=1) + 1e-9; W = sp.csr_matrix((w, (C.row, C.col)), shape=B.shape)
    return dijkstra(W, directed=False, indices=src)
def fill(D):
    f = np.isfinite(D); mx = D[f].max() if f.any() else 1.; D = D.copy(); D[~f] = 1.5 * mx; return D
def cmds(D, k=2):
    D = fill(D); D = (D + D.T) / 2; J = D ** 2; J = J - J.mean(0) - J.mean(1)[:, None] + J.mean(); w, V = eigsh(-J / 2, k=k, which='LA')
    return V * np.sqrt(np.maximum(w, 0))
def diffmap(B, k=10, t=10):
    B = B + sp.eye(B.shape[0]); d = np.asarray(B.sum(1)).ravel(); S = sp.diags(d ** -.5) @ B @ sp.diags(d ** -.5)
    w, V = eigsh(S, k=k + 1, which='LA'); o = np.argsort(-w); w = w[o]; V = V[:, o]; psi = V / np.sqrt(d)[:, None]
    return psi[:, 1:] * (np.abs(w[1:]) ** t)
def emb_umap(D, seed=0):
    import umap
    return umap.UMAP(metric='precomputed', n_neighbors=20, random_state=seed, n_epochs=200, init='random').fit_transform(fill(D))
def pd_(Y, a, b): return np.sqrt(((Y[a][:, None] - Y[b][None]) ** 2).sum(2))
def tc(Dt, De, k=10):
    n = len(Dt); rt = np.argsort(np.argsort(Dt, 1), 1); re = np.argsort(np.argsort(De, 1), 1)
    Nt = rt <= k; Ne = re <= k; np.fill_diagonal(Nt, False); np.fill_diagonal(Ne, False)
    c = 2 / (n * k * (2 * n - 3 * k - 1))
    T = 1 - c * np.where(Ne & ~Nt, rt - k, 0).sum(); C = 1 - c * np.where(Nt & ~Ne, re - k, 0).sum(); return T, C
def colrho(De, Dt):
    v = []
    for j in range(Dt.shape[1]):
        ok = np.isfinite(Dt[:, j]); x = De[ok, j]
        v.append(spearmanr(np.where(np.isfinite(x), x, 1e9), Dt[ok, j])[0])
    return float(np.nanmean(v))

def q95ratio(a, b, m=3):
    ok = np.isfinite(a) & (a >= m); r = np.where(np.isfinite(b[ok]), b[ok], 1e6) / a[ok]; return float(np.quantile(r, .95)) if ok.sum() > 50 else np.nan
def stability(X, k, nsub=5, nl=20, seed=0):
    g = np.random.default_rng(seed); n = len(X); L = g.choice(n, nl, replace=False); Ds = []
    keep = [np.union1d(L, g.choice(n, int(.8 * n), replace=False)) for _ in range(nsub)]
    common = np.arange(n)
    for kp in keep: common = np.intersect1d(common, kp)
    for kp in keep:
        Xs = X[kp]; _, I = bl.knn(Xs, k); B = bl.sym(I, len(kp)); D = geod(B, Xs, np.searchsorted(kp, L))
        Ds.append(D[:, np.searchsorted(kp, common)])
    r = [spearmanr(fill(Ds[i]).ravel(), fill(Ds[j]).ravel())[0] for i in range(nsub) for j in range(i + 1, nsub)]
    return 1 - float(np.mean(r))

def norm_adj(B):
    B = B + sp.eye(B.shape[0]); d = np.asarray(B.sum(1)).ravel(); return sp.diags(d ** -.5) @ B @ sp.diags(d ** -.5)
def pick_labels(y, rate, seed):
    g = np.random.default_rng(seed); tr = []
    for c in np.unique(y):
        ix = np.where(y == c)[0]; m = max(1, int(round(rate * len(ix)))); tr.extend(g.choice(ix, m, replace=False))
    tr = np.array(tr); te = np.setdiff1d(np.arange(len(y)), tr); return tr, te
def learn(B, X, y, tr, te):
    S = norm_adj(B); C = y.max() + 1; Y = np.zeros((len(y), C)); Y[tr, y[tr]] = 1; F = Y.copy()
    for _ in range(50): F = .99 * (S @ F) + .01 * Y
    out = {'Label propagation': (F[te].argmax(1) == y[te]).mean()}
    Xn = (X - X.mean(0)) / (X.std(0) + 1e-9); Xs = S @ (S @ Xn)
    lr = LogisticRegression(max_iter=1000).fit(Xs[tr], y[tr]); out['SGC'] = (lr.predict(Xs[te]) == y[te]).mean()
    lr = LogisticRegression(max_iter=1000).fit(Xn[tr], y[tr]); H = np.zeros((len(y), C)); H[:, lr.classes_] = lr.predict_proba(Xn); Z = H.copy()
    for _ in range(10): Z = .9 * (S @ Z) + .1 * H
    out['APPNP'] = (Z[te].argmax(1) == y[te]).mean(); out['Features only'] = (H[te].argmax(1) == y[te]).mean()
    return out

def run_graph(meta, X, A, I, S, spur, truth_, y, do_umap, kind, out_path, warn=True, exp1=True, exp3=True):
    t0 = time.time(); n = len(X); E = bl.und(A)
    B = ((A + A.T) > 0).astype(np.float32).tocsr()
    T, th, cov = bl.strict(A, S, I); g = bl.gap(T, E); J = bl.jacc(B, E)
    t1 = time.time(); kap = bl.orc(B, E, procs=1); tk = time.time() - t1
    M = {'None': np.zeros(len(E), bool), 'Ours': topk(g, .01), 'Jaccard': topk(-J, .01), 'Curvature': topk(-kap, .01), 'Curvature, two stages': two_stage(B, E, kap)}
    cand = topk(g, .05); M['Ours + curvature'] = topk(np.where(cand, -kap, -np.inf), .01) & cand
    M['All spurious removed'] = spur.copy()
    rows1, rows3 = [], []
    rng = np.random.default_rng(meta['seed'] + 7)
    if kind == 'shape':
        L = rng.choice(n, 300, replace=False); Dt = truth_(L[:, None], np.arange(n)[None]).T
        sub = rng.choice(n, 800, replace=False); Dts = truth_(sub[:, None], sub[None]); conn = np.isfinite(Dt).all()
    else:
        L = S; Dt = truth_; conn = True
    for mname, cut in M.items():
        Bk = sym_from(E, ~cut, n)
        if exp1 and conn:
            Dg = geod(Bk, X)
            r = dict(meta, method=mname, removed=cut.mean(), spur_removed=(cut & spur).sum() / max(spur.sum(), 1), true_removed=(cut & ~spur).sum() / max((~spur).sum(), 1))
            r['geodesic'] = colrho(Dg[:, L], Dt)
            Y = cmds(Dg); r['isomap'] = colrho(pd_(Y, np.arange(n), L), Dt)
            Yd = diffmap(Bk); r['diffusion'] = colrho(pd_(Yd, np.arange(n), L), Dt)
            if kind == 'shape':
                r['isomap_T'], r['isomap_C'] = tc(Dts, pd_(Y, sub, sub)); r['diffusion_T'], r['diffusion_C'] = tc(Dts, pd_(Yd, sub, sub))
            if do_umap:
                Yu = emb_umap(Dg, meta['seed']); r['umap'] = colrho(pd_(Yu, np.arange(n), L), Dt)
                if kind == 'shape': r['umap_T'], r['umap_C'] = tc(Dts, pd_(Yu, sub, sub))
            rows1.append(r)
        if y is not None and exp3 and mname != 'Curvature, two stages':
            for rate in (.01, .05):
                for ls in range(10):
                    tr, te = pick_labels(y, rate, 1000 * ls + meta['seed'])
                    for model, acc in learn(Bk, X, y, tr, te).items(): rows3.append(dict(meta, method=mname, rate=rate, label_seed=ls, model=model, acc=acc))
    w = {}
    if warn:
        a = bl.casc(A, S, TL, I)
        for nm_ in ('Ours', 'Jaccard'): w['warn_' + nm_] = q95ratio(a, bl.casc(prune_dir(A, E, M[nm_]), S, TL, I))
        w['warn_Curvature'] = float((kap <= -.2).mean())
        w['warn_Stability'] = stability(X, meta['k'], seed=meta['seed'])
    res = dict(meta=meta, th=th, cov=cov, spur=spur.mean(), nE=len(E), rows1=rows1, rows3=rows3, warn=w, t_curv=tk, t=time.time() - t0)
    pickle.dump(res, open(out_path, 'wb')); return res
