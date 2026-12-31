"""Paths, loading of recordings, and the outcome per drone under the proposed rule and the full score.

Environment (all optional):
  RFS_SIM       this repository (default: parent folder)
  RFS_REC2      recordings of paper_replays/rec2.py (default: ./rec_base)
  RFS_REC_NEW   recordings of runs.py (default: ./rec_new)
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault('RFS_SIM', os.path.dirname(HERE))
os.environ.setdefault('RFS_REC2', os.path.join(HERE, 'rec_base'))
os.environ.setdefault('RFS_REC_NEW', os.path.join(HERE, 'rec_new'))
SIM = os.environ['RFS_SIM']; NEW = os.environ['RFS_REC_NEW']; RESULTS = os.path.join(HERE, 'results')
sys.path.insert(0, os.path.join(SIM, 'paper_replays'))
import numpy as np
from an import E, decl, load, boot, bootratio
import rec2

ONSET = 60
RAMP = dict(ATTACK_PROFILE='ramp', ATTACK_SOPHISTICATION='smart')          # "smart ramp"
FICT = dict(ATTACK_PROFILE='fictitious_point', ATTACK_SOPHISTICATION='smart', USE_WITNESS_RESIDUAL_GATE=True)
NO_LAYER1 = ('l1', 'k', 'agg')                                             # terms absent from the proposed rule

def new_path(ov, seed, nlos=None):
    return os.path.join(NEW, rec2.key({**ov, **({'_nlos': nlos} if nlos else {})}, seed) + '.npz')

def base(ov, k):
    """Recordings of seeds 1..k made by paper_replays/rec2.py."""
    return [load(ov, s) for s in range(1, k + 1)]

def new(tag):
    """Recordings made by runs.py for one tag."""
    import runs
    out = []
    for t, ov, s, nl in runs.JOBS:
        if t == tag:
            z = np.load(new_path(ov, s, nl))
            out.append({k: z[k] for k in z.files if k != 'meta'} | {'H': ov.get('HEARING_RANGE_M', 12.), 'ov': ov, 'seed': s})
    return out

def without_residual(R):
    return [{**r, 'ov': {**r['ov'], 'USE_WITNESS_RESIDUAL_GATE': False}} for r in R]

def witness_exists(r):
    """True for pairs with at least one third drone in range of both."""
    H = r['true'].mean(0) < r['H']; np.fill_diagonal(H, False); H = H.astype(int)
    return (H @ H) > 0

def evidence(r, mode='resp', off=NO_LAYER1, wit=True):
    q = dict(r); w = witness_exists(r); q['wf'] = r['wf'] & w; q['wr'] = r['wr'] & w
    return E(q, rng=True, rolem=mode, off=off, wit=wit)

def outcomes(R, mode='resp', off=NO_LAYER1, th=3., wit=True, decay=1.):
    """First output of every honest drone: accuses the attacker / an honest drone, undecided (tie), or none."""
    T = dict(att=0, hon=0, tie=0, none=0); g = []; lat = []; V = [0, 0]; B = [0, 0]; acc = []; pre = 0
    for r in R:
        d = decl(evidence(r, mode, off, wit), th=th, decay=decay); n = len(d); a = int(r['attacker'])
        vs = set(r['victims'].tolist()); H = r['true'].mean(0) < r['H']; f = dict(att=0, hon=0, tie=0, none=0)
        for i in range(n):
            if i == a: continue
            x = d[i, a] if d[i, a] >= 0 else 10**9
            y = min([d[i, j] for j in range(n) if j not in (i, a) and d[i, j] >= 0], default=10**9)
            k = 'none' if x == y == 10**9 else 'tie' if x == y else 'att' if x < y else 'hon'; f[k] += 1
            if H[i, a]:
                q = V if i in vs else B; q[1] += 1; q[0] += k == 'att'
            if k == 'att': lat.append(x - ONSET)
            pre += min(x, y) < ONSET
        for k in T: T[k] += f[k]
        g.append([f[k] / (n - 1) for k in ('att', 'hon', 'tie', 'none')] + [f['att'], f['att'] + f['hon']])
        acc.append(f['att'] + f['hon'] + f['tie'])
    g = np.array(g)
    return dict(T=T, att=boot(g[:, 0]), hon=boot(g[:, 1]), tie=boot(g[:, 2]), none=boot(g[:, 3]),
                cor=bootratio(g[:, 4], g[:, 5]) if g[:, 5].sum() else None, vic=tuple(V), by=tuple(B),
                lat=float(np.median(lat)) if lat else None, acc=float(np.mean(acc)), pre=int(pre), n=len(R))
