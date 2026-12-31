"""Tables 7-9: ablation, threshold, evidence decay, and the lagged range test against the Layer 1 tests."""
from common import *
def lagged(x, m=10, k=40):
    c = np.cumsum(np.vstack([np.zeros_like(x[:1]), x]), 0); M = (c[m:] - c[:-m]) / m
    T = np.full(x.shape, np.nan); T[k + m - 1:] = M[k:] - M[:len(M) - k]; return T
def warn(name, R, attack=True, th=.15):
    at, lat, ho, at1, ho1 = [], [], [], [], []
    for r in R:
        T = np.abs(lagged(r['rep'])); n = T.shape[1]; a = int(r['attacker']); V = set(r['victims'].tolist()); H = r['true'].mean(0) < r['H']
        for i in range(n):
            for j in range(n):
                if i == j or i == a or not H[i, j]: continue
                f = np.where(T[:, i, j] > th)[0]
                if attack and j == a and i in V:
                    at.append(len(f) > 0); at1.append(r['l1'][ONSET:, i, j].any())
                    if len(f): lat.append(f[0] - ONSET)
                elif i < j or j == a: ho.append(len(f) > 0); ho1.append(r['l1'][:, i, j].any())
    print('%-22s lagged: attacked %d/%d, median latency %s, honest %.1f%% | Layer 1: attacked %d/%d, honest %.1f%%' % (name, sum(at), len(at), np.median(lat) if lat else '--', 100 * np.mean(ho), sum(at1), len(at1), 100 * np.mean(ho1)))
R = base({}, 20); Q = base(RAMP, 20); Z = base({'ATTACK_PROFILE': 'none'}, 20)
def line(name, **k):
    print('%-24s' % name, end='')
    for s, X in (('staircase', R), ('smart ramp', Q), ('no attack', Z)):
        o = outcomes(X, **k); T = o['T']; print(f" | {s}: {T['att']}/{T['hon']}/{T['tie']}, victims {o['vic'][0]}/{o['vic'][1]}, latency {o['lat']}" if s != 'no attack' else f" | {s}: {T['att'] + T['hon'] + T['tie']}", end='')
    print()
print('Table 7: attacker / honest / undecided')
N = NO_LAYER1
for nm, off in (('proposed rule', N), ('without Layer 2', N + ('d',)), ('without two-party', N + ('tp',)), ('without witness', N + ('wf', 'wr')), ('without Layer 3', N + ('tp', 'wf', 'wr')), ('plus Layer 1 alarms', ('k', 'agg')), ('full score', ())): line(nm, off=off)
print('\nTable 8')
for th in (.5, 1, 2, 3, 4, 5): line(f'threshold {th}', th=th)
print('\nEvidence half-life of 50 cycles'); line('threshold 3', decay=.5**(1 / 50)); line('threshold 1', th=1., decay=.5**(1 / 50))
print('\nTable 9')
for nm, X, a in (('no attack', Z, False), ('no attack, new seeds', new('new_none'), False), ('NLOS 0.3-1 m', new('nlos_strong_none'), False), ('staircase', R, True), ('smart ramp', Q, True), ('smart ramp, new seeds', new('new_smartramp'), True), ('common bias', new('common'), True), ('smart, 0.25 m', new('ceil_smart_0.25'), True), ('smart, 0.1 m', new('ceil_smart_0.1'), True)): warn(nm, X, a)
