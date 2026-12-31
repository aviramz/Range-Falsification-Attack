"""The 660 new simulator runs of the revised paper (about 40 min on 2 cores). The simulator is unmodified;
other NLOS settings are passed as constructor arguments. Existing recordings are skipped."""
import os, sys, time
import common
from common import rec2, new_path, RAMP, FICT, NEW
import fast, numpy as np
from multiprocessing import Pool
S = fast.S

def go(job):
    tag, ov, s, nl = job; p = new_path(ov, s, nl)
    if os.path.exists(p): return
    if nl:
        lo, hi, blind = nl
        class RC(fast._RC):
            def __init__(q, swarm, *a, **k):
                super().__init__(swarm, *a, nlos_bias_range=(lo, hi), **k)
                if blind:                                   # no NLOS label: quality always 1
                    for x in q.quality: q.quality[x] = 1.0
                n = swarm.n; t = np.zeros((n, n)); r = np.zeros((n, n))
                for (i, b), v in q.true_dist.items(): t[i, b] = t[b, i] = v; r[i, b] = r[b, i] = q.reported_dist[(i, b)]
                fast.REC['true'].append(t); fast.REC['rep'].append(r)
        S.RangingCycle = RC
    else: S.RangingCycle = fast.RC
    old = rec2.path; rec2.path = lambda o, x: p
    try: rec2.go((ov, s))
    finally: rec2.path = old

none = dict(ATTACK_PROFILE='none'); ramp = dict(ATTACK_PROFILE='ramp'); smart = dict(ATTACK_SOPHISTICATION='smart')
JOBS = []; add = lambda t, ov, seeds, nl=None: JOBS.extend((t, ov, s, nl) for s in seeds)
A = range(1, 21)
for nl, nm in (((.1, .5, 0), 'mid'), ((.3, 1., 0), 'strong'), ((.3, 1., 1), 'strongblind')):
    for a, o in (('none', none), ('stair', {}), ('smartramp', RAMP)): add(f'nlos_{nm}_{a}', o, A, nl)
for t, o in (('none', none), ('stair', {}), ('ramp', ramp), ('smartramp', RAMP), ('fict', FICT)): add('new_' + t, o, range(41, 61))
for at in (7, 14):
    add(f'att{at}_stair', dict(ATTACKER=at), A); add(f'att{at}_smartramp', {**RAMP, 'ATTACKER': at}, A)
for h in (6., 9., 18., 25.): add(f'fict_{h:g}', {**FICT, 'HEARING_RANGE_M': h}, range(1, 11))
add('common', {**RAMP, 'N_VICTIMS': 14}, A)
for so in ('smart', 'naive'):
    for c in (.1, .25, .5, 1., 1.5, 2.):
        add(f'ceil_{so}_{c:g}', dict(ATTACK_MAGNITUDE_M=c, ATTACK_STEP_SIZE_M=min(1.2, c), **(smart if so == 'smart' else {})), A)

if __name__ == '__main__':
    os.makedirs(NEW, exist_ok=True); J = [j for j in JOBS if len(sys.argv) < 2 or j[0] in sys.argv[1:]]
    t = time.time(); print(len(J), 'runs', flush=True)
    with Pool(2, maxtasksperchild=40) as p:
        for i, _ in enumerate(p.imap(go, J), 1):
            if i % 20 == 0: print(i, round(time.time() - t), 's', J[i - 1][0], flush=True)
    print('DONE', round(time.time() - t), 's')
