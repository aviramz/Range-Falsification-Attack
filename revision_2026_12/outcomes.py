"""Tables 3-6: outcome per drone for every configuration. Writes results/outcomes.json.
det = proposed rule, full = full score, th1 / th05 = proposed rule with threshold 1 / 0.5."""
import json, os
from common import *
import runs
RULES = dict(det={}, full=dict(off=()), th1=dict(th=1.), th05=dict(th=.5)); RES = {}
def add(tag, R, rules=('det', 'full'), **k):
    RES[tag] = {r: outcomes(R, **{**k, **RULES[r]}) for r in rules}; print(tag, {r: v['T'] for r, v in RES[tag].items()}, flush=True)
for h in (6., 9., 12., 18., 25.): add(f'hear{h:g}', base({} if h == 12 else {'HEARING_RANGE_M': h}, 20))
for v in (1, 2, 3, 5, 8): add(f'V{v}', base({} if v == 3 else {'N_VICTIMS': v}, 20))
for n in (4, 6, 8, 10, 12, 14, 16, 18, 20): add(f'N{n}', base({'N': n}, 10))
for p, k in (('none', 20), ('constant', 10), ('ramp', 20), ('oscillating', 10), ('intermittent', 10)): add(p, base({'ATTACK_PROFILE': p}, k))
R = base(RAMP, 20); add('smartramp', R); add('smartramp_nowit', R, wit=False)
R = base(FICT, 10); add('fict_12', R); R = without_residual(R); add('fict_12_nogate', R); add('fict_12_nowit', R, wit=False)
add('stair_init', base({}, 20), mode='init')
for t in dict.fromkeys(j[0] for j in runs.JOBS):
    R = new(t); add(t, R, ('det', 'full', 'th1', 'th05') if t.startswith(('nlos', 'new')) else ('det', 'full'))
    if t.startswith('fict'): add(t + '_nogate', without_residual(R))
    if t in ('common', 'new_smartramp'): add(t + '_nowit', R, wit=False)
json.dump(RES, open(os.path.join(RESULTS, 'outcomes.json'), 'w'), default=float, indent=1)
