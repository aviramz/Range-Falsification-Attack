"""Table 11 (fictitious point: naming and integrity), closed-loop counts, and Table S12, from the released results."""
import json, os, collections, numpy as np
B = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results_sim')
J = lambda p: json.load(open(os.path.join(B, p))); L = lambda p: [json.loads(l) for l in open(os.path.join(B, p))]
nav = {r[0]: np.array(r[1], float) for r in ((x[0], [[v if v is not None else np.nan for v in y] for y in x[1]]) for x in J('fictitious_replays/nav.json'))}
def exceeds(run, al):
    o = nav[run]; k = np.where((o[:, 0] >= 0) & (o[:, 1] > al))[0]; return o[k[0], 0]
print('Table 11: N, attacker and equation, Layer 1 terms | named | first per run | in time for 0.5, 1, 1.4 m | median delay at 1 m | false accusations')
for n in (6, 12):
    g = collections.defaultdict(list)
    for r in J(f'fictitious_replays/out_n{n}.json'): g[r['v'], r['l1']].append(r)
    for (v, l1), R in g.items():
        x = [(t, r['run']) for r in R for t in r['det'].values()]; ok = [(t, k) for t, k in x if t is not None]
        print(n, '%-10s' % v, 'full    ' if l1 else 'proposed', f'| {len(ok)}/{len(x)} |', [round(min(t for t in r['det'].values() if t is not None), 1) for r in R], '|', [int(sum(t <= exceeds(k, a) for t, k in ok)) for a in (.5, 1., 1.4)], '| %.1f |' % np.median([max(0, t - exceeds(k, 1.)) for t, k in ok]), sum(len(r['fp']) for r in R))
print('\nClosed-loop model: label, broken / runs, time to break after onset (min, median, max)'); g = collections.defaultdict(list)
for r in L('consequence_model/sweep_d1.jsonl'):
    k = r['job']['label'].split('|'); g[(k[0], k[3]) if len(k) > 3 else (k[0], 'no attack')].append(r['time_to_failure_s'])
for k, v in g.items():
    b = [t - 20 for t in v if t is not None]  # the attack starts at 20 s; print(*k, f'{len(b)}/{len(v)}', '%.1f %.1f %.1f' % (min(b), np.median(b), max(b)) if b else '')
print('\nTable S12: run, break (s), largest shape error (m), smallest separation (m)')
for n in (6, 12):
    for h in L(f'crazysim_analysis/harm_n{n}.jsonl'): print(h['run'], h['t_shape_rms_gt_1m'], round(h['shape_rms_max_post'], 2), h['min_sep_post'])
