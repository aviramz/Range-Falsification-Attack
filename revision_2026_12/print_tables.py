"""Print Tables 3-6 of the paper from results/outcomes.json (needs no recordings)."""
import json, os
Z = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'outcomes.json')))
pc = lambda a, b: '%.0f' % (100 * a / b) if b else '--'
def cor(o): return '--' if not o['cor'] else '100' if o['cor'][0] >= 1 else '%.0f [%.0f-%.0f]' % tuple(100 * v for v in o['cor'])
def row(k):
    d, f = Z[k]['det'], Z[k]['full']; s = lambda o, q: pc(o['T'][q], sum(o['T'].values()))
    print('%-16s' % k, *['%4s' % s(d, q) for q in ('att', 'hon', 'tie', 'none')], '%-13s' % cor(d), '%4s' % pc(*d['vic']), '%4s' % pc(*d['by']), '%5s' % ('%.0f' % d['lat'] if d['lat'] else '--'), '|', *['%4s' % s(f, q) for q in ('att', 'hon', 'tie')], cor(f))
print('Table 3 (percent): attacker honest undecided none | correct | victims bystanders latency | full score: attacker honest undecided correct')
for k in ['hear6', 'hear9', 'hear12', 'hear18', 'hear25', 'V1', 'V2', 'V5', 'V8'] + [f'N{n}' for n in (4, 6, 8, 10, 12, 16, 20)] + ['constant', 'oscillating', 'intermittent', 'ramp', 'smartramp', 'att7_stair', 'att7_smartramp', 'att14_stair', 'att14_smartramp', 'new_stair', 'new_ramp', 'new_smartramp', 'new_fict']: row(k)
print('\nTable 4 (percent): accusing without attack P F | staircase correct P F | smart ramp correct P F')
acc = lambda k, r: '%.1f' % (100 * (1 - Z[k][r]['T']['none'] / sum(Z[k][r]['T'].values()))); c = lambda k, r: '%.0f' % (100 * Z[k][r]['cor'][0])
for l, a, b, d in (('0.06-0.25 m', 'none', 'hear12', 'smartramp'),) + tuple((l, f'nlos_{x}_none', f'nlos_{x}_stair', f'nlos_{x}_smartramp') for l, x in (('0.1-0.5 m', 'mid'), ('0.3-1 m', 'strong'), ('0.3-1 m, no label', 'strongblind'))):
    print('%-18s' % l, acc(a, 'det'), acc(a, 'full'), '|', c(b, 'det'), c(b, 'full'), '|', c(d, 'det'), c(d, 'full'))
print('\nTable 5 (percent): proposed naive victims bystanders | smart | full score, smart')
for b in ('0.1', '0.25', '0.5', '1', '1.5', '2', '3'):
    n, s = ('hear12', 'stair_init') if b == '3' else (f'ceil_naive_{b}', f'ceil_smart_{b}')
    print('%-5s' % b, pc(*Z[n]['det']['vic']), pc(*Z[n]['det']['by']), '|', pc(*Z[s]['det']['vic']), pc(*Z[s]['det']['by']), '|', pc(*Z[s]['full']['vic']), pc(*Z[s]['full']['by']))
print('\nTable 6: drones in range that accuse the attacker, median latency')
for l, k in (('smart ramp', 'smartramp'), ('smart ramp, no witness', 'smartramp_nowit'), ('common bias, cancelled', 'common_nowit'), ('common bias, visible', 'common'), ('fictitious, no witness, 12 m', 'fict_12_nowit'), ('fictitious, witness, 12 m', 'fict_12_nogate')) + tuple((f'fictitious, residual, {h} m', f'fict_{h}') for h in (6, 9, 12, 18, 25)):
    o = Z[k]['det']; x, y = o['vic'][0] + o['by'][0], o['vic'][1] + o['by'][1]; print('%-30s' % l, f'{x}/{y} = {pc(x, y)}%', o['lat'])
