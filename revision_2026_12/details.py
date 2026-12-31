"""Single numbers in the text: neighbors and witnesses, near-rigid formation, fictitious point, CUSUM sensitivity."""
from common import *
R = base({}, 20); iu = np.triu_indices(15, 1)
print('largest standard deviation of a true distance over a run: %.3f m' % max(r['true'].std(0)[iu].max() for r in R))
for h in (6., 9., 12., 18., 25.):
    heard, w = [], []
    for r in R:
        H = (r['true'].mean(0) < h) & ~np.eye(15, dtype=bool); heard.append(H.sum(1)); w += [(H[i] & H[j]).sum() for i, j in zip(*iu) if H[i, j]]
    print('hearing range %g m: %.1f drones heard, largest %d; exchanges with a potential witness %.0f%%' % (h, np.mean(heard), np.max(heard), 100 * np.mean(np.array(w) >= 1)))
F = new('fict_25'); named, not_named = [], []
for r in F:
    d = decl(evidence(r)); a = int(r['attacker']); b = np.abs((r['rep'][-20:] - r['true'][-20:]).mean(0)[:, a])
    for i in range(15):
        if i != a: (named if d[i, a] >= 0 else not_named).append(b[i])
print('fictitious point, 25 m: %d drones do not name the attacker, own bias median %.2f m, max %.2f m; others median %.2f m' % (len(not_named), np.median(not_named), max(not_named), np.median(named)))
X = [r for t in ('fict_6', 'fict_9', 'fict_18', 'fict_25') for r in new(t)] + base(FICT, 10)
print('largest Layer 2 score of the attacker: %.3f m^2; of any drone before onset: %.3f m^2' % (max(np.delete(r['d'][:, :, int(r['attacker'])], int(r['attacker']), 1).max() for r in X), max(r['d'][:ONSET].max() for r in X)))
rng = np.random.default_rng(1); n = 20000
for shift in (.5, 1.):
    cal = np.abs(rng.standard_normal((n, 40))).mean(1); z = np.maximum(.3, 1.5 * cal); g = np.zeros(n); hit = np.zeros(n, bool)
    for _ in range(190): g = np.maximum(0, .98 * g + rng.standard_normal(n) + shift - z); hit |= g > 5
    print('CUSUM, shift of %.1f standard deviations: alarm within 190 updates in %.0f%%' % (shift, 100 * hit.mean()))
