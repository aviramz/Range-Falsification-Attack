"""Which evidence term drives false declarations on a no-attack run?
    python crazysim/fp_breakdown.py RUN_DIR PARAMS_JSON"""
import sys, os, json, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trace_detect as T, detection as Dm
run, params = sys.argv[1], json.loads(sys.argv[2])
tot = collections.Counter(); cnt = collections.Counter(); hist = collections.defaultdict(list); flags = collections.Counter()
orig = Dm.EvidenceTracker.accumulate
def acc(self, j, layer1_alarm, delta_j, layer3_flag, layer1_level=0.0, swarm_avg_level=None,
        layer3_witness_flag=False, layer3_witness_residual_flag=False):
    before = j in self.declared_compromised
    dc = min(max(delta_j, 0.0), self.delta_cap)
    terms = dict(L1=self.lambda1 * layer1_alarm, L2=self.lambda2 * dc,
                 cooc=self.kappa_cooccurrence * max(layer1_level - self.cooc_level_floor, 0) * dc,
                 L3=self.lambda3 * layer3_flag, wit=self.lambda3_witness * layer3_witness_flag,
                 agg=self.lambda_agg * self._agg_excess * self._agg_share.get(j, 0.0))
    if not before:
        tot.update(terms); cnt["n"] += 1; hist[(id(self), j)].append(terms)
    out = orig(self, j, layer1_alarm, delta_j, layer3_flag, layer1_level, swarm_avg_level, layer3_witness_flag, layer3_witness_residual_flag)
    if not before and j in self.declared_compromised:
        c = collections.Counter()
        for x in hist[(id(self), j)][-200:]: c.update(x)
        cnt["decl"] += 1
        for k, v in c.items(): cnt["last200_" + k] += v
    return out
gorig = Dm.PerLinkGate.update
def gupd(self, nis, z):
    gorig(self, nis, z); flags["n"] += 1
    for f in ("instant_flag", "sequential_flag", "magnitude_flag", "ramp_flag"): flags[f] += getattr(self, f)
Dm.EvidenceTracker.accumulate = acc; Dm.PerLinkGate.update = gupd
T.EvidenceTracker = Dm.EvidenceTracker; T.PerLinkGate = Dm.PerLinkGate
t_from = float(os.environ.get("RFS_CAL_TFROM", "10"))
wit_tol = float(os.environ.get("RFS_WIT_TOL", "1.0"))
coll = collections.defaultdict(list)
orig_replay_stats = None
r = T.replay(run, l3_corr="initiator", delta=0.02, wit_tol=wit_tol, params=params, t_from=t_from)
s = r["stats_mean_p99_n"]
print("witness err honest (mean, p99 signed, n)", s.get("witness_err_honest"), "| L3 disc honest", s.get("l3_disc_honest"))
print("params", params)
print("declarations", cnt["decl"], "FP pairs", len(r["false_positives"]), "first FP times", r["fp_times_after_onset_s"][:5])
print("L1 sub-flag rates", {k: round(v / flags["n"], 4) for k, v in flags.items() if k != "n"})
print("mean evidence per subject-cycle", {k: round(v / max(1, cnt["n"]), 5) for k, v in tot.items()})
print("evidence in the 200 cycles before each declaration, mean", {k[8:]: round(v / max(1, cnt["decl"]), 2) for k, v in cnt.items() if k.startswith("last200_")})
