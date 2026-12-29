"""Stage A per-fix ablation (ranging-stack cross-check): which fix moves which number.
Writes RESULTS/ablation/raw_results.csv and summary.md."""
import os, sys, csv, statistics as st, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import evaluate as E
out = os.path.join(sys.argv[1], "ablation"); os.makedirs(out, exist_ok=True)
workers = int(sys.argv[2]) if len(sys.argv) > 2 else 8
PAPER = dict(LAYER3_ALL_PAIRS=False, EVIDENCE_AGG_MODE="paper", WITNESS_RESIDUAL_K=0.15, WITNESS_RESIDUAL_H=3.0)
VARIANTS = {"paper": PAPER,
            "B2 only (all-pair L3/witness + gate calibration)": {**PAPER, "LAYER3_ALL_PAIRS": True, "WITNESS_RESIDUAL_K": 0.7, "WITNESS_RESIDUAL_H": 4.0},
            "B3 only (attributed aggregate)": {**PAPER, "EVIDENCE_AGG_MODE": "attributed"},
            "stage A (all fixes)": {}}
SCEN = {"default (N=15, staircase)": ({}, 20), "N=4": (dict(N=4), 20), "no attack": (dict(ATTACK_PROFILE="none"), 20),
        "fictitious point, smart, gate on": (dict(ATTACK_PROFILE="fictitious_point", ATTACK_SOPHISTICATION="smart", USE_WITNESS_RESIDUAL_GATE=True), 10)}
jobs, tags = [], []
for v, vo in VARIANTS.items():
    for s, (so, ns) in SCEN.items():
        for seed in range(1, ns + 1):
            jobs.append(({**vo, **so}, seed)); tags.append((v, s))
res = E._run_batch(jobs, cycles=250, workers=workers, label="ablation")
keys = ["coverage", "n_false_positives", "mean_latency_cycles", "n_pre_onset_declarations"]
with open(os.path.join(out, "raw_results.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["variant", "scenario", "seed"] + keys)
    for (v, s), (o, seed), r in zip(tags, jobs, res):
        w.writerow([v, s, seed] + [r[k] for k in keys])
lines = ["| variant | scenario | coverage | FP mean | FP rate | latency from onset (cycles) | pre-onset declarations |", "|---|---|---|---|---|---|---|"]
for v in VARIANTS:
    for s, (so, ns) in SCEN.items():
        rs = [r for (vv, ss), r in zip(tags, res) if vv == v and ss == s]
        n = rs[0]["n_others"] + 1
        lat = [r["mean_latency_cycles"] for r in rs if r["mean_latency_cycles"] is not None]
        fp = st.mean(r["n_false_positives"] for r in rs)
        lines.append(f"| {v} | {s} | {st.mean(r['coverage'] for r in rs):.2f} | {fp:.1f} | {100*fp/((n-1)*(n-2)):.1f}% | "
                     f"{(st.mean(lat) if lat else float('nan')):.1f} | {sum(r['n_pre_onset_declarations'] for r in rs)} |")
open(os.path.join(out, "summary.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
