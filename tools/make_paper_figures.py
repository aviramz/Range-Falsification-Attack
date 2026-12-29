"""Regenerate every evaluation figure of the paper (paper/Figures/eval_*.png)
from a results directory of evaluate.py sweeps (default: results_sim/stageA).

    python tools/make_paper_figures.py [RESULTS_DIR] [OUT_DIR]

Latency is in cycles FROM ATTACK ONSET (*_latency_cycles). Real time uses the
paper's sequential schedule (N(N-1)/2 slots x 10 ms, Sec. 2.2) and, for
comparison, an interleaved DS-TWR schedule (radio-anchored timing of an
independent interleaved implementation; imported from ranging-stack's
simulator.core.uwb_protocol when available, else the recorded values below).
"""
from __future__ import annotations
import csv, math, os, sys, statistics as st, collections
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = sys.argv[1] if len(sys.argv) > 1 else "results_sim/stageA"
OUT = sys.argv[2] if len(sys.argv) > 2 else "paper/Figures"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 12})

# interleaved schedule cycle [s] (radio-anchored timing), recorded Oct 26, 2026
INTERLEAVED_FALLBACK = {4: 0.0295, 6: 0.0505, 8: 0.0755, 10: 0.1045, 12: 0.1375, 14: 0.1745,
                        16: 0.2155, 18: 0.2605, 20: 0.3095}
def interleaved_cycle_s(n):
    try:
        sys.path.insert(0, os.environ.get("RANGING_ROOT", "./ranging"))
        from simulator.core.uwb_protocol import ProtocolTiming
        return ProtocolTiming.preset("anchored", n).cycle_s
    except Exception:
        return INTERLEAVED_FALLBACK[n]

def f(x):
    try:
        v = float(x); return None if math.isnan(v) else v
    except (TypeError, ValueError):
        return None

def load(sweep):
    return list(csv.DictReader(open(os.path.join(RES, sweep, "raw_results.csv"))))

def agg(rows, key, field):
    g = collections.OrderedDict()
    for r in rows:
        g.setdefault(r[key], []).append(f(r[field]))
    out = {}
    for k, v in g.items():
        v = [x for x in v if x is not None]
        out[k] = (st.mean(v) if v else float("nan"),
                  1.96 * st.stdev(v) / math.sqrt(len(v)) if len(v) > 1 else 0.0)
    return out

def fp_rate(rows, key):
    g = collections.OrderedDict()
    for r in rows:
        g.setdefault(r[key], []).append(r)
    return {k: 100 * st.mean(float(r["n_false_positives"]) for r in rs) /
               ((int(rs[0]["n_others"])) * (int(rs[0]["n_others"]) - 1)) for k, rs in g.items()}

def finish(fig, title, foot, name):
    fig.suptitle(title, fontsize=11)
    fig.text(0.01, 0.01, foot, fontsize=9, color="#666666")
    fig.tight_layout(rect=(0, 0.05, 1, 0.92))
    fig.savefig(os.path.join(OUT, name), dpi=150)
    plt.close(fig)
    print("wrote", name)

# ---- Fig: connectivity ----
r = load("connectivity"); cov = agg(r, "HEARING_RANGE_M", "coverage"); fpr = fp_rate(r, "HEARING_RANGE_M")
xs = [float(k) for k in cov]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.8))
a1.errorbar(xs, [cov[k][0] for k in cov], [cov[k][1] for k in cov], marker="o", color="#2ca02c", capsize=3, lw=2)
a1.set_ylim(0, 1.05); a1.set_xlabel("Hearing range (m)"); a1.set_ylabel("Detection coverage"); a1.set_title("Coverage vs. connectivity")
a2.plot(xs, [fpr[k] for k in fpr], marker="s", color="#ff7f0e", lw=2)
a2.set_ylim(0, max(fpr.values()) * 1.15); a2.set_xlabel("Hearing range (m)")
a2.set_ylabel("False-positive rate (%)\nof (N-1)(N-2)=182 possible pairs"); a2.set_title("False-positive rate vs. connectivity")
finish(fig, "Connectivity sweep: coverage rises with hearing range, but so does the false-positive rate (20 seeds, N=15, 250 cycles)",
       f"Default (12 m): coverage {cov['12.0'][0]:.2f}, FP rate {fpr['12.0']:.1f}%. Full connectivity (25 m): coverage {cov['25.0'][0]:.2f}, FP rate {fpr['25.0']:.1f}%.",
       "eval_connectivity.png")

# ---- Fig: N trade-off and latency ----
r = load("n_drones"); cov = agg(r, "N", "coverage"); fpr = fp_rate(r, "N"); lat = agg(r, "N", "mean_latency_cycles")
Ns = [int(k) for k in cov]
fig, a = plt.subplots(figsize=(7, 4.6))
a.errorbar(Ns, [100 * cov[k][0] for k in cov], [100 * cov[k][1] for k in cov], marker="o", lw=2, capsize=3, label="Coverage")
a.plot(Ns, [fpr[k] for k in fpr], marker="s", lw=2, label="False-positive rate of (N-1)(N-2) pairs")
a.set_xlabel("Swarm size N"); a.set_ylabel("%"); a.set_ylim(0, 105); a.legend(); a.grid(alpha=.3)
finish(fig, "Coverage and false-positive rate vs. swarm size (12 m hearing range, 10 seeds, 250 cycles)",
       f"N=4: coverage {100*cov['4'][0]:.0f}%, FP rate {fpr['4']:.1f}%. N=20: coverage {100*cov['20'][0]:.0f}%, FP rate {fpr['20']:.1f}%.",
       "eval_n_tradeoff.png")
seq = [lat[k][0] * int(k) * (int(k) - 1) / 2 * 0.010 for k in lat]
ilv = [lat[k][0] * interleaved_cycle_s(int(k)) for k in lat]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.8))
a1.errorbar(Ns, [lat[k][0] for k in lat], [lat[k][1] for k in lat], marker="o", lw=2, capsize=3)
a1.set_xlabel("Swarm size N"); a1.set_ylabel("Detection latency from onset (cycles)"); a1.set_title("In cycles")
a2.plot(Ns, seq, marker="o", lw=2, color="#d62728", label="sequential, N(N-1)/2 x 10 ms")
a2.plot(Ns, ilv, marker="s", lw=2, color="#1f77b4", label="interleaved DS-TWR schedule")
a2.set_xlabel("Swarm size N"); a2.set_ylabel("Detection latency (s)"); a2.set_title("In real time"); a2.legend(fontsize=9)
finish(fig, "Detection latency from attack onset, in cycles and in real time (mean over detecting drones)",
       f"N=15 default: ~{lat['14'][0]:.0f}-{lat['16'][0]:.0f} cycles. N=20: {lat['20'][0]:.0f} cycles = {seq[-1]:.0f} s sequential, {ilv[-1]:.0f} s interleaved.",
       "eval_detection_latency.png")

# ---- Fig: robust vs plain ----
r = load("robust_vs_plain"); cov = agg(r, "LAYER2_MODE", "coverage"); fpr = fp_rate(r, "LAYER2_MODE")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(8, 4))
a1.bar(list(fpr), list(fpr.values()), color=["#999999", "#2ca02c"]); a1.set_ylabel("False-positive rate (%)")
for i, v in enumerate(fpr.values()): a1.text(i, v + 0.3, f"{v:.1f}%", ha="center")
a2.bar(list(cov), [v[0] for v in cov.values()], yerr=[v[1] for v in cov.values()], color=["#999999", "#2ca02c"], capsize=4)
a2.set_ylim(0, 1); a2.set_ylabel("Detection coverage")
finish(fig, "Layer 2: plain vs. robust (IRLS, Tukey) MDS (20 seeds, N=15, 250 cycles)",
       f"FP rate {fpr['plain']:.1f}% -> {fpr['robust']:.1f}%; coverage {cov['plain'][0]:.2f} vs {cov['robust'][0]:.2f}.",
       "eval_robust_vs_plain.png")

# ---- Fig: N x connectivity heatmap, all drones vs. bystanders only ----
# from review_analysis/swarm_size_victims.py (adds N=20 with 6 victims)
g = collections.defaultdict(list)
with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "review_analysis", "results", "swarm_size_victims.csv")) as fh:
    for x in csv.DictReader(fh): g[(int(x["N"]), int(x["N_VICTIMS"]), x["level"])].append(x)
rows, levels = [(10, 3), (20, 3), (20, 6)], ["sparse", "medium", "dense"]
with plt.rc_context({"font.size": 10}):
    fig, axs = plt.subplots(1, 2, figsize=(7, 2.9), constrained_layout=True)
    for k, (a, col, title) in enumerate(zip(axs, ("coverage", "bystander_coverage"), ("All drones", "Without the direct victims"))):
        M = [[st.mean(float(x[col]) for x in g[(n, v, l)]) for l in levels] for n, v in rows]
        im = a.imshow(M, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
        a.set_xticks(range(3)); a.set_xticklabels(levels); a.set_yticks(range(3))
        a.set_yticklabels([f"N={n}, {v} victims" for n, v in rows] if k == 0 else [""] * 3); a.set_title(title, fontsize=12)
        for i, row in enumerate(M):
            for j, v in enumerate(row): a.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=14)
    fig.colorbar(im, ax=axs, label="coverage")
    fig.savefig(os.path.join(OUT, "eval_interaction_heatmap.png"), dpi=200); plt.close(fig)

# ---- Fig: smart attacker x witness ----
r = load("smart_attacker_witness")
g = collections.OrderedDict()
for x in r: g.setdefault((x["ATTACK_SOPHISTICATION"], x["LAYER3_USE_WITNESS"]), []).append(float(x["victim_coverage"]))
labels = [f"{s}\nwitness {'on' if w == 'True' else 'off'}" for s, w in g]
m = [st.mean(v) for v in g.values()]; c = [1.96 * st.stdev(v) / math.sqrt(len(v)) for v in g.values()]
fig, a = plt.subplots(figsize=(7, 4.4))
a.bar(labels, m, yerr=c, capsize=5, color=["#1f77b4", "#1f77b4", "#d62728", "#2ca02c"])
for i, v in enumerate(m): a.text(i, v + 0.04, f"{v:.2f}", ha="center")
a.set_ylim(0, 1.15); a.set_ylabel("Victim coverage")
finish(fig, "Attacker sophistication x third-party witness check (ramp profile, 20 seeds, N=15)", "Smart = self-consistent fabrication of the raw DS-TWR components.",
       "eval_witness.png")

# ---- Fig: fictitious point ----
r = load("fictitious_point")
g = collections.defaultdict(list)
for x in r: g[(float(x["HEARING_RANGE_M"]), x["USE_WITNESS_RESIDUAL_GATE"])].append(x)
hs = sorted({k[0] for k in g})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.6))
for gate, col, lab in (("False", "#d62728", "gate off"), ("True", "#2ca02c", "gate on")):
    m = [st.mean(float(x["coverage"]) for x in g[(h, gate)]) for h in hs]
    c = [1.96 * st.stdev([float(x["coverage"]) for x in g[(h, gate)]]) / math.sqrt(len(g[(h, gate)])) for h in hs]
    a1.errorbar(hs, m, c, marker="o", lw=2, capsize=3, color=col, label=lab)
a1.set_ylim(0, 1.05); a1.set_xlabel("Hearing range (m)"); a1.set_ylabel("Coverage"); a1.legend(); a1.set_title("Witness-residual gate")
mx = [max((f(x["max_layer2_delta_attacker"]) or 0.0) for x in g[(h, "False")]) for h in hs]
a2.plot(hs, mx, marker="s", lw=2, label="max over seeds")
a2.axhline(0.5, color="gray", ls="--", label="EVIDENCE_DELTA_CAP = 0.5")
a2.set_xlabel("Hearing range (m)"); a2.set_ylabel("Max Layer-2 delta for the attacker"); a2.set_title("Layer 2's evidence"); a2.legend(fontsize=9)
finish(fig, "Fictitious-point + smart attacker: Layer 2 blind spot and the witness-residual gate (10 seeds, N=15, 250 cycles)",
       "Gate calibrated under the null (k_w = 0.7 m, h_w = 4 m); witnesses on every link.", "eval_fictitious_point.png")
