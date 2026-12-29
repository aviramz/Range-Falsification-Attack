"""Paper tables (Sec. 8) and the hand-made figures (Fig. 4, 6, 7) from a
results directory of evaluate.py sweeps -- ranging-stack cross-check.

    python tools/make_tables.py RESULTS_DIR [OUT_DIR] [--ranging PATH]

RESULTS_DIR is outputs/eval (paper snapshot) or results_sim/<stage>.
Latency is reported in cycles FROM ATTACK ONSET (mean over detecting drones;
the snapshot's CSVs only have absolute detect times, converted here as
t/DT - onset). Real time = latency x cycle duration T_cyc(N) under three
schedules: the paper's N(N-1)/2 x 10 ms, and ranging-stack's interleaved schedule
(simulator.core.uwb_protocol.ProtocolTiming, presets "firmware" and
"anchored"). The simulator itself still advances DT = 0.15 s per cycle, so
these conversions only rescale cycle counts.
"""
from __future__ import annotations
import csv, json, math, os, sys, statistics as st, collections, argparse

DT, ONSET = 0.15, 60

def load_timing(ranging):
    sys.path.insert(0, ranging)
    try:
        from simulator.core.uwb_protocol import ProtocolTiming
        return lambda n, p: ProtocolTiming.preset(p, n).cycle_s
    except Exception as e:  # keep the tables usable without ranging-stack
        print(f"[make_tables] ranging-stack timing unavailable ({e}); paper slots only", file=sys.stderr)
        return None

def f(x):
    try:
        v = float(x); return None if math.isnan(v) else v
    except (TypeError, ValueError):
        return None

def ci(v):
    v = [x for x in v if x is not None]
    if not v: return float("nan"), float("nan")
    m = st.mean(v); return m, (1.96 * st.stdev(v) / math.sqrt(len(v)) if len(v) > 1 else 0.0)

def latency(r, kind=""):
    k = {"": "mean_latency_cycles", "victim": "mean_victim_latency_cycles",
         "bystander": "mean_bystander_latency_cycles"}[kind]
    if k in r and r[k] != "":
        return f(r[k])
    # snapshot CSVs have no victim-only detect time: no fallback for victims
    # (the all-drone mean would be a different quantity)
    old = {"": "mean_detect_time_s", "victim": None,
           "bystander": "mean_bystander_detect_time_s"}[kind]
    if old is None:
        return None
    t = f(r.get(old)); return None if t is None else t / DT - ONSET

def group(rows, keys):
    g = collections.OrderedDict()
    for r in rows: g.setdefault(tuple(r[k] for k in keys), []).append(r)
    return g

def table(rows, keys, cov="coverage", lat_kind="", timing=None):
    out = []
    for k, rs in group(rows, keys).items():
        n = int(rs[0]["n_others"]) + 1
        c, cc = ci([f(r[cov]) for r in rs])
        l, lc = ci([latency(r, lat_kind) for r in rs])
        fp, _ = ci([f(r["n_false_positives"]) for r in rs])
        pre = sum(int(r.get("n_pre_onset_declarations") or 0) for r in rs) if "n_pre_onset_declarations" in rs[0] else None
        row = dict(key="/".join(k), seeds=len(rs), N=n, coverage=c, coverage_ci=c and cc,
                   latency_cycles=l, latency_ci=lc, fp=fp, fp_rate=100 * fp / ((n - 1) * (n - 2)),
                   pre_onset_declarations=pre)
        row["t_paper_s"] = l * n * (n - 1) / 2 * 0.010
        if timing:
            row["t_ranging_fw_s"] = l * timing(n, "firmware")
            row["t_ranging_anch_s"] = l * timing(n, "anchored")
        out.append(row)
    return out

def md(title, rows):
    cols = [c for c in rows[0] if c not in ("N",)] if rows else []
    s = [f"### {title}", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        s.append("| " + " | ".join(f"{r[c]:.3g}" if isinstance(r[c], float) else str(r[c]) for c in cols) + " |")
    return "\n".join(s) + "\n"

SPECS = [  # (paper item, sweep dir, group keys, coverage field, latency kind)
    ("Table 1 connectivity", "connectivity", ["HEARING_RANGE_M"], "coverage", ""),
    ("Table 2 victims", "n_victims", ["N_VICTIMS"], "coverage", ""),
    ("Table 3 swarm size", "n_drones", ["N"], "coverage", ""),
    ("Table 4 step size", "attack_magnitude", ["ATTACK_STEP_SIZE_M"], "coverage", ""),
    ("Table 5 N x connectivity", "n_connectivity_interaction", ["N", "HEARING_RANGE_M"], "coverage", ""),
    ("Table 6 profile (bystanders)", "attack_profile", ["ATTACK_PROFILE"], "bystander_coverage", "bystander"),
    ("Table 7 sophistication x witness (victims)", "smart_attacker_witness", ["ATTACK_SOPHISTICATION", "LAYER3_USE_WITNESS"], "victim_coverage", "victim"),
    ("Table 8 fictitious point", "fictitious_point", ["HEARING_RANGE_M", "USE_WITNESS_RESIDUAL_GATE"], "coverage", ""),
    ("Fig 4 robust vs plain", "robust_vs_plain", ["LAYER2_MODE"], "coverage", ""),
]

def figures(res, out, timing):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    p = os.path.join(res, "n_drones", "raw_results.csv")
    if os.path.exists(p):
        t = table(list(csv.DictReader(open(p))), ["N"], timing=timing)
        Ns = [r["N"] for r in t]
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.errorbar(Ns, [100 * r["coverage"] for r in t], [100 * r["coverage_ci"] for r in t], marker="o", label="coverage (%)")
        ax.plot(Ns, [r["fp_rate"] for r in t], marker="s", label="false-positive rate (% of (N-1)(N-2))")
        ax.set_xlabel("N"); ax.set_ylabel("%"); ax.legend(); ax.grid(alpha=.3)
        fig.tight_layout(); fig.savefig(os.path.join(out, "fig6_n_tradeoff.png"), dpi=150); plt.close(fig)
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
        a1.errorbar(Ns, [r["latency_cycles"] for r in t], [r["latency_ci"] for r in t], marker="o")
        a1.set_xlabel("N"); a1.set_ylabel("latency from onset (cycles)"); a1.grid(alpha=.3)
        a2.plot(Ns, [r["t_paper_s"] for r in t], marker="o", label="paper: N(N-1)/2 x 10 ms")
        if timing:
            a2.plot(Ns, [r["t_ranging_fw_s"] for r in t], marker="^", label="ranging-stack firmware schedule")
            a2.plot(Ns, [r["t_ranging_anch_s"] for r in t], marker="s", label="ranging-stack radio-anchored")
        a2.set_xlabel("N"); a2.set_ylabel("latency (s)"); a2.legend(); a2.grid(alpha=.3)
        fig.tight_layout(); fig.savefig(os.path.join(out, "fig7_detection_latency.png"), dpi=150); plt.close(fig)
    p = os.path.join(res, "robust_vs_plain", "raw_results.csv")
    if os.path.exists(p):
        t = table(list(csv.DictReader(open(p))), ["LAYER2_MODE"])
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(8, 3.5))
        a1.bar([r["key"] for r in t], [r["fp_rate"] for r in t]); a1.set_ylabel("false-positive rate (%)")
        a2.bar([r["key"] for r in t], [r["coverage"] for r in t], yerr=[r["coverage_ci"] for r in t]); a2.set_ylabel("coverage")
        fig.tight_layout(); fig.savefig(os.path.join(out, "fig4_robust_vs_plain.png"), dpi=150); plt.close(fig)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results"); ap.add_argument("out", nargs="?")
    ap.add_argument("--ranging", default=os.environ.get("RANGING_ROOT", "./ranging"))
    a = ap.parse_args()
    out = a.out or a.results; os.makedirs(out, exist_ok=True)
    timing = load_timing(a.ranging)
    doc, js = [f"# Tables from {a.results}\n\nLatency = cycles from attack onset (cycle {ONSET}); t_* = latency x T_cyc(N).\n"], {}
    for title, d, keys, cov, lk in SPECS:
        p = os.path.join(a.results, d, "raw_results.csv")
        if not os.path.exists(p): continue
        t = table(list(csv.DictReader(open(p))), keys, cov, lk, timing)
        doc.append(md(title, t)); js[title] = t
    open(os.path.join(out, "tables.md"), "w").write("\n".join(doc))
    json.dump(js, open(os.path.join(out, "tables.json"), "w"), indent=1)
    figures(a.results, out, timing)
    print("\n".join(doc))

if __name__ == "__main__":
    main()
