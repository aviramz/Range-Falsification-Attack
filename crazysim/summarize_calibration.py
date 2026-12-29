"""Summarise detector calibration files (published vs recalibrated) against harm.
    python crazysim/summarize_calibration.py HARM_JSONL CAL_JSON [CAL_JSON ...]"""
import sys, json, collections, statistics as st
H = {}
for l in open(sys.argv[1]):
    r = json.loads(l); H[r["run"]] = r
for f in sys.argv[2:]:
    C = json.load(open(f))
    print(f"\n##### {f}: train {[t.split('/')[-1] for t in C['train']]}, test seeds {C['test']}, FP-free {len(C['fp_free'])}/{C['grid_size']}")
    print("chosen:", {k: (round(v, 5) if isinstance(v, float) else v) for k, v in (C["chosen"] or {}).items()})
    for name, rows in C["evaluation"].items():
        g = collections.defaultdict(list)
        for r in rows:
            g[r["run"].rsplit("_seed", 1)[0] + (" SMART" if r["smart"] else "")].append(r)
        print(f"  -- {name}")
        for k, rs in sorted(g.items()):
            if k.endswith("_none"):
                fa = sum(r["n_fp"] + r["n_declared_any"] for r in rs)
                nn = int(k.split("_")[0][1:]); n_pairs = (nn - 1) * (nn - 2) * len(rs)
                print(f"     {k:22s} held-out no-attack runs {len(rs)}: false declarations {fa} (honest pairs {sum(r['n_fp'] for r in rs)}/{n_pairs}, nominal attacker {sum(r['n_declared_any'] for r in rs)})")
                continue
            first, before, harmed, fp_before = [], 0, 0, 0
            for r in rs:
                lat = sorted(v for v in r["latency_s"].values() if v is not None and v >= 0)
                h = H.get(r["run"], {}).get("t_shape_rms_gt_1m")
                if lat: first.append(lat[0])
                if h is not None:
                    harmed += 1; before += bool(lat and lat[0] < h)
                if lat: fp_before += sum(t < lat[0] for t in r.get("fp_times", []))
                else: fp_before += len(r.get("fp_times", []))
            print(f"     {k:22s} cov {st.mean(r['coverage'] for r in rs):.2f} first det med {st.median(first) if first else float('nan'):.1f} s "
                  f"[{min(first) if first else '-'}-{max(first) if first else '-'}] pre-onset {sum(r['pre_onset'] for r in rs)} "
                  f"FP before 1st correct {fp_before} total FP {sum(r['n_fp'] for r in rs)} | det before break {before}/{harmed}")
