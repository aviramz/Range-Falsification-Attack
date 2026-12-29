"""Recalibrate the paper detector for ranging-stack's environment on NO-ATTACK CrazySim
traces (training seeds only), then evaluate published vs recalibrated on
held-out no-attack seeds and on every attack run of the same N.

    python crazysim/calibrate_detector.py CAMPAIGN_DIR N TRAIN_SEEDS TEST_SEEDS OUT_JSON [WORKERS]

Selection uses training no-attack runs only (no attack data): among settings
with zero declarations on every training run, take the most sensitive by a
fixed order -- lowest Theta, then lowest CUSUM h, then lowest magnitude h,
then longest evidence half-life, then ranging-stack's own process noise
(sigma_a = 0.35 m/s^2 -> q = 0.1225) before the larger q."""
import os, sys, json, itertools, glob
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trace_detect as T

PUBLISHED = dict(T.PAPER_PARAMS)
CYC_S = {6: 0.0505, 12: 0.1375}      # ranging-stack anchored cycle (firmware SITL timing)


def grid(n):
    # RFS_CAL_GRID=small: q and the magnitude threshold fixed at the values every
    # N=6 train/test split selected (0.3, 20); used for N=12 (replays ~10x heavier)
    small = os.environ.get("RFS_CAL_GRID") == "small"
    out = []
    for q, h, leak, hmag, half, theta in itertools.product(
            [0.3] if small else [0.1225, 0.3], [5.0, 10.0, 20.0], [0.98, 0.95],
            [20.0] if small else [20.0, 40.0], [None, 20.0, 5.0], [3.0, 6.0]):
        decay = 1.0 if half is None else 0.5 ** (CYC_S[n] / half)
        out.append(dict(ekf_q=q, cusum_h=h, cusum_leak=leak, mag_h=hmag, decay=decay, theta=theta,
                        half_life_s=half))
    return out


def sens_key(g):
    return (g["theta"], g["cusum_h"], g["mag_h"], -(g["half_life_s"] or 1e9), g["ekf_q"], -g["cusum_leak"])


def replay(args):
    run, params, smart = args
    p = {k: v for k, v in params.items() if k != "half_life_s"}
    # detector armed RFS_CAL_TFROM s into the flight (default 10 s; N=12 uses 15 s = 7 s after guidance
    # start, once the formation has settled -- witness transients while it converges, see report)
    t_from = float(os.environ.get("RFS_CAL_TFROM", "10"))
    r = T.replay(run, smart=smart, l3_corr="initiator", delta=0.02, wit_tol=1.0, params=p, t_from=t_from)
    return dict(run=os.path.basename(run), smart=smart, coverage=r["coverage"], pre_onset=r["pre_onset"],
                n_fp=len(r["false_positives"]), fp_times=r["fp_times_after_onset_s"], latency_s=r["detect_latency_s"],
                n_declared_any=sum(v is not None for v in r["detect_latency_s"].values()),
                attack_modes=r["attack_modes"], profile=r["profile"])


if __name__ == "__main__":
    camp, n, train, test, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
    workers = int(sys.argv[6]) if len(sys.argv) > 6 else 8
    train = [int(x) for x in train.split(",")]; test = [int(x) for x in test.split(",")]
    runs = lambda cfg, seeds: [os.path.join(camp, f"n{n}_{cfg}_seed{s}") for s in seeds
                               if os.path.exists(os.path.join(camp, f"n{n}_{cfg}_seed{s}", "trace.jsonl"))]
    tr = runs("none", train)
    G = grid(n)
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(replay, [(r, g, False) for g in G for r in tr]))
        k = 0; fp_free = []
        for g in G:
            rr = res[k:k + len(tr)]; k += len(tr)
            # no-attack run: ANY declaration (incl. of the nominal attacker) is a false alarm
            if all(x["n_fp"] == 0 and x["n_declared_any"] == 0 for x in rr):
                fp_free.append(g)
        chosen = sorted(fp_free, key=sens_key)[0] if fp_free else None
        print(f"{len(fp_free)} of {len(G)} settings FP-free on {tr}; chosen {chosen}", flush=True)
        # evaluation: held-out no-attack + every attack run (naive and smart for REPORT lies)
        attack = sorted(d for d in glob.glob(os.path.join(camp, f"n{n}_*_seed*"))
                        if "_none_" not in d and os.path.exists(os.path.join(d, "trace.jsonl")))
        ev = [(r, False) for r in runs("none", test)] + [(r, False) for r in attack] + \
             [(r, True) for r in attack if "report" in os.path.basename(r)]
        out_rows = {}
        for name, params in (("published", PUBLISHED), ("recalibrated", chosen)):
            if params is None:
                continue
            out_rows[name] = list(ex.map(replay, [(r, params, s) for r, s in ev]))
    json.dump(dict(n=n, train=tr, test=test, grid_size=len(G), fp_free=fp_free, chosen=chosen,
                   published=PUBLISHED, evaluation=out_rows), open(out, "w"), indent=1)
    print("written", out)
