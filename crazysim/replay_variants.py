"""Offline per-drone replay of the paper detector on a CrazySim run (ranging-stack
cross-check, Stage C). Input: a run directory written by ranging-stack's
sim/crazysim/run_swarm.py with --plugin .../attack_medium.py:AttackMedium
--trace-frames (trace.jsonl, traj.csv, uwb.json).

Every drone o sees only what its radio received:
  * ranges: the REPORT ('D') frames o received this cycle (+ its own REPORT)
  * R2 accelerations of the reporting drones (REPORT extension, tag 0x41)
  * for exchanges o INITIATED: its own poll_tx / resp_rx / final_tx and the
    responder's poll_rx / resp_tx / final_rx (the paper's Sec. 7.2 extension:
    the responder adds them to its REPORT), so o can redo Eq. (6) itself
  * witness receptions: RX stamps of other drones' POLL/RESPONSE frames,
    real ones ("rx") or the virtual promiscuous ones ("wit") of attack_medium
and runs the paper layers (detection.py, ekf.py of this repo, unchanged):
  L1 RelativeRangeEKF + PerLinkGate per peer; L2 robust leave-one-out over
  its local matrix; L3 two-party (initiator only); physical witness check +
  witness-residual gate; EvidenceTracker (Stage A settings).

    python crazysim/trace_detect.py RUN_DIR [--smart] [--l3-corr none|reported|initiator]
"""
from __future__ import annotations
import os, sys, json, math, argparse, collections
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ['RFS_SIM'])
from ekf import RelativeRangeEKF                                   # noqa: E402
from detection import (PerLinkGate, robust_leave_one_out_scores,    # noqa: E402
                       local_matrix_confidence, TemporalDeltaTracker,
                       WitnessResidualGate, EvidenceTracker)
import importlib.util                                               # noqa: E402

RANGING = os.environ.get("RANGING_ROOT", "./ranging")
_spec = importlib.util.spec_from_file_location("ranging_uwb_link", os.path.join(RANGING, "simulator", "core", "uwb_link.py"))
uwb_link = importlib.util.module_from_spec(_spec); sys.modules[_spec.name] = uwb_link; _spec.loader.exec_module(uwb_link)

sys.path.insert(0, HERE)
import attack_medium as _am                                         # noqa: E402  (Algorithm 1 loader)
balanced_schedule = _am.uwb_protocol.balanced_schedule

TICKS = 499.2e6 * 128.0
C = 299_792_458.0
HDR = 9
M32 = 1 << 32


def dstwr_m(Ra, Rb, Da, Db):
    """Eq. (6) in ticks -> metres (as mu_protocol.c on_final, before bias correction)."""
    return (Ra * Rb - Da * Db) / (Ra + Rb + Da + Db) / TICKS * C


def u32(x):
    return int(x) % M32


M40 = 1 << 40


def u40(x):
    """40-bit stamp difference: 2^40 ticks = 17.2 s. The clock-rate estimate spans
    successive RESPONSEs of one drone, up to a cycle (137.5 ms at N=12) or more when
    a frame is missed -- beyond the 67 ms that 32-bit (u32) differences resolve."""
    return int(x) % M40


# ------------------------------------------------------------------ parsing
def load(run_dir):
    ev = collections.defaultdict(list)
    tx = {}
    rx = collections.defaultdict(dict)       # uid -> {node: event}
    wit = collections.defaultdict(dict)      # uid -> {node: event}
    attack_cfg, attack_ev = {}, []
    with open(os.path.join(run_dir, "trace.jsonl")) as fh:
        for line in fh:
            e = json.loads(line)
            k = e.get("ev")
            if k == "tx":
                e["bytes"] = bytes.fromhex(e["data"]) if "data" in e else b""
                tx[e["uid"]] = e
            elif k == "rx":
                rx[e["uid"]][e["node"]] = e
            elif k == "wit":
                wit[e["uid"]][e["node"]] = e
            elif k == "attack_config":
                attack_cfg = e
            elif k == "attack":
                attack_ev.append(e)
    return tx, rx, wit, attack_cfg, attack_ev


def parse_report(b):
    """('D', src, count, (peer, cm BE) x count [, 28 B diag] [, R2]) -> (src, {peer: m}, accel or None)."""
    p = b[HDR:]
    src, count = p[1] - 1, p[2]
    ranges = {}
    for e in range(count):
        off = 3 + 3 * e
        cm = (p[off + 1] << 8) | p[off + 2]
        if cm != 0xFFFF:
            ranges[p[off] - 1] = cm / 100.0
    acc = None
    plen = 3 + 3 * count
    for off in (plen, plen + 28):
        if len(p) >= off + 13 and p[off] == 0x41:
            a = [int.from_bytes(p[off + 3 + 2 * i: off + 5 + 2 * i], "little", signed=True) / 1000.0 for i in range(3)]
            acc = np.array(a[:2])
            break
    return src, ranges, acc


def parse_final(b):
    p = b[HDR:]
    init, mask, count = p[1] - 1, p[2], p[3]
    poll_tx = int.from_bytes(p[4:8], "little")
    resp_rx = [int.from_bytes(p[8 + 4 * k: 12 + 4 * k], "little") for k in range(count)]
    final_tx = int.from_bytes(p[8 + 4 * count: 12 + 4 * count], "little")
    return init, mask, poll_tx, resp_rx, final_tx


def load_traj(run_dir, n):
    """traj.csv (t, agent, x, y, z, ...) -> f(t) giving (pos[n,2], vel[n,2]) by interpolation."""
    a = np.genfromtxt(os.path.join(run_dir, "traj.csv"), delimiter=",", names=True)
    per = [a[a["agent"] == i] for i in range(n)]
    def at(t):
        pos = np.array([[np.interp(t, q["t"], q["x"]), np.interp(t, q["t"], q["y"])] for q in per])
        h = 0.04
        p2 = np.array([[np.interp(t + h, q["t"], q["x"]), np.interp(t + h, q["t"], q["y"])] for q in per])
        p1 = np.array([[np.interp(t - h, q["t"], q["x"]), np.interp(t - h, q["t"], q["y"])] for q in per])
        return pos, (p2 - p1) / (2 * h)
    return at


def build_cycles(tx, rx, wit, n):
    """Group frames by beacon cycle; reconstruct every DS-TWR exchange."""
    frames = sorted(tx.values(), key=lambda e: e["t"])
    cycles, cur = [], None
    for f in frames:
        if f["type"] == "B":
            cur = dict(t0=f["t"], exch=[], reports={}, polls={}, finals={}, resps=collections.defaultdict(dict))
            cycles.append(cur)
        if cur is None:
            continue
        b = f["bytes"]
        if f["type"] == "P":
            cur["polls"][f["node"]] = f
        elif f["type"] == "Q":
            dst = int.from_bytes(b[5:7], "little") - 1
            cur["resps"][dst][f["node"]] = f
        elif f["type"] == "G":
            cur["finals"][f["node"]] = f
        elif f["type"] == "D":
            cur["reports"][f["node"]] = f
    rows = {i - 1: [r - 1 for r in resp] for i, resp in balanced_schedule(n)}
    for cyc in cycles:
        for a, g in cyc["finals"].items():
            P = cyc["polls"].get(a)
            if P is None:
                continue
            init, mask, poll_tx, resp_rx_claimed, final_tx = parse_final(g["bytes"])
            for bnode, Q in sorted(cyc["resps"][a].items()):
                # sub-slot k = position of the responder in the initiator's
                # schedule row (Algorithm 1), as the FINAL's resp_rx[] order
                if bnode not in rows.get(a, []):
                    continue
                k = rows[a].index(bnode)
                if k >= len(resp_rx_claimed) or not (mask >> k) & 1:
                    continue
                prx_b, frx_b = rx[P["uid"]].get(bnode), rx[g["uid"]].get(bnode)
                qrx_a = rx[Q["uid"]].get(a)
                if prx_b is None or frx_b is None or qrx_a is None:
                    continue
                cyc["exch"].append(dict(
                    A=a, B=bnode, k=k, t=Q["t"], poll_uid=P["uid"], q_uid=Q["uid"], g_uid=g["uid"],
                    # what A put in its FINAL (B uses these) and what A really measured
                    Ra_claimed=u32(resp_rx_claimed[k] - poll_tx), Da_claimed=u32(final_tx - resp_rx_claimed[k]),
                    Ra_true=u32(qrx_a["rx_stamp"] - P["tx_stamp"]), Da_true=u32(g["tx_stamp"] - qrx_a["rx_stamp"]),
                    Rb=u32(frx_b["rx_stamp"] - Q["tx_stamp"]), Db=u32(Q["tx_stamp"] - prx_b["rx_stamp"]),
                    g_tx_stamp=g['tx_stamp'], rsl_final_at_b=frx_b["rsl"], rsl_q_at_a=qrx_a["rsl"], d_true=qrx_a["d"],
                    q_tx_stamp=Q["tx_stamp"]))
    return cycles


# ------------------------------------------------------------------ replay
# Detector settings. "paper" = the paper simulator's values (Stage A);
# recalibration for ranging-stack's noise and cycle rate overrides these.
PAPER_PARAMS = dict(ekf_q=0.02, ekf_r=0.05, maneuver_kappa=0.5, decay=1.0, theta=3.0,
                    cusum_h=5.0, cusum_leak=0.98, mag_h=20.0)


def replay(run_dir, smart=False, l3_corr="initiator", t_from=10.0, delta=None,
           wit_tol=0.5, wr_k=None, wr_h=None, params=None, collect=None, l1=True, eq2=False, both=False):
    P = dict(PAPER_PARAMS, **(params or {}))
    cfg = json.load(open(os.path.join(run_dir, "uwb.json")))
    tx, rx, wit, acfg, aev = load(run_dir)
    n = 1 + max(e["node"] for e in tx.values())
    att = int(acfg.get("attacker", -1)) if acfg else -1
    onset = float(acfg.get("onset_s", math.inf)) if acfg else math.inf
    cycles = build_cycles(tx, rx, wit, n)
    truth = load_traj(run_dir, n)
    aps = lambda rsl: uwb_link.aps011_bias_m(rsl)

    ekf, gate, wrg = {}, {}, {}
    tdt = {o: TemporalDeltaTracker(alpha=0.05) for o in range(n)}
    ev = {o: EvidenceTracker(n, agg_mode="attributed", theta=P["theta"]) for o in range(n)}
    last_acc = {i: np.zeros(2) for i in range(n)}
    rate = {}                                  # (C, B) -> (B ticks per C tick), last stamps
    detect = {o: None for o in range(n) if o != att}
    fps, stats = set(), collections.defaultdict(list)
    fp_time = {}
    t_prev = None
    for ci, cyc in enumerate(cycles):
        t = cyc["t0"]
        if t < t_from:
            continue
        dt = (t - t_prev) if t_prev is not None else 0.05
        t_prev = t
        # ---- reports this cycle, per receiver ----
        rep = {}
        for src, f in cyc["reports"].items():
            s, ranges, acc = parse_report(f["bytes"])
            rep[src] = (ranges, f["uid"])
            if acc is not None:
                last_acc[src] = acc
        def seen_by(o):
            out = {}
            for src, (ranges, uid) in rep.items():
                if src == o or o in rx[uid]:
                    for peer, d in ranges.items():
                        out[(min(src, peer), max(src, peer))] = d
            return out
        views = {o: seen_by(o) for o in range(n)}
        # ---- L1 per observer/peer ----
        for o in range(n):
            for (a, b), d in views[o].items():
                if o not in (a, b):
                    continue
                j = b if a == o else a
                key = (o, j)
                if key not in ekf:
                    # initialised from the TRUE relative state, as in the paper
                    # simulator (item 7 of the cross-check replaces this by
                    # ranging-stack's MDS bootstrap)
                    pos, vel = truth(t)
                    ekf[key] = RelativeRangeEKF(pos[j] - pos[o], vel[j] - vel[o],
                                                process_noise_q=P["ekf_q"], range_noise_std=P["ekf_r"])
                    gate[key] = PerLinkGate(h=P["cusum_h"], h_mag=P["mag_h"], leak_gamma=P["cusum_leak"])
                    continue
                e = ekf[key]
                e.q = e.base_q * (1.0 + P["maneuver_kappa"] * float(np.linalg.norm(last_acc[o])))
                e.predict(last_acc[j] - last_acc[o], dt)
                e.update(d)
                gate[key].update(e.last_nis, e.standardized_innovation)
                if collect is not None:
                    attacked_link = att in (o, j) and t >= onset
                    collect["l1_alarm_attacked" if attacked_link else "l1_alarm_honest"].append(gate[key].any_flag)
                    collect["nis_attacked" if attacked_link else "nis_honest"].append(e.last_nis)
        # ---- L3 two-party (initiator only) + physical witness ----
        l3, wflag, wrflag, w2flag = {}, {}, {}, {}
        for x in cyc["exch"]:
            A, B = x["A"], x["B"]
            reported = rep.get(B, ({}, None))[0].get(A)
            if reported is None:
                continue
            Rb, Db = x["Rb"], x["Db"]
            raw_b = dstwr_m(x["Ra_claimed"], Rb, x["Da_claimed"], Db)     # what B's firmware computed
            corr_b = aps(x["rsl_final_at_b"])
            if smart and B == att and t >= onset:
                # self-consistent fabrication: B reports a D_b' with which Eq. (6)
                # over A's own stamps reproduces the falsified value
                tof = (reported + (corr_b if l3_corr != "none" else 0.0)) / C * TICKS
                Ra, Da = x["Ra_true"], x["Da_true"]
                Db0 = Db
                Db = (Ra * Rb - tof * (Ra + Rb + Da)) / (tof + Da)
                if both:      # D_b satisfies the Poll/Response witness, then R_b the two-party check
                    tof0 = (Ra * Rb - Da * Db0) / (Ra + Rb + Da + Db0)
                    Db = Db0 - (tof - tof0)
                    Rb = (tof * (Ra + Da + Db) + Da * Db) / (Ra - tof)
            raw_a = dstwr_m(x["Ra_true"], Rb, x["Da_true"], Db)          # A recomputes, own stamps
            corr = {"none": 0.0, "reported": corr_b, "initiator": aps(x["rsl_q_at_a"])}[l3_corr]
            d_a = raw_a - corr
            disc = abs(d_a - reported)
            attacked = (B == att or A == att) and t >= onset
            stats["l3_disc_attacked" if attacked else "l3_disc_honest"].append(disc)
            if delta is not None:
                l3[(A, B)] = disc > delta
            # physical witness by every other honest drone C
            ests = []; ests2 = []
            for Cn in range(n):
                if Cn in (A, B) or Cn == att:
                    continue
                pa = rx[x["poll_uid"]].get(Cn) or wit[x["poll_uid"]].get(Cn)
                qb = rx[x["q_uid"]].get(Cn) or wit[x["q_uid"]].get(Cn)
                if pa is None or qb is None or pa.get("lost") or qb.get("lost"):
                    continue
                sp = pa.get("rx_stamp", pa.get("stamp")); sq = qb.get("rx_stamp", qb.get("stamp"))
                # clock-rate ratio B/C from B's previous RESPONSE heard by C
                prev = rate.get((Cn, B))
                r = 1.0
                if prev is not None and prev[2] is not None:
                    dB = u40(x["q_tx_stamp"] - prev[0]); dC = u40(sq - prev[1])
                    if dC > 0:
                        r = dB / dC
                rate[(Cn, B)] = (x["q_tx_stamp"], sq, r)
                gf = rx[x["g_uid"]].get(Cn) or wit[x["g_uid"]].get(Cn)
                r2 = None
                if gf is not None and not gf.get("lost"):
                    sg = gf.get("rx_stamp", gf.get("stamp"))
                    pv = rate.get((Cn, A, "F"))
                    if pv is not None and pv[0] == x["g_tx_stamp"]:
                        r2 = pv[2]
                    else:
                        if pv is not None:
                            dA = u40(x["g_tx_stamp"] - pv[0]); dC = u40(sg - pv[1])
                            r2 = dA / dC if dC > 0 else None
                        rate[(Cn, A, "F")] = (x["g_tx_stamp"], sg, r2)
                if prev is None:
                    continue
                d_ac = views[Cn].get((min(A, Cn), max(A, Cn)))
                d_bc = views[Cn].get((min(B, Cn), max(B, Cn)))
                if d_ac is None or d_bc is None:
                    continue
                dtC = u32(sq - sp)                     # C ticks
                w = C * (dtC - Db / r) / TICKS - d_bc + d_ac
                ests.append(w)
                if r2:
                    ests2.append(C * (u32(sg - sq) - x["Da_claimed"] / r2) / TICKS + d_bc - d_ac)
                    stats["w2_err_honest" if not attacked else "w2_err_attacked"].append(ests2[-1] - x["d_true"])
                stats["witness_err_honest" if not attacked else "witness_err_attacked"].append(w - x["d_true"])
            if ests:
                w = float(np.median(ests))
                stats["witness_avail"].append(1)
                wflag[(A, B)] = abs(reported - w) > wit_tol
                w2flag[(A, B)] = bool(ests2) and abs(reported - float(np.median(ests2))) > wit_tol
                if wr_k is not None:
                    g = wrg.setdefault((A, B), WitnessResidualGate(k_w=wr_k, h_w=wr_h))
                    g.update(abs(reported - w))
                    wrflag[(A, B)] = g.flag
            else:
                stats["witness_avail"].append(0)
        # ---- L2 + evidence per observer ----
        for o in range(n):
            if o == att:
                continue
            nodes = sorted({v for ab in views[o] for v in ab} | {o})
            deltas, conf = {}, 1.0
            if len(nodes) >= 4:
                idx = {v: i for i, v in enumerate(nodes)}
                D = np.zeros((len(nodes), len(nodes))); full = True
                for i1, a in enumerate(nodes):
                    for b in nodes[i1 + 1:]:
                        d = views[o].get((a, b))
                        if d is None:
                            full = False; break
                        D[idx[a], idx[b]] = D[idx[b], idx[a]] = d
                if full:
                    conf = local_matrix_confidence(D)
                    sc = robust_leave_one_out_scores(D, loss_fn="tukey")
                    inst = {v: float(sc[idx[v]]) for v in nodes}
                    ew = tdt[o].update(inst)
                    deltas = {v: 0.7 * inst[v] + 0.3 * ew.get(v, 0.0) for v in nodes}
            levels = {j: gate[(o, j)].level for j in range(n) if (o, j) in gate}
            avg = float(np.mean(list(levels.values()))) if levels else 0.0
            if P["decay"] < 1.0:
                ev[o].E *= P["decay"]
            ev[o].begin_cycle(avg if l1 else 0.0, levels if l1 else {})
            for j in range(n):
                if j == o:
                    continue
                g = gate.get((o, j))
                # two-party flag: only if o initiated an exchange with j this cycle
                two = l3.get((o, j), False)
                # witness flags on o's own links, attributed to the other endpoint
                wf = (w2flag if eq2 else wflag).get((o, j), False) or wflag.get((j, o), False)
                wr = wrflag.get((o, j), False) or wrflag.get((j, o), False)
                ev[o].accumulate(j, layer1_alarm=bool(l1 and g and g.any_flag),
                                 delta_j=conf * deltas.get(j, 0.0), layer3_flag=two,
                                 layer1_level=g.level if (g and l1) else 0.0,
                                 layer3_witness_flag=wf, layer3_witness_residual_flag=wr)
                if j == att and detect[o] is None and att in ev[o].declared_compromised:
                    detect[o] = t
                elif j != att and j in ev[o].declared_compromised:
                    fps.add((o, j))
                    fp_time.setdefault((o, j), round(t - onset, 2))
    s = {k: (float(np.mean(v)), float(np.percentile(v, 99)) if len(v) > 1 else float(v[0]), len(v))
         for k, v in stats.items() if v}
    for k in ("witness_err_honest", "witness_err_attacked"):
        if stats.get(k):
            a = np.abs(np.asarray(stats[k]))
            s[k + "_abs_p99_p999_max"] = (float(np.percentile(a, 99)), float(np.percentile(a, 99.9)), float(a.max()))
    return dict(run=os.path.basename(run_dir.rstrip("/")), attacker=att, onset_s=onset,
                attack_modes=acfg.get("modes"), profile=acfg.get("profile"), smart=smart, l3_corr=l3_corr,
                delta=delta, n_cycles=len(cycles),
                detect_latency_s={o: (None if v is None else round(v - onset, 3)) for o, v in detect.items()},
                coverage=sum(v is not None and v >= onset for v in detect.values()) / max(1, len(detect)),
                pre_onset=sum(v is not None and v < onset for v in detect.values()),
                false_positives=sorted(fps), stats_mean_p99_n=s,
                fp_times_after_onset_s=sorted(fp_time.values()),
                attack_events=len(aev), fp_time={f'{o}-{j}': v for (o, j), v in fp_time.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--smart", action="store_true")
    ap.add_argument("--l3-corr", default="initiator", choices=["none", "reported", "initiator"])
    ap.add_argument("--delta", type=float, default=None, help="two-party tolerance [m]; omit to only collect discrepancies")
    ap.add_argument("--wit-tol", type=float, default=0.5)
    ap.add_argument("--wr", type=float, nargs=2, default=None, metavar=("K", "H"))
    ap.add_argument("--from", dest="t_from", type=float, default=10.0)
    a = ap.parse_args()
    r = replay(a.run_dir, a.smart, a.l3_corr, a.t_from, a.delta, a.wit_tol,
               *(a.wr if a.wr else (None, None)))
    print(json.dumps(r, indent=1))
