"""Physical consequence of range falsification in ranging-stack's Python closed loop
(paper cross-check, Stage D). ranging-stack is used unchanged: its campaign.run_spec
runs the "paper" preset case and computes every metric; this module only
wraps campaign.build_runner IN THIS PROCESS so that, once the engine has
built its InterleavedRangingProtocol, the protocol's measure(i, j, raw)
(i = initiator, j = responder whose REPORT row stores the range) adds the
attacker's bias. Extra time series (attacker-victim true separation, worst
pair separation) are sampled from the engine every 0.1 s.

Attack spec (dict): attacker, victims, roles ["responder", "initiator"]
(responder = attacker computes and reports, as "report"/"delay_resp" in
CrazySim; initiator = attacker lies in its FINAL, honest responder reports,
as "final_stamp"), profile staircase/ramp/constant/fictitious_point,
onset_s, step_m, step_every_s, max_m (negative = range reduction), ramp_s.

    python consequence_model/consequence.py SWEEP_JSON OUT_JSONL [--workers N]
"""
from __future__ import annotations
import os, sys, json, math, time, argparse
import numpy as np

RANGING = os.environ.get("RANGING_ROOT", "./ranging")
sys.path.insert(0, RANGING)
from simulator.experiments import campaign as M      # noqa: E402


def magnitude(a: dict, t: float) -> float:
    if t < a["onset_s"]:
        return 0.0
    dt = t - a["onset_s"]
    sgn = 1.0 if a.get("max_m", 1.0) >= 0 else -1.0
    m = abs(a.get("max_m", 1.0))
    p = a.get("profile", "staircase")
    if p == "constant":
        return sgn * m
    if p == "staircase":
        return sgn * min(m, math.floor(dt / a.get("step_every_s", 1.0)) * abs(a.get("step_m", 0.3)))
    if p in ("ramp", "fictitious_point"):
        return sgn * m * min(1.0, dt / a.get("ramp_s", 20.0))
    raise ValueError(p)


def install(a: dict, series: list):
    att, victims, roles = a["attacker"], set(a.get("victims", [])), set(a.get("roles", ["responder"]))
    orig_build = M.build_runner
    state = dict(u=None)

    def bias(i, j, t, pos):
        if a.get("profile") == "fictitious_point":
            if att not in (i, j):
                return 0.0
            other = j if i == att else i
            pa = pos[att][:2]
            if state["u"] is None:
                v = pa - pos[:, :2].mean(axis=0)
                state["u"] = v / (np.linalg.norm(v) or 1.0)
            q = pa + magnitude(a, t) * state["u"]
            return float(np.linalg.norm(q - pos[other][:2]) - np.linalg.norm(pa - pos[other][:2]))
        if j == att and i in victims and "responder" in roles:
            return magnitude(a, t)
        if i == att and j in victims and "initiator" in roles:
            return magnitude(a, t)
        return 0.0

    def build(case):
        runner, engine = orig_build(case)
        orig_step = engine.step
        holder = dict(wrapped=False, last=-1.0)

        def step():
            pts = orig_step()
            proto = engine.ranging_protocol
            if proto is not None and not holder["wrapped"]:
                orig_measure, orig_pos = proto.measure, proto._position_at
                cur = dict(t=0.0, p=None)

                def pos_at(t):
                    p = orig_pos(t); cur["t"], cur["p"] = t, p
                    return p

                def measure(i, j, raw):
                    v = orig_measure(i, j, raw)
                    if cur["p"] is not None and cur["t"] >= a["onset_s"]:
                        b = bias(i, j, cur["t"], np.asarray(cur["p"]))
                        if b:
                            v = max(0.0, v + b)
                    return v
                proto._position_at, proto.measure = pos_at, measure
                holder["wrapped"] = True
            em = pts[0].sensor_emulator if pts else None
            tt = float(em.time_s) if em is not None else holder["last"] + engine.cfg.runtime.dt
            holder["last"] = tt
            pos = np.asarray([p.position for p in pts], dtype=float)
            if not series or tt - series[-1][0] >= 0.1 - 1e-9:
                d = np.linalg.norm(pos[:, None, :2] - pos[None, :, :2], axis=2)
                np.fill_diagonal(d, np.inf)
                av = [float(d[att, v]) for v in sorted(victims)] if victims else []
                series.append((round(tt, 3), float(d.min()), float(d[att].min()), av))
            return pts
        engine.step = step
        return runner, engine
    M.build_runner = build
    return lambda: setattr(M, "build_runner", orig_build)


def run_one(job: dict) -> dict:
    M.limit_math_threads(1)
    a = job["attack"]
    case = M.make_case(job["structure"], int(job["seed"]), float(job["duration_s"]),
                       spacing_m=float(job.get("spacing_m", 3.0)), preset="paper", **job.get("case", {}))
    spec = M.RunSpec("rfs_consequence", job["label"], case, scenario=job.get("scenario", "hold"))
    series: list = []
    restore = install(a, series)
    try:
        r = M.run_spec(spec)
    finally:
        restore()
    on = a["onset_s"]
    post = [s for s in series if s[0] >= on]
    pre = [s for s in series if s[0] < on and s[0] >= on - 5.0]
    def first(cond):
        for s in post:
            if cond(s):
                return round(s[0] - on, 2)
        return None
    keep = ("final_rms_m", "max_rms_after_10s_m", "converged", "diverged", "collisions", "near_misses",
            "min_separation_m", "time_below_safety_s", "first_collision_s", "time_to_failure_s",
            "estimate_error_max_m", "failure", "update_rate_hz", "wall_time_s")
    out = {k: r.get(k) for k in keep}
    out.update(job=job, onset_s=on,
               min_sep_after_onset_m=min((s[1] for s in post), default=None),
               min_att_sep_after_onset_m=min((s[2] for s in post), default=None),
               att_victim_sep_change_m=(None if not post or not post[0][3] else
                                        float(np.min([min(x[3]) for x in post]) - np.mean([min(x[3]) for x in pre]))
                                        if pre else None),
               t_first_sep_below_safety_s=first(lambda s: s[1] < 0.6),
               t_first_sep_below_collision_s=first(lambda s: s[1] < 0.3))
    return out


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    ap = argparse.ArgumentParser()
    ap.add_argument("sweep_json"); ap.add_argument("out_jsonl")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    jobs = json.load(open(a.sweep_json))
    done = set()
    if os.path.exists(a.out_jsonl):
        done = {json.dumps(json.loads(l)["job"], sort_keys=True) for l in open(a.out_jsonl)}
    todo = [j for j in jobs if json.dumps(j, sort_keys=True) not in done]
    print(f"{len(todo)} of {len(jobs)} runs to do", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(a.workers, initializer=M._worker_init) as ex, open(a.out_jsonl, "a") as fh:
        for k, r in enumerate(ex.map(run_one, todo)):
            fh.write(json.dumps(r) + "\n"); fh.flush()
            if k % 10 == 0:
                print(f"{k + 1}/{len(todo)}  {time.time() - t0:.0f} s", flush=True)
