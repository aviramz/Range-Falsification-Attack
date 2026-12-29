"""Collision / chaos statistics of CrazySim runs (truth from traj.csv).
Per run: near misses (pair of airborne drones enters < 0.5 m), contacts
(< 0.15 m, the Crazyflie collision boxes touch), drones on the ground after
take-off, drones > 10 m from the formation centre, first times after onset.
  python crazysim/chaos_stats.py RUN_DIR [...]   -> one JSON line per run"""
import os, sys, json
import numpy as np

def stats(d, warn=0.5, contact=0.15):
    a = np.genfromtxt(os.path.join(d, "traj.csv"), delimiter=",", names=True)
    n = int(a["agent"].max()) + 1; t = np.unique(a["t"])
    P = np.full((len(t), n, 3), np.nan); k = np.searchsorted(t, a["t"])
    P[k, a["agent"].astype(int)] = np.c_[a["x"], a["y"], a["z"]]
    ok = ~np.isnan(P).any(axis=(1, 2)); t, P = t[ok], P[ok]
    on = float(json.load(open(os.path.join(d, "uwb.json"))).get("attack", {}).get("onset_s", 25.0))
    iu, ju = np.triu_indices(n, 1)
    D = np.linalg.norm(P[:, iu] - P[:, ju], axis=2)
    air = P[:, :, 2] > 0.06
    both = air[:, iu] & air[:, ju]
    post = t >= on
    def entries(m):
        m = m & both & post[:, None]
        e = m & ~np.vstack([np.zeros((1, m.shape[1]), bool), m[:-1]])
        return e
    ew, ec = entries(D < warn), entries(D < contact)
    took = np.maximum.accumulate(P[:, :, 2] > 0.25, axis=0)
    down = took & (P[:, :, 2] < 0.06)
    c0 = P[np.argmin(abs(t - (on - 1))), :, :2].mean(axis=0)
    far = np.linalg.norm(P[:, :, :2] - c0, axis=2) > 10.0
    def first(mask):
        kk = np.flatnonzero(mask & post); return None if kk.size == 0 else round(float(t[kk[0]] - on), 1)
    att_pairs = (iu == 1) | (ju == 1)
    return dict(run=os.path.basename(d.rstrip("/")), near_misses=int(ew.sum()), contacts=int(ec.sum()),
                contacts_honest_pairs=int(ec[:, ~att_pairs].sum()),
                pairs_in_contact=int((ec.sum(axis=0) > 0).sum()),
                min_sep_airborne=round(float(np.nanmin(np.where(both & post[:, None], D, np.inf))), 3),
                drones_down_end=int(down[-1].sum()), drones_ever_down_post=int((down & post[:, None]).any(axis=0).sum()),
                drones_far_end=int(far[-1].sum()), t_first_near_miss=first(ew.any(axis=1)),
                t_first_contact=first(ec.any(axis=1)), t_first_down=first((down & ~down[np.argmin(abs(t - on))]).any(axis=1)),
                t_end=round(float(t[-1] - on), 1))

if __name__ == "__main__":
    for d in sys.argv[1:]:
        print(json.dumps(stats(d)), flush=True)
