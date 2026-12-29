"""Physical consequence of an attack in a CrazySim run, from traj.csv (truth).
Shape error(t) = RMS over pairs of |d_ij(t) - d_ij(onset - 1 s)| (the converged
formation just before the attack; frame-free). Times are seconds after onset.
    python crazysim/harm.py RUN_DIR [RUN_DIR ...]   -> one JSON line per run"""
import os, sys, json
import numpy as np

def harm(run_dir, failure_rms=1.0, safety=0.6, collision=0.3):
    cfg = json.load(open(os.path.join(run_dir, "uwb.json"))).get("attack", {})
    onset = float(cfg.get("onset_s", 20.0))
    a = np.genfromtxt(os.path.join(run_dir, "traj.csv"), delimiter=",", names=True)
    n = int(a["agent"].max()) + 1
    t = np.unique(a["t"])
    P = np.full((len(t), n, 3), np.nan)
    idx = {v: k for k, v in enumerate(t)}
    for row in a:
        P[idx[row["t"]], int(row["agent"])] = (row["x"], row["y"], row["z"])
    iu, ju = np.triu_indices(n, 1)
    D = np.linalg.norm(P[:, iu] - P[:, ju], axis=2)
    ref = D[np.argmin(np.abs(t - (onset - 1.0)))]
    post = t >= onset
    rms = np.sqrt(np.nanmean((D - ref) ** 2, axis=1))
    dmin = np.nanmin(D, axis=1)
    def first(mask):
        k = np.flatnonzero(mask & post)
        return None if k.size == 0 else round(float(t[k[0]] - onset), 2)
    return dict(run=os.path.basename(run_dir.rstrip("/")), onset_s=onset,
                shape_rms_pre=round(float(rms[np.argmin(np.abs(t - (onset - 0.5)))]), 3),
                shape_rms_end=round(float(rms[-1]), 3), shape_rms_max_post=round(float(np.nanmax(rms[post])), 3),
                min_sep_post=round(float(np.nanmin(dmin[post])), 3),
                t_shape_rms_gt_1m=first(rms > failure_rms), t_sep_lt_0p6=first(dmin < safety),
                t_sep_lt_0p3=first(dmin < collision))

if __name__ == "__main__":
    for d in sys.argv[1:]:
        if os.path.exists(os.path.join(d, "traj.csv")):
            print(json.dumps(harm(d)), flush=True)
