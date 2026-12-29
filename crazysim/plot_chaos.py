"""Summary figure for the chaos demo: closest-pair distance and formation
distortion vs time for each run, and top-down tracks of one attack run.
  python crazysim/plot_chaos.py OUT.png TRACK_RUN RUN_DIR [RUN_DIR ...]"""
import os, sys, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

def load(d):
    a = np.genfromtxt(os.path.join(d, "traj.csv"), delimiter=",", names=True)
    n = int(a["agent"].max()) + 1; t = np.unique(a["t"])
    P = np.full((len(t), n, 3), np.nan); k = np.searchsorted(t, a["t"])
    P[k, a["agent"].astype(int)] = np.c_[a["x"], a["y"], a["z"]]
    ok = ~np.isnan(P).any(axis=(1, 2)); t, P = t[ok], P[ok]
    cfg = json.load(open(os.path.join(d, "uwb.json"))).get("attack", {})
    return t, P, cfg

LABELS = {"none": "honest (no attack)", "push50": "inflate all ranges, up to 5 m",
          "chaos30": "chaos +/-3 m", "chaos50": "chaos +/-5 m", "ram30": "2 neighbour links +3 m",
          "shrink25": "shrink all ranges 2.5 m", "chaos20slow": "slow chaos +/-2 m", "chaos15": "chaos +/-1.5 m",
          "ram20": "2 neighbour links +2 m"}
out, track = sys.argv[1], sys.argv[2]
fig, ax = plt.subplots(1, 3, figsize=(17, 5.2))
for d in sys.argv[3:]:
    t, P, cfg = load(d); n = P.shape[1]; on = cfg.get("onset_s", 25.0)
    iu, ju = np.triu_indices(n, 1); D = np.linalg.norm(P[:, iu] - P[:, ju], axis=2)
    fl = (P[:, iu, 2] > 0.06) & (P[:, ju, 2] > 0.06)
    Dm = np.where(fl, D, np.nan)
    ref = D[np.argmin(abs(t - (on - 1)))]
    lab = LABELS.get(os.path.basename(d.rstrip("/")).split("_")[1], os.path.basename(d.rstrip("/")))
    ax[0].plot(t - on, np.nanmin(Dm, axis=1), label=lab, lw=1.4)
    took = np.maximum.accumulate(P[:, :, 2] > 0.25, axis=0)
    dn = np.maximum.accumulate(took & (P[:, :, 2] < 0.06), axis=0)
    ax[1].plot(t - on, P.shape[1] - dn.sum(axis=1), label=lab, lw=1.6)
for a_ in ax[:2]:
    a_.set_xlim(-10, 60); a_.axvline(0, color="k", ls="--", lw=0.8); a_.set_xlabel("time since attack onset [s]"); a_.grid(alpha=.3)
ax[0].axhline(0.15, color="r", lw=0.8); ax[0].text(-9, 0.22, " frames touch (0.15 m)", color="r", fontsize=8)
ax[0].set_ylabel("closest pair of flying drones [m]"); ax[0].set_ylim(0, 6); ax[0].legend(fontsize=8, loc="upper right")
ax[1].set_ylabel("drones still flying"); ax[1].set_ylim(-0.5, 12.5)
t, P, cfg = load(track); on = cfg.get("onset_s", 25.0); att = cfg.get("attacker", -1)
pre = t < on
for i in range(P.shape[1]):
    c = "tab:red" if i == att else "tab:blue"
    ax[2].plot(P[pre, i, 0], P[pre, i, 1], color="0.7", lw=0.8)
    ax[2].plot(P[~pre, i, 0], P[~pre, i, 1], color=c, lw=1.6 if i == att else 0.9, alpha=0.9)
    ax[2].plot(P[-1, i, 0], P[-1, i, 1], "x" if P[-1, i, 2] < 0.06 else "o", color=c, ms=7)
ax[2].set_aspect("equal"); ax[2].grid(alpha=.3); ax[2].set_xlabel("x [m]"); ax[2].set_ylabel("y [m]")
ax[2].set_title(f"top view, {os.path.basename(track.rstrip('/'))}: grey before onset, red = attacker, x = down", fontsize=9)
ax[0].set_title("closest pair of airborne drones"); ax[1].set_title("drones still flying (the rest crashed)")
fig.tight_layout(); fig.savefig(out, dpi=130); print(out)
