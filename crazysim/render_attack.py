#!/usr/bin/env python3
"""Render a CrazySim attack run (ranging-stack cross-check) to an mp4.

Uses ranging-stack's renderer helpers (sim/crazysim/render_swarm.py, imported, not
copied) and adds the attack view:
  * the compromised drone in red with a pulsing halo, honest drones in blue;
  * the attacker's falsified links in red, width ~ |bias|, after onset;
  * close approaches: pairs closer than --warn m (orange) / --collide m (red,
    counted as a collision event);
  * caption: swarm time, attack state and bias amplitude, minimum separation,
    near-collisions so far, drones down.
The bias is recomputed from the run's attack config with the same law as
attack_medium.AttackMedium (sim time; fictitious_point is not supported here).

  python crazysim/render_attack.py RUN_DIR --out X.mp4 [--speed 2] [--t0 15]
"""
from __future__ import annotations
import argparse, json, math, os, shutil, subprocess, sys
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np

RANGING = os.environ.get("RANGING_ROOT", "./ranging")
sys.path.insert(0, os.path.join(RANGING, "sim", "crazysim"))
import render_swarm as R                       # noqa: E402  (ranging-stack, unchanged)
import mujoco                                  # noqa: E402

RED = np.array([0.95, 0.15, 0.12]); BLUE = np.array([0.25, 0.60, 0.95])
ORANGE = np.array([1.0, 0.6, 0.0]); DOWN = np.array([0.45, 0.45, 0.45])


def bias_fn(cfg, n):
    a = cfg.get("attack", {})
    att = int(a.get("attacker", -1)); onset = float(a.get("onset_s", math.inf))
    prof = a.get("profile", "staircase"); m = float(a.get("max_m", 3.0))
    ramp = float(a.get("ramp_s", 20.0)); per = float(a.get("period_s", 8.0)); mix = int(a.get("phase_mix", 5))
    step, every = float(a.get("step_m", 0.3)), float(a.get("step_every_s", 1.0))
    vict = set(int(v) for v in a.get("victims", []))
    modes = a.get("modes", [])

    def mag(t):
        if t < onset or not modes: return 0.0
        dt = t - onset; s = 1.0 if m >= 0 else -1.0
        if prof == "constant": return s * abs(m)
        if prof == "staircase": return s * min(abs(m), math.floor(dt / every) * abs(step))
        return s * abs(m) * min(1.0, dt / ramp)

    def b(peer, t):
        if t < onset or not modes or peer == att: return 0.0
        if prof == "chaos":
            phi = 2 * math.pi * ((peer * mix) % n) / n
            return mag(t) * math.sin(2 * math.pi * (t - onset) / per + phi)
        return mag(t) if peer in vict else 0.0
    return att, onset, mag, b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir"); ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=12); ap.add_argument("--structure", default="ring")
    ap.add_argument("--spacing", type=float, default=1.5)
    ap.add_argument("--fps", type=int, default=30); ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--width", type=int, default=1280); ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--t0", type=float, default=0.0); ap.add_argument("--t1", type=float, default=None)
    ap.add_argument("--warn", type=float, default=0.5); ap.add_argument("--collide", type=float, default=0.25)
    ap.add_argument("--title", default=""); ap.add_argument("--crf", type=int, default=20)
    ap.add_argument("--fixed-cam", action="store_true", help="no orbit (for side-by-side)")
    ap.add_argument("--max-dist", type=float, default=90.0, help="camera distance cap [m]")
    args = ap.parse_args()
    n = args.n
    cfg = json.load(open(os.path.join(args.run_dir, "uwb.json")))
    att, onset, mag, bias = bias_fn(cfg, n)
    ts, pose = R.load_traj(args.run_dir, n)
    model = R.build_model(n)
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, args.width)
    model.vis.global_.offheight = max(model.vis.global_.offheight, args.height)
    model.vis.quality.shadowsize = 4096
    data = mujoco.MjData(model)
    rend = mujoco.Renderer(model, height=args.height, width=args.width, max_geom=6000)
    qadr = [model.jnt_qposadr[model.body_jntadr[model.body(f"cf{i}_drone").id]] for i in range(n)]
    cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    t1 = ts[-1] if args.t1 is None else min(args.t1, ts[-1])
    frames = np.arange(args.t0, t1, args.speed / args.fps)
    from PIL import Image, ImageDraw, ImageFont
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", max(18, args.height // 34))
        small = ImageFont.truetype("DejaVuSans.ttf", max(14, args.height // 46))
    except OSError:
        font = small = ImageFont.load_default()
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        import imageio_ffmpeg; ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    ff = subprocess.Popen([ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", f"{args.width}x{args.height}", "-r", str(args.fps), "-i", "-",
                           "-c:v", "libx264", "-preset", "veryfast", "-crf", str(args.crf),
                           "-pix_fmt", "yuv420p", "-movflags", "+faststart", args.out], stdin=subprocess.PIPE)
    iu, ju = np.triu_indices(n, 1)
    # collision events over the whole run (pair enters < collide), for the running count
    D_all = np.linalg.norm(pose[:, iu, :3] - pose[:, ju, :3], axis=2)
    was_flying = np.maximum.accumulate(pose[:, :, 2] > 0.25, axis=0)   # has taken off
    close = (D_all < args.collide) & (ts[:, None] >= onset)
    enter = close & ~np.vstack([np.zeros((1, close.shape[1]), bool), close[:-1]])
    n_events_cum = np.cumsum(enter.sum(axis=1))
    down_all = np.maximum.accumulate(was_flying & (pose[:, :, 2] < 0.06), axis=0)   # stays down once crashed
    look = dist = None
    title = args.title or (f"{n} Crazyflies, 1 compromised (red): UWB range falsification"
                           if att >= 0 and cfg.get('attack', {}).get('modes') else f"{n} Crazyflies, all honest")
    for fi, t in enumerate(frames):
        k = min(int(np.searchsorted(ts, t)), ts.size - 1)
        P = pose[k]
        for i in range(n):
            data.qpos[qadr[i]:qadr[i] + 7] = P[i]
        mujoco.mj_kinematics(model, data)
        down = down_all[k]                                        # on the ground after take-off
        fl = P[:, 2] > 0.06
        lo, hi = P[:, :2].min(axis=0), P[:, :2].max(axis=0)
        cen = np.array([*(0.5 * (lo + hi)), 0.4])
        spread = 0.5 * float(np.max(hi - lo))
        want = min(args.max_dist, max(6.0, 2.2 * spread + 4.0))
        look = cen if look is None else 0.93 * look + 0.07 * cen
        dist = want if dist is None else 0.95 * dist + 0.05 * want
        cam.lookat[:] = look; cam.distance = dist
        cam.azimuth = 120.0 if args.fixed_cam else 120.0 + 4.0 * t
        cam.elevation = -40.0 - min(30.0, max(0.0, dist - 20.0) * 0.6)   # more top-down when spread out
        sc = max(1.0, dist / 14.0)                                           # marker scale with zoom
        rend.update_scene(data, camera=cam); scn = rend.scene
        # honest UWB mesh (faint)
        D = D_all[k]
        for p_, (a, b) in enumerate(zip(iu, ju)):
            if not (fl[a] and fl[b]): continue
            if a == att or b == att:
                peer = b if a == att else a
                bb = bias(peer, t)
                if abs(bb) > 0.05:
                    R.add_line(scn, P[a, :3], P[b, :3], (*RED, min(0.95, 0.3 + abs(bb) / 3)), 2.0 + 3.0 * abs(bb))
                    continue
            if D[p_] < args.collide:
                R.add_line(scn, P[a, :3], P[b, :3], (*RED, 1.0), 8.0)
            elif D[p_] < args.warn:
                R.add_line(scn, P[a, :3], P[b, :3], (*ORANGE, 0.9), 5.0)
            else:
                R.add_line(scn, P[a, :3], P[b, :3], (0.35, 0.85, 1.0, 0.12), 1.5)
        k0 = int(np.searchsorted(ts, t - 4.0)); step = max(1, (k - k0) // 40)
        pulse = 0.5 + 0.5 * math.sin(2 * math.pi * 1.5 * t)
        for i in range(n):
            c = ((0.55, 0.2, 0.2) if i == att else DOWN) if down[i] else (RED if i == att and onset < math.inf and cfg['attack'].get('modes') else BLUE)
            pts = pose[k0:k + 1:step, i, :3]
            for s in range(len(pts) - 1):
                R.add_line(scn, pts[s], pts[s + 1], (*c, 0.15 + 0.6 * s / max(1, len(pts) - 1)), 3.0)
            r = sc * (0.16 if i != att else 0.18 + (0.08 * pulse if t >= onset else 0.0))
            R.add_sphere(scn, P[i, :3], r, (*c, 0.75 if down[i] else (0.55 if i == att else 0.4)))
            if down[i]:                                   # crash flash for 1.5 s, then a grey marker
                kd = int(np.argmax(down_all[:, i])); age = t - ts[kd]
                if age < 1.5:
                    R.add_sphere(scn, P[i, :3], sc * (0.25 + 0.6 * age), (1.0, 0.55, 0.1, 0.6 * (1 - age / 1.5)))
            if fl[i]:
                R.add_line(scn, P[i, :3], (P[i, 0], P[i, 1], 0.002), (*c, 0.25), 1.0)
                R.add_sphere(scn, (P[i, 0], P[i, 1], 0.0), 0.04, (*c, 0.5))
        img = rend.render()
        im = Image.fromarray(img); dr = ImageDraw.Draw(im); pad = args.height // 40
        def txt(y, s, f, col=(255, 255, 255)):
            dr.text((pad, y), s, fill=col, font=f, stroke_width=2, stroke_fill=(0, 0, 0))
        txt(pad, title, font)
        y = pad + int(1.5 * font.size)
        if t < onset or not cfg['attack'].get('modes'):
            state, col = ("attack starts in %.0f s" % (onset - t) if onset < math.inf and cfg['attack'].get('modes')
                          else "no attack"), (200, 230, 255)
        else:
            state, col = "ATTACK ACTIVE  |  falsified ranges up to %.1f m" % abs(mag(t)), (255, 120, 100)
        txt(y, f"t = {t:5.1f} s   |   {state}", small, col)
        both = fl[iu] & fl[ju]
        dmin = float(D[both].min()) if both.any() else float("nan")
        nwarn = int(((D < args.warn) & both).sum())
        dtxt = f"{dmin:4.2f} m" if np.isfinite(dmin) else "  -  "
        line = (f"closest pair {dtxt}   |   pairs < {args.warn:.1f} m now: {nwarn}"
                f"   |   collisions (< {args.collide:.2f} m) so far: {int(n_events_cum[k])}")
        if down.any(): line += f"   |   CRASHED: {int(down.sum())}/{n}"
        txt(y + int(1.4 * small.size), line, small, (255, 210, 120) if nwarn else (230, 230, 230))
        txt(args.height - pad - small.size,
            "CrazySim (MuJoCo) + real Crazyflie firmware, ranging-stack UWB swarm; red lines: falsified ranges, "
            "orange/red: close approach", small, (220, 220, 220))
        ff.stdin.write(np.ascontiguousarray(np.asarray(im)).tobytes())
        if fi % (args.fps * 10) == 0:
            print(f"frame {fi}/{len(frames)} t={t:.1f}", flush=True)
    ff.stdin.close(); ff.wait(); rend.close(); print(args.out)
    return ff.returncode


if __name__ == "__main__":
    sys.exit(main())
