"""Build the interactive replays (self-contained HTML pages) from data/*.npz.   python make_replays.py"""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
SAFE, HIT = 0.6, 0.3                       # m, distances marked in the flight replays


def rle(values):
    """[(text, css class) per frame] -> only the frames where the text changes."""
    out = []
    for k, v in enumerate(values):
        if not out or (out[-1][1], out[-1][2]) != v:
            out.append([k, v[0], v[1]])
    return out


def write(name, meta, **data):
    data["meta"] = meta
    page = (HERE / "viewer.html").read_text(encoding="utf-8")
    page = page.replace("__TITLE__", meta["title"]).replace("__DATA__", json.dumps(data, separators=(",", ":"), ensure_ascii=False, default=float))
    (HERE / name).write_text(page, encoding="utf-8")
    print(name, round(len(page) / 1024), "kB")


def flight(source, name, title, sub, start, story, note, frame, ref_t=0, grow=False, **more):
    d = np.load(HERE / "data" / source)
    t = d["t"] - d["onset"]
    keep = (t >= start - 1e-6) & np.isfinite(d["fit"]) | (t >= start - 1e-6) & (t < -15)
    t, pos, est, rep, fit = t[keep], d["pos"][keep], d["est_err"][keep], d["reported"][keep], d["fit"][keep]
    n, liar = pos.shape[1], int(d["attacker"])
    acc = [dict(o=int(o), a=int(a), t=round(float(x - d["onset"]), 2), ok=int(a) == liar) for o, a, x in d["accusations"]]
    for a in acc:
        a["first"] = a["t"] == min(b["t"] for b in acc if b["o"] == a["o"])
    D = np.linalg.norm(pos[:, :, None] - pos[:, None], axis=3)
    iu = np.triu_indices(n, 1)
    near = D[:, iu[0], iu[1]]
    k = near.argmin(1)
    off = np.linalg.norm(est[:, liar], axis=1)
    phase = [("take-off", "") if x < -15 else ("before the attack", "ok") if x < 0 else ("%s lies" % ("D%d" % (liar + 1)), "bad") for x in t]
    good = [sum(a["ok"] and a["t"] <= x for a in acc) for x in t]
    wrong = [sum(not a["ok"] and a["t"] <= x for a in acc) for x in t]
    dash = ("—", "")
    rows = [
        dict(label="Phase", v=[rle(phase)]),
        dict(label="Closest pair (true)", v=[rle([("D%d–D%d: %.2f m" % (iu[0][j] + 1, iu[1][j] + 1, near[i, j]),
             "bad" if near[i, j] < HIT else "warn" if near[i, j] < SAFE else "") for i, j in enumerate(k)])]),
        dict(label="D1–D2 (reported)", v=[rle([("%.2f m" % r, "") if np.isfinite(r) else dash for r in rep[:, 0]])]),
        dict(label="Size of the lie", v=[rle([dash if x < 0 or not np.isfinite(o) else ("%.1f m" % o, "bad" if o > .3 else "") for x, o in zip(t, off)])]),
        dict(label="Distances disagree by", v=[rle([("%.0f cm" % (100 * f), "ok") if np.isfinite(f) else dash for f in fit])]),
        dict(label="Drones that accuse D2", v=[rle([("%d of %d" % (x, n - 1), "ok" if x else "") for x in good])]),
        dict(label="Honest drones accused", v=[rle([(str(x), "warn" if x else "") for x in wrong])]),
    ]
    if grow:
        c = pos.astype(float).mean(1)
        k = np.ones(11) / 11
        v = np.linalg.norm(np.stack([np.convolve(np.pad(np.gradient(c[:, i], t), 5, mode="edge"), k, "valid") for i in range(3)], 1), axis=1)
        rows.insert(1, dict(label="Speed of the whole swarm", v=[rle([("%.1f m/s" % x, "bad" if x > 1 else "") for x in v])]))
        more["spark_data"] = v
    spark = more.pop("spark")(t, near.min(1), more.pop("spark_data", D[:, 0, 1]), rep[:, 0], fit, off)
    meta = dict(n=n, title=title, sub=sub, liar=liar, onset=0, liarText="D2, the liar (true position)", unit="s", fps=10, grid=1, size=.12, trail=60,
                frame=frame, ref=int(np.searchsorted(t, ref_t)), centre=pos[len(pos) // 2].mean(0).round(2).tolist(), d_s=SAFE, d_min=HIT, note=note, fresh=2,
                layers=["est", "acc", "pair", "rings", "trail", "drop", "id", "follow"], **more)
    write(name, meta, t=np.round(t, 2).tolist(), pos=np.round(pos.astype(float), 3).tolist(),
          est=[None if not np.isfinite(e).all() else np.round(np.c_[e, np.zeros(n)].astype(float), 3).tolist() for e in est], acc=[acc], rows=rows, spark=spark, story=[story], **(dict(size=[zoom(pos, 1.1, 0)]) if grow else {}))
    return near.min(1), t


def zoom(pos, margin, floor):
    """View radius per frame: the size of the swarm, smoothed so that the camera moves slowly."""
    r = np.linalg.norm(pos[..., :2] - pos[..., :2].mean(1, keepdims=True), axis=2).max(1)
    r = np.maximum.accumulate(np.maximum(r, floor))
    k = np.hanning(41)
    return np.round(margin * np.convolve(np.pad(r, 20, mode="edge"), k / k.sum(), "valid"), 2).tolist()


def closed_loop(source, name, title, sub, lies, views, story, note, spark_max, spark_cap, **more):
    """The same run with lies of different sizes; view 0 is the run without a lie."""
    d = np.load(HERE / "data" / source)
    t, P = d["t"], d["pos"].astype(float)
    P[..., 2] += 1.0                                     # the model is relative: height above ground is for display
    n, liar = P.shape[2], 1
    iu = np.triu_indices(n, 1)
    near, wide, bias = [], [], []
    for p, (step, top) in zip(P, lies):
        m = np.linalg.norm(p[:, iu[0]] - p[:, iu[1]], axis=2)
        near.append(m), wide.append(m.max(1))
        bias.append(np.minimum(top, step * np.floor(np.maximum(t, 0) + 1e-6)))
    speed = [np.linalg.norm(np.gradient(p, t, axis=0), axis=2).max(1) for p in P]
    rows = [dict(label="Length added to D2's distances", v=[rle([("%.2g m" % b, "bad" if b else "") for b in x]) for x in bias]),
            dict(label="Closest pair", v=[rle([("%.1f m" % x, "bad" if x < HIT else "warn" if x < SAFE else "") for x in m.min(1)]) for m in near]),
            dict(label="Width of the swarm", v=[rle([("%.0f m" % x, "bad" if x > 1.25 * w[0] else "ok") for x in w]) for w in wide]),
            dict(label="Fastest drone", v=[rle([("%.0f m/s" % x, "") for x in w]) for w in speed])]
    spark = dict(max=spark_max, cap=spark_cap, series=[dict(c=c, y=clean(w, 1)) for c, w in zip(("acc", "warn", "bad")[-len(P):] if len(P) == 3 else ("acc", "bad"), wide)])
    r0 = float(np.linalg.norm(P[0, 0, :, :2] - P[0, 0, :, :2].mean(0), axis=1).max())
    meta = dict(n=n, title=title, sub=sub, liar=liar, onset=0, liarText="D2, the liar", unit="s", fps=10, grid=1, trail=40, centre=[0, 0, 1], multi=1, view=len(P) - 1,
                d_s=SAFE, d_min=HIT, note=note, views=views, victims=[i for i in range(n) if i != liar], fresh=2,
                layers=["ghost", "links", "pair", "trail", "drop", "id", "follow"], **more)
    write(name, meta, t=np.round(t, 2).tolist(), pos=[np.round(p, 2).tolist() for p in P], est=None, bias=[np.round(b, 2).tolist() for b in bias], acc=[[]] * len(P),
          size=[zoom(p, 1.08, r0) for p in P], rows=rows, spark=spark, story=story, )


def clean(y, n=3):
    return [None if not np.isfinite(v) else round(float(v), n) for v in y]


def simulator(name, title, sub, keys, views, story, note, onset, **more):
    d = np.load(HERE / "data" / "simulator_15_drones.npz")
    n, liar = 15, 1
    pos = np.concatenate([d["pos"], np.full(d["pos"].shape[:2] + (1,), 3.0)], 2)      # flat simulator: height is for display
    t = np.arange(len(pos)) - onset
    accs, counts = [], []
    for key in keys:
        m = d[key]
        acc = [dict(o=i, a=j, t=int(m[i, j]) - onset, ok=bool(j == liar and onset > 0)) for i in range(n) for j in range(n) if m[i, j] >= 0]
        for a in acc:
            a["first"] = a["t"] == min(b["t"] for b in acc if b["o"] == a["o"])
        accs.append(sorted(acc, key=lambda a: a["t"]))
        first = {}
        for a in acc:
            if a["first"]:
                first.setdefault(a["o"], []).append(a)
        right = [sum(len(f) == 1 and f[0]["ok"] and f[0]["t"] <= c for f in first.values()) for c in t]
        wrong = [sum(not any(a["ok"] for a in f) and f[0]["t"] <= c for f in first.values()) for c in t]
        both = [sum(len(f) > 1 and any(a["ok"] for a in f) and f[0]["t"] <= c for f in first.values()) for c in t]
        counts.append(dict(right=right, wrong=wrong, both=both, all_ok=[sum(a["ok"] and a["t"] <= c for a in acc) for c in t],
                           all_bad=[sum(not a["ok"] and a["t"] <= c for a in acc) for c in t]))
    rows, spark = more.pop("table")(counts, t)
    meta = dict(n=n, title=title, sub=sub, liar=liar, onset=onset and 0, unit="cycle", signed=bool(onset), fps=8, grid=2, size=.42, trail=25, frame=.92,
                centre=[0, 0, 3], d_s=1.2, d_min=1.2, note=note, views=views, fresh=6, **more)
    ramp = np.minimum(3.0, 1.2 * np.floor(np.maximum(t, 0) / 10)) * bool(onset)      # staircase: +1.2 m every 10 cycles, at most 3 m
    write(name, meta, t=t.tolist(), pos=np.round(pos.astype(float), 2).tolist(), est=None, bias=np.round(ramp, 2).tolist(), acc=accs, rows=rows, spark=spark, story=story)
    return counts


def distance_spark(t, near, d12, rep, fit, off):
    return dict(max=4, marks=[dict(y=HIT, c="bad")], cap="Distance D1–D2 in metres: true (blue), reported (orange, dashed). Red line: 0.3 m. Click to jump.",
                series=[dict(c="acc", y=clean(d12, 2)), dict(c="org", dash=1, y=clean(rep, 2))])


def speed_spark(t, near, speed, rep, fit, off):
    return dict(max=4, cap="Speed of the whole swarm (blue) and size of the lie in metres (red), 0 to 4. Click to jump.",
                series=[dict(c="acc", y=clean(speed, 2)), dict(c="bad", y=clean(np.where(t < 0, np.nan, off), 2))])


def contradiction_spark(t, near, d12, rep, fit, off):
    return dict(max=1.7, cap="Size of the lie (red) and disagreement of the distances (blue), 0 to 1.7 m. Click to jump.",
                series=[dict(c="bad", y=clean(np.where(t < 0, np.nan, off), 2)), dict(c="acc", y=clean(fit))])


def blame_table(c, t):
    pick = lambda key, cls: [rle([(str(x), cls if x else "") for x in k[key]]) for k in c]
    rows = [dict(label="First accusation: the liar", v=pick("right", "ok")), dict(label="First accusation: honest drone", v=pick("wrong", "warn")),
            dict(label="First accusation: both at once", v=pick("both", "")), dict(label="Accusations of the liar", v=pick("all_ok", "ok")),
            dict(label="Accusations of honest drones", v=pick("all_bad", "warn"))]
    return rows, dict(max=14, cap="Accusations so far: of the liar (green) and of honest drones (orange). Click to jump.",
                      series=[dict(view=v, c=c1, y=k[key]) for v, k in enumerate(c) for c1, key in (("good", "all_ok"), ("org", "all_bad"))])


def witness_table(c, t):
    rows = [dict(label="False accusations (of 182)", v=[rle([(str(x), "bad" if x else "ok") for x in k["all_bad"]]) for k in c]),
            dict(label="False distances", v=[rle([("0", "ok") for _ in t])])]
    return rows, dict(max=182, cap="False accusations so far, 0 to 182: honest witnesses (blue), one lying witness (orange). Click to jump.",
                      series=[dict(c="acc", y=c[0]["all_bad"]), dict(c="org", y=c[1]["all_bad"])])


if __name__ == "__main__":
    flight("flight_6_drones.npz", "r1_one_liar_breaks_the_formation.html", "R1 · One drone lies. The formation breaks.",
           "Six simulated Crazyflie drones · Crazyflie firmware in CrazySim · fictitious-point attack · seed 5", -19.5,
           [dict(t=-19.5, text="Six drones take off. They have no GNSS: they know each other's place only from the distances that they measure by radio (UWB)."),
            dict(t=-14, text="The drones hold a ring. All distances are true, so each × (the place that the distances give) sits on its drone."),
            dict(t=0, text="D2 starts to lie. It reports distances that belong to a place where it is not, and this place moves away from it by 7.5 cm every second."),
            dict(t=8, text="The other drones steer by the reported place of D2, not by the true one. The ring loses its shape."),
            dict(t=12.9, text="D3 is the first drone to accuse D2 (green arrow). In this experiment nobody acts on an accusation, so the flight goes on."),
            dict(t=21, text="D1, D4 and D6 accuse D2 as well. D1 and D4 also accuse each other, and both are honest (orange arrows)."),
            dict(t=25.5, text="D1 now closes in on the true D2. By the reported distances, D2 is still far away."),
            dict(t=29.2, text="D1 and D2 come within 0.18 m of each other, while the reported distance between them stays above 1 m. Real drones could collide here.")],
           "Recorded flight. The accusations come from running the detector on the radio log of this flight. Positions drift as a whole because there is no absolute reference.",
           1.1, events=[dict(t=0, text="D2 starts to lie"), dict(t=12.9, text="first accusation"), dict(t=29.4, text="below 0.3 m")], spark=distance_spark)
    flight("flight_12_drones.npz", "r2_the_lie_that_fits_the_geometry.html", "R2 · The perfect lie: every distance agrees.",
           "Twelve simulated Crazyflie drones · Crazyflie firmware in CrazySim · smart fictitious-point attack · seed 1", -10,
           [dict(t=-10, text="Twelve drones hold a ring by radio distances only. All distances are true: each × sits on its drone."),
            dict(t=0, text="D2 starts to lie to everyone at once. It shifts every distance so that all of them describe the same false place."),
            dict(t=8, text="The lie grows, yet no distance contradicts another: the disagreement stays at the level of measurement noise (blue curve). The geometry gives no hint."),
            dict(t=20, text="The false place is now 1.5 m from the true one. D1 accuses D2. It is the only one of eleven drones that does."),
            dict(t=27, text="Ten drones still trust D2. This is the strongest attack in the paper.")],
           "Recorded flight; the replay starts after take-off, 10 s before the lie. The accusation comes from running the detector on the radio log of this flight.",
           1.0, events=[dict(t=0, text="D2 starts to lie"), dict(t=20.05, text="only accusation")], off=["rings", "pair"], spark=contradiction_spark)
    simulator("r3_who_accuses_whom.html", "R3 · Who accuses whom?", "Fifteen drones follow a path · distance-level simulator · staircase attack on three drones · seed 1",
              ["full", "no_layer1"], [dict(name="Reference detector", short="Reference"), dict(name="Without Layer 1", short="Without L1")],
              [[dict(t=-60, text="Fifteen drones fly in formation. Each drone checks its neighbours, and nobody has accused anybody."),
                dict(t=0, text="The attack begins. After ten cycles, D2 adds length to its distances to D7, D8 and D12 (red lines): 1.2 m, then 2.4 m, then 3 m."),
                dict(t=11, text="The three drones that D2 lies to accuse it at once: their own measurements show the lie."),
                dict(t=40, text="The other drones only see that some distances disagree. They must work out who is to blame."),
                dict(t=85, text="D4 blames the wrong drone first: it accuses D7, a victim of the lie (orange). Later D1 does the same to D8."),
                dict(t=116, text="More drones accuse D2, but honest drones are blamed as well."),
                dict(t=170, text="Over 20 runs, 64% of the first accusations are correct with the reference detector, and 98% without Layer 1. Switch to \u201cWithout Layer 1\u201d to compare.")],
               [dict(t=-60, text="The same run, but evidence from Layer 1 (the check of a single distance over time) does not count."),
                dict(t=0, text="The attack is the same: D2 adds up to 3 m to its distances to D7, D8 and D12 (red lines)."),
                dict(t=11, text="The three drones that D2 lies to accuse it as fast as before."),
                dict(t=40, text="Nobody blames an honest drone during this time. With Layer 1, the first wrong accusations come at cycles +85 and +101."),
                dict(t=129, text="The other drones start to accuse. In this run, no drone names only an honest one first."),
                dict(t=170, text="Over 20 runs, 98% of the first accusations are correct without Layer 1, and 64% with it. Honest drones are still accused later.")]],
              "Recorded simulator run. One cycle: every pair measures its distance once. The simulator is flat; the height is only for display.", 60,
              table=blame_table, victims=[6, 7, 11], liarText="D2, the liar", events=[dict(t=0, text="attack begins")],
              layers=["acc", "links", "trail", "drop", "id", "follow"])
    simulator("r4_one_lying_witness.html", "R4 · No distance is false. One witness lies.", "Fifteen drones follow a path · distance-level simulator · no false distance · seed 1",
              ["honest_witness", "lying_witness"], [dict(name="All witnesses honest", short="Honest", honest=1), dict(name="D2 lies as a witness", short="D2 lies")],
              [[dict(t=0, text="Fifteen drones measure true distances. For each measurement, a third drone listens and reports what it heard: the witness."),
                dict(t=60, text="All witnesses are honest, so every check agrees. In 250 cycles nobody is accused. Switch to \u201cD2 lies as a witness\u201d to compare.")],
               [dict(t=0, text="All distances are still true. But when D2 is the witness, it reports 4 m too much."),
                dict(t=3, text="The two drones of the pair each trust their own measurement, so each blames the other (orange)."),
                dict(t=30, text="D2 is the witness of ever more pairs, and the accusations spread over the swarm. Nobody suspects D2."),
                dict(t=104, text="At the end, every honest drone accuses every other honest drone: 182 false accusations. The design needs honest witnesses.")]],
              "Recorded simulator run. One cycle: every pair measures its distance once, with one witness. The simulator is flat; the height is only for display.", 0,
              table=witness_table, view=1, onlyWrong=1, liarText="D2, the lying witness", events=[], layers=["acc", "trail", "drop", "id", "follow"])
    closed_loop("closed_loop_12_drones.npz", "r5_one_liar_tears_the_swarm_apart.html", "R5 · One liar tears a swarm of twelve apart.",
                "Twelve drones hold a ring · closed-loop Python model · D2 enlarges its distances to all others, up to 3 m · seed 1", [(0, 0), (.6, 3.0)],
                [dict(name="No attack", short="No attack", honest=1), dict(name="D2 lies", short="D2 lies")],
                [[dict(t=-6, text="Twelve drones hold a ring without GNSS and without ground anchors. They steer only by the distances that they measure between them."),
                  dict(t=2, text="Nobody lies, and the ring stays 12 m wide until the end. Switch to \u201cD2 lies\u201d to see the same run with one attacker.")],
                 [dict(t=-6, text="Twelve drones hold a ring without GNSS and without ground anchors. They steer only by the distances that they measure between them."),
                  dict(t=0, text="D2 starts to lie: it makes its distance to every other drone longer, by 0.6 m more each second, up to 3 m (the spacing of the ring)."),
                  dict(t=4, text="The drones try to reach positions that satisfy all distances. No such positions exist, so the ring bends. Dashed circles: the same swarm without the lie."),
                  dict(t=8, text="The shape collapses. Eleven honest drones, with working radios and motors, no longer agree on where they are."),
                  dict(t=11, text="The swarm flies apart. Its drones move at up to 6 m/s, and neighbours pass within about 1 m of each other."),
                  dict(t=16, text="Within 16 s, the swarm grew from 12 m to 65 m. One liar was enough. Nobody had to jam a radio or break any encryption.")]],
                "New run of the model of the paper's 660-run sweep. No drone defends itself here. In that sweep, a lie of this size broke the ring in all 10 runs. The height is only for display.",
                70, "Width of the swarm, 0 to 70 m: without the lie (blue) and with it (red). Click to jump.", size=.26, events=[dict(t=0, text="D2 starts to lie"), dict(t=8, text="ring collapses")], off=["pair"])
    flight("flight_6_drones_seed3.npz", "r6_one_liar_carries_the_swarm_away.html", "R6 · One liar carries the whole swarm away.",
           "Six simulated Crazyflie drones · Crazyflie firmware in CrazySim · fictitious-point attack · seed 3", -10,
           [dict(t=-10, text="Six drones hold a ring. They have no GNSS and no ground anchors. The swarm as a whole drifts slowly, by about 0.1 m every second."),
            dict(t=0, text="D2 starts to lie. Its distances describe a place where it is not, and this place moves away from it."),
            dict(t=6.4, text="D3 accuses D2 (green arrow). In this experiment nobody acts on an accusation."),
            dict(t=10, text="The others steer by a D2 that is not where they think it is. Their corrections no longer cancel out, and the whole swarm starts to move."),
            dict(t=20, text="The ring breaks: D2 passes D3 at 0.8 m, less than a third of their spacing. All five honest drones accuse D2 by now or within a second."),
            dict(t=25, text="The swarm has lost its formation and still gains speed. It has no outside reference that could show this."),
            dict(t=28, text="After 30 s, the swarm moves at more than 3 m/s and has flown almost 40 m, though its only order was to stay in place.")],
           "Recorded flight. The accusations come from running the detector on the radio log of this flight. The view follows the swarm; look at the grid and the trails to see it move.",
           1.1, grow=True, events=[dict(t=0, text="D2 starts to lie"), dict(t=6.4, text="first accusation"), dict(t=21, text="ring breaks")], off=["rings"], spark=speed_spark)
    closed_loop("closed_loop_6_drones.npz", "r7_how_big_must_the_lie_be.html", "R7 · How big must the lie be?",
                "Six drones hold a ring with 3 m spacing · closed-loop Python model · D2 enlarges its distances to all others · seed 1", [(0, 0), (.15, .75), (.3, 1.5)],
                [dict(name="No lie", short="No lie", honest=1), dict(name="Lie of 0.75 m", short="0.75 m"), dict(name="Lie of 1.5 m", short="1.5 m")],
                [[dict(t=-6, text="Six drones hold a ring by distances only. Nobody lies, and the ring keeps its shape. Choose a lie below to compare the same run.")],
                 [dict(t=-6, text="The same run. D2 is honest for now."),
                  dict(t=0, text="D2 makes its distances longer, up to 0.75 m: a quarter of the spacing."),
                  dict(t=6, text="The ring is dented. D2 sits closer to its neighbours than it should, but the swarm holds together. In a sweep of 660 runs, lies up to this size broke the ring in 2 of 320 runs.")],
                 [dict(t=-6, text="The same run. D2 is honest for now."),
                  dict(t=0, text="D2 makes its distances longer, up to 1.5 m: half of the spacing."),
                  dict(t=6, text="At first the ring is only dented, as with the smaller lie."),
                  dict(t=13, text="Then the shape gives way. D1 and D2 pass each other at 0.36 m."),
                  dict(t=20, text="The ring does not recover: drones cross the swarm at high speed. In the sweep, lies of this size broke the ring of six drones in 33 of 80 runs.")]],
                "New run of the model of the paper's 660-run sweep. No drone defends itself here. In this model the whole swarm drifts, also without a lie. The height is only for display.",
                12, "Width of the swarm, 0 to 12 m: no lie (blue), 0.75 m (orange), 1.5 m (red). Click to jump.", size=.12, events=[dict(t=0, text="D2 starts to lie")], off=["ghost"])
    index = (HERE / "index.html").read_text(encoding="utf-8")
    assert all(p.name in index for p in HERE.glob("r[0-9]_*.html"))
