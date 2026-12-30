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


def flight(source, name, title, sub, start, story, note, frame, ref_t=0, **more):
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
    spark = more.pop("spark")(t, near.min(1), D[:, 0, 1], rep[:, 0], fit, off)
    meta = dict(n=n, title=title, sub=sub, liar=liar, onset=0, liarText="D2, the liar (true position)", unit="s", fps=10, grid=1, size=.12, trail=60,
                frame=frame, ref=int(np.searchsorted(t, ref_t)), centre=pos[len(pos) // 2].mean(0).round(2).tolist(), d_s=SAFE, d_min=HIT, note=note, fresh=2,
                layers=["est", "acc", "pair", "rings", "trail", "drop", "id", "follow"], **more)
    write(name, meta, t=np.round(t, 2).tolist(), pos=np.round(pos.astype(float), 3).tolist(),
          est=[None if not np.isfinite(e).all() else np.round(np.c_[e, np.zeros(n)].astype(float), 3).tolist() for e in est], acc=[acc], rows=rows, spark=spark, story=[story])
    return near.min(1), t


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
    index = (HERE / "index.html").read_text(encoding="utf-8")
    assert all(p.name in index for p in HERE.glob("r[0-9]_*.html"))
