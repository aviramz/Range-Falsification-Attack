"""Write attack configs and runner job scripts for the CrazySim campaign
(ranging-stack cross-check, Stage C/D). Usage: python make_campaign.py NAME FIRST_JOB_NO
Run settings follow ranging-stack's PD4 campaign (ring, 3 m, realistic medium,
build_swarm_v13) so the no-attack runs are comparable with PD4."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from attack_medium import uwb_protocol

NAME, FIRST = sys.argv[1], int(sys.argv[2])
paper = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.abspath(__file__))
JOBS = os.environ.get("JOBS_DIR", "./jobs")
ATT = 1                                  # address 2, as ATTACKER = 1 in the paper simulator
RUNS = {6: dict(seconds=50, start=6, onset=20.0, seeds=[1, 2, 3, 4, 5]),
        12: dict(seconds=60, start=8, onset=25.0, seeds=[1, 2, 3])}

def roles(n):
    rows = {i - 1: [r - 1 for r in resp] for i, resp in uwb_protocol.balanced_schedule(n)}
    initiators_of_att = sorted(i for i, resp in rows.items() if ATT in resp)   # attacker responds to these
    responders_of_att = rows.get(ATT, [])                                    # attacker initiates to these
    return initiators_of_att, responders_of_att

def configs(n, onset):
    ini, res = roles(n)
    stair = dict(profile="staircase", step_m=0.3, step_every_s=1.0, max_m=1.5)
    ramp = dict(profile="ramp", max_m=1.5, ramp_s=20.0)
    base = dict(attacker=ATT, onset_s=onset)
    return {
        "none":        dict(base, modes=[], victims=[]),
        "report_stair": dict(base, modes=["report"], victims=ini, **stair),
        "report_ramp":  dict(base, modes=["report"], victims=ini, **ramp),
        "delay_stair":  dict(base, modes=["delay_resp"], victims=ini, **stair),
        "final_stair":  dict(base, modes=["final_stamp"], victims=res, **stair),
        "fict_ramp":    dict(base, modes=["report", "final_stamp"], victims=[], profile="fictitious_point",
                             max_m=1.5, ramp_s=20.0),
    }

cfg_dir = os.path.join(HERE, "configs", NAME); os.makedirs(cfg_dir, exist_ok=True)
out = f"{paper}/results_sim/crazysim/{NAME}"
k = FIRST
for n, rp in RUNS.items():
    for cname, att in configs(n, rp["onset"]).items():
        cfg_file = os.path.join(cfg_dir, f"n{n}_{cname}.json")
        json.dump({"attack": att}, open(cfg_file, "w"), indent=1)
        for seed in rp["seeds"]:
            tag = f"n{n}_{cname}_seed{seed}"
            job = os.path.join(JOBS, f"sim_{k}_ccs_{tag}.sh")
            with open(job, "w") as fh:
                fh.write(f""". ./jobs/env.sh
cd ./ranging/sim/crazysim
export RANGING_ROOT=./ranging
CF2_SWARM_BIN=$CRAZYSIM_ROOT/crazyflie-firmware/sitl_make/build_swarm_v13/cf2 \\
python run_swarm.py --structure ring --n {n} --spacing 3 --scenario hold --seconds {rp['seconds']} --start {rp['start']} \\
  --seed {seed} --medium realistic --plugin {paper}/crazysim/attack_medium.py:AttackMedium \\
  --uwb-extra {paper}/crazysim/configs/{NAME}/n{n}_{cname}.json --trace-frames \\
  --tag {tag} --out {out} --results {out}/campaign.jsonl | tail -1 | cut -c1-300
""")
            print(job)
            k += 1
for n in RUNS:
    print(n, "attacker responds to", roles(n)[0], "initiates to", roles(n)[1])
