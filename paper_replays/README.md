Replays behind the threshold, ablation and range tables of the paper.
The simulator is unmodified. Needs numba, scipy, matplotlib.

    export RFS_SIM=/path/to/this/repository  RFS_REC2=/path/for/recordings
    python rec2.py      # 410 flights, evidence recorded per term (~30 min on 2 cores)
    python rec3.py      # 80 flights: new seeds 21-40 and the 0.5 m smart staircase (~6 min)

| Script | Paper |
|---|---|
| a2.py | Table "Declaration threshold", evidence half-life, single-layer baselines |
| a3.py | Ablation over all attack scenarios (Table "Ablation" uses default and smart ramp) |
| a4.py | New seeds, range-enforced fictitious point, paired robust-vs-plain test, bootstrap intervals of all tables |
| l2.py | Table "Layer 2 alone" |
| mc.py | False-alarm probability of the witness-residual gate |
| figs.py OUT_DIR | All evaluation figures |

"Range enforced": a drone uses evidence only about drones within the hearing range; the aggregate term averages over those links only.
"Protocol roles": the two-party check exists only for the lower-addressed drone of a pair, and never against an attacker that initiates.
