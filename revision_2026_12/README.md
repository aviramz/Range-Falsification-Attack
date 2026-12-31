# Runs and tables of the revised paper (December 2026)

660 new simulator runs and the analysis behind the main tables. The simulator is unmodified. Radio range and protocol
roles are enforced in all of these tables. *Proposed rule*: evidence from Layers 2 and 3 only, and one accusation per
drone, or "undecided". *Full score*: the earlier score that also uses Layer 1.

    pip install -r ../requirements.txt
    python print_tables.py                 # Tables 3-6 from results/, needs no recordings

To repeat everything:

    export RFS_SIM=$(cd .. && pwd) RFS_REC2=$PWD/rec_base RFS_REC_NEW=$PWD/rec_new
    python ../paper_replays/rec2.py        # 410 runs, seeds 1-20 (about 30 min on 2 cores, 220 MB)
    python runs.py                         # 660 runs, incl. new seeds 41-60 (about 40 min, 320 MB)
    python outcomes.py && python print_tables.py
    python ablation_and_warnings.py; python details.py; python sil_tables.py

| Paper | Script | Stored result |
|---|---|---|
| Tables 3, 4, 5, 6 | `outcomes.py`, `print_tables.py` | `results/outcomes.json`, `results/tables_3_to_6.txt` |
| Tables 7, 8, 9, evidence decay | `ablation_and_warnings.py` | `results/tables_7_to_9.txt` |
| Table 11, closed-loop counts, per-run harm of Table S12 | `sil_tables.py` (uses `results_sim/`) | `results/sil_tables.txt` |
| Numbers in the text (witnesses, fictitious point, CUSUM) | `details.py` | `results/details.txt` |
| Figures 1, 8 | `fig_swarm_and_error.py OUT_DIR` | |
| Figures 6, 7 | `fig_outcomes.py OUT_DIR` | |

Tags in `outcomes.json`: `hear*` hearing range, `V*` victims, `N*` swarm size, `att*` attacker index, `new_*` seeds 41-60,
`nlos_mid` 0.1-0.5 m, `nlos_strong` 0.3-1 m, `strongblind` the same without the NLOS label, `ceil_*` final bias,
`common` the same bias on all links. Suffix `_nowit`: without witness; `_nogate`: without the accumulated residual.
In every entry, `T` counts the drones that accuse the attacker (`att`), an honest drone (`hon`), are undecided (`tie`), or
stay silent (`none`).

The recordings are not stored here because of their size. The simulator is deterministic, so they can be recreated.
