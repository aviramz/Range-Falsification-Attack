# Additional analyses

Additional analyses behind the paper. The simulator itself
is not modified: `fast.py` patches it at run time with a compiled Layer 2 and
records the detector's per-cycle inputs, so declaration rules and witness models
can be evaluated on the same flights. Needs `requirements.txt` plus `numba`.

    python review_analysis/check_fast.py                 # compiled code vs. published seeds
    python review_analysis/flights.py [WORKERS]          # 790 flights, ~50 min on 2 cores
    python review_analysis/run_victims6.py               # 60 flights, N=20 with 6 victims, ~11 min
    python review_analysis/declaration_rule.py           # etc.; each prints its table

Recordings (about 450 MB) go to `$RFS_REC`, default `review_analysis/rec` (git-ignored).

| Script | Output in `results/` | Paper |
|---|---|---|
| `declaration_rule.py` | `declaration_rule_all_tables.txt` | not adopted; also checks that all 850 rows of `results_sim/stageA` are reproduced |
| `glitch_and_witness.py` | `glitch_and_witness_experiments.txt` | (witness limits); the one-off alarm test is not in the paper |
| `precision_first_accusation.py` | `precision_and_first_accusation.txt` | Precision columns,Table 6 |
| `firmware_order_bounds.py` | `firmware_precision_and_order_bounds.txt` |Table 10 |
| `bystander_coverage.py` | `bystander_coverage.txt` | Byst. columns, Tables 1-3 |
| `swarm_size_victims.py` | `swarm_size_victims.csv`, `swarm_size_victims_vs_bystanders.txt` |Table 5, Fig. 8 |

## Definitions
- old rule (paper): evidence above 3 for two consecutive cycles.
- new rule (W): a Layer 3 alarm counts only if another Layer 3 alarm on the same link was raised in the previous W cycles; declare when evidence exceeds 3.
- witness `indep`: true distance + noise (the simulator's model); `dep`: also inherits the attacker's bias on the witness's own link.
- `fict`/`ramp` lines: (witnesses, aggregation, witness model, residual gate, rule); `ramp, n`: the same ramped bias on n links.
- `lie` lines: (witnesses, aggregation, lie in m, residual gate, rule).
- firmware bounds: `sure` = certainly accused the attacker first; `lo_h` = lower bound on drones that accused an honest drone first. The saved files hold the times of false declarations, not who made them.

