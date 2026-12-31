# Range falsification in UWB drone swarms: simulator, detector and analysis

Code and results for the paper *Who Lied? Detecting and Attributing Range-Falsification Attacks in GNSS-Denied UWB Drone Swarms* (Aviram Zilberman and
Nadav Schweitzer, The Jerusalem College of Technology).

One compromised drone falsifies its ranges. Every other drone runs the same local detector:
an innovation test per link (Layer 1), a robust geometric consistency check (Layer 2), and a
cross-check of the ranging exchange with a third-party witness (Layer 3).

[![Twelve drones: one lies about its distances, and the swarm flies apart](visualizations/r5_one_liar_tears_the_swarm_apart.gif)](visualizations)

**Seven interactive 3-D replays explain the main results: see [`visualizations/`](visualizations).**

## Quick start

    pip install -r requirements.txt
    python simulate.py            # one run with the default configuration
    python evaluate.py connectivity=2 --cycles 250   # a small sweep; see --help

Runs are deterministic for a given seed.

## Contents

| Path | Content |
|---|---|
| `simulate.py`, `model.py`, `ranging.py`, `ekf.py`, `detection.py` | distance-level simulator and detector |
| `evaluate.py` | parameter sweeps |
| `animate.py` | animation of one run |
| `review_analysis/` | compiled detector, precision, first accusations, swarm size (has its own README) |
| `paper_replays/` | threshold sweep, ablation, radio-range and Layer 2 tables, figures (has its own README) |
| `revision_2026_12/` | 660 new runs and the main tables of the revised paper: proposed rule, new seeds, larger NLOS errors, attacker position, warning test (has its own README) |
| `crazysim/` | attack plugin, campaign settings and scoring for the software-in-the-loop flights |
| `consequence_model/` | pure-Python model of the physical consequences |
| `results_sim/stageA/` | per-run results of the sweeps in the paper |
| `results_sim/crazysim*/`, `results_sim/detector_calibration/` | derived results of the software-in-the-loop flights |
| `results_sim/fictitious_replays/` | detector replays and position errors of the eight fictitious-point flights |
| `visualizations/` | seven self-explanatory interactive 3-D replays of simulation runs, with script and data |
| `tools/` | tables and calibration |

## Software-in-the-loop part

`crazysim/` and `consequence_model/` import the ranging firmware's radio model, which is not
part of this repository. Set `RANGING_ROOT` to its folder to run them. The flights used
CrazySim (base commit `3ec8b55`) with crazyflie-firmware `aa6571d` and crazyflie-simulation
`89d8cf7`, plus the authors' own changes. The derived results are
included; the raw recordings are not.

All results come from simulation.

## Licence

MIT, see `LICENSE`. To cite this work, see `CITATION.cff`.
