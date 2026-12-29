"""
simulate.py
===========
Orchestrates the full simulation:

  1. n drones organized in a fixed 2D formation (a well-spread sunflower/
     Fibonacci disk layout, scalable to any N -- see generate_formation()).
     The attacker is fixed; its victims are chosen at random (reproducibly,
     via a seeded generator) and it falsifies its reported range to all of
     them simultaneously (see N_VICTIMS below).
  2. Ranging + EKF + formation guidance + collision-safety filter run
     every cycle exactly as in the paper's pipeline (Sec. 5.2). No
     mitigation is applied to a flagged link -- consistent with the
     paper's explicit scope (Sec. 3): detection and attribution only,
     response is out of scope. Physical danger (Part 1) is retained for
     context but is no longer the focus of this simulation -- detection
     and attribution (Part 2) is.
  3. In parallel (not causally affecting the physics), every layer of
     the detection architecture (Sec. 6) observes the same ranging
     stream and produces its diagnostics -- Part 2, including how many
     of the N-1 other drones have independently detected and identified
     the attacker.

Outputs (written to ./outputs/):
  part1_trajectories.png     - ground-truth flight paths
  part1_min_separation.png   - true distance on every pair vs. time
  part2_layer1.png           - NIS and two-sided CUSUM on a representative victim's link
  part2_layer2.png           - Layer-2 leave-one-out attribution score per node
  part2_evidence.png         - combined per-neighbor evidence E_i(j) (Sec. 6.4)
  part2_detection_count.png  - number of drones that have identified the attacker, over time
  summary.txt                - key numbers, including final detection count
"""
from __future__ import annotations
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model import SwarmState, FormationGuidance, CollisionSafetyFilter
from ekf import RelativeRangeEKF
from ranging import AttackConfig, RangingCycle
from detection import (PerLinkGate, leave_one_out_scores, robust_leave_one_out_scores,
                       layer3_check, EvidenceTracker, local_matrix_confidence,
                       TemporalDeltaTracker, AdaptiveLayer3Gate, third_witness_check,
                       WitnessResidualGate, kinematic_plausibility_flag)

OUT = os.path.join(os.path.dirname(__file__), "outputs")
os.makedirs(OUT, exist_ok=True)

# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
RNG_SEED = 7
N = 15
DT = 0.15
CYCLES = 420
SIGMA_RANGE = 0.05          # UWB range measurement noise, std (m)
PROCESS_NOISE_Q = 0.02      # trusts its own constant-velocity model somewhat
                             # more than a fully responsive tracker would;
                             # enough for CUSUM to accumulate a persistent
                             # signal from the staircase attack (Sec. 6.1)
                             # while still reacting realistically for control
D_MIN = 1.2                 # collision radius (m)
KP, KD, A_LIMIT = 2.0, 2.5, 3.0
SAFETY_ALPHA = 2.5

ATTACKER = 1   # index into the generated formation (see generate_formation below)
ATTACK_DIRECTION = "enlarge"
ATTACK_MAGNITUDE_M = 3.0    # a real, binding ceiling now (not the old
                             # "non-binding" placeholder from when large
                             # sustained bias was needed to force a
                             # collision): detection (Sec. 6) triggers
                             # easily from a modest, bounded lie, and an
                             # unbounded 40+ m bias was causing the
                             # directly-affected drones to fly off in
                             # unrealistic excursions -- unnecessary now
                             # that physical danger is not the point
ATTACK_ONSET_CYCLE = 60
ATTACK_PROFILE = "staircase"  # one of: constant, staircase, ramp,
                               # oscillating, intermittent, none -- see
                               # ranging.py's AttackConfig docstring for
                               # what each stresses. Swept explicitly in
                               # evaluate.py's profile-comparison experiment.
ATTACK_STEP_EVERY = 10      # staircase: +ATTACK_STEP_SIZE_M every this many cycles
ATTACK_STEP_SIZE_M = 1.2
ATTACK_RAMP_CYCLES = 200     # ramp profile: cycles to reach magnitude_m
ATTACK_AMPLITUDE_M = 3.0     # oscillating profile: sinusoid amplitude
ATTACK_PERIOD_CYCLES = 80    # oscillating profile: sinusoid period
ATTACK_PULSE_ON_CYCLES = 40  # intermittent profile: cycles biased "on"
ATTACK_PULSE_OFF_CYCLES = 40 # intermittent profile: cycles reverted "off"
N_VICTIMS = 3                # attacker falsifies its reported range to this
                             # many other drones simultaneously, each an
                             # independent falsified link

# ---- Partial connectivity (Sec. 3 / Sec. 6.2) ----
# Ranging itself is still full-mesh every cycle (every drone directly
# ranges with every other drone, per the TDMA schedule, Sec. "TDMA Mesh
# Schedule") -- so Layer 1 and Layer 3 are UNAFFECTED by this: they only
# ever use a drone's own direct measurement to the attacker, which always
# exists. What partial connectivity limits is OVERHEARING other pairs'
# broadcasts for Layer 2's geometric consistency check (Sec. 6.2), which
# needs several OTHER drones' mutual distances, not just its own. A drone
# far from the rest of a sparse cluster may simply not have enough nearby
# structure to run a meaningful Layer 2 check on a distant node, even
# though it still has a perfectly good direct (Layer 1/3) measurement to
# it -- this models that limitation honestly rather than assuming global
# broadcast visibility (see detection.py's "full connectivity" note,
# which this replaces with an actual partial model).
HEARING_RANGE_M = 12.0  # a drone can only use ANOTHER pair (i,j)'s
                          # broadcast distance for Layer 2 if at least one
                          # of i, j is within this range of it -- chosen
                          # near the formation's median pairwise distance
                          # (~12m for the default N=15 layout), giving
                          # genuine partial (not all-or-nothing) coverage
LAYER2_MODE = "robust"  # "plain" (unweighted classical MDS, the
                          # simplification this simulation used everywhere
                          # before this flag existed) or "robust" (IRLS-
                          # weighted, per the paper's actual Sec. 6.2
                          # design). See evaluate.py's layer2_mode sweep
                          # for the measured false-positive difference --
                          # this is not a cosmetic choice.

# ---- Sec. 9.5 upgrades ----
ATTACK_SOPHISTICATION = "naive"  # "naive" (default, matches the rest of
                          # this simulation's results) or "smart" (Sec.
                          # 9.3/9.5: attacker fabricates raw components
                          # AND final result together, defeating the
                          # baseline two-party Layer 3 check by
                          # construction -- see LAYER3_USE_WITNESS below,
                          # the upgrade specifically meant to catch this).
LAYER2_LOSS_FN = "tukey"  # "huber" or "tukey" (Sec. 9.5: a harder-
                          # rejecting loss than Huber for Layer 2's IRLS
                          # refitting, proposed against the leverage-
                          # effect misattribution limitation, Sec. 9.2).
LAYER2_USE_NLOS_PRIOR = True   # fuse ranging.py's simulated NLOS quality
                          # metric into Layer 2's IRLS weighting as a
                          # multiplicative prior, down-weighting an edge
                          # already suspected of a benign physical-layer
                          # anomaly before checking geometric consistency
                          # at all (Sec. 9.2's malicious/benign limitation).
LAYER2_TEMPORAL_ALPHA = 0.05   # EWMA smoothing rate for the optional
                          # temporal delta tracker (Sec. 9.5); the delta
                          # actually used in evidence accumulation blends
                          # 70% instantaneous / 30% this EWMA (see run()),
                          # since Layer 2 is deliberately memoryless BY
                          # DEFAULT (a real strength -- Sec. 9.2/9.4) and
                          # this is an ADDITIONAL signal, not a replacement.
LAYER2_CONFIDENCE_WEIGHTING = True  # scale each observer's delta_j by
                          # local_matrix_confidence() (Sec. 9.5), down-
                          # weighting Layer 2 evidence from an observer
                          # whose own local neighborhood is close to
                          # geometrically degenerate (Sec. 9.4's "local
                          # geometric degeneracy" pattern).
LAYER3_USE_ADAPTIVE_DELTA = True  # per-link AdaptiveLayer3Gate (Sec. 9.5)
                          # instead of a single fixed global tolerance
                          # (Sec. 9.3's "tolerance calibration" limitation).
LAYER3_USE_WITNESS = True  # third-party witness cross-check (Sec. 9.5),
                          # the upgrade against SELF-CONSISTENT ("smart")
                          # fabrication, which defeats the two-party check
                          # by construction regardless of tolerance tuning.
LAYER3_WITNESS_TOLERANCE = 2.5  # m; generous, since the witness estimate
                          # itself is coarse (larger noise, see ranging.py)
                          # -- this only needs to catch a GROSS mismatch,
                          # not match Layer 3's own fine-grained tolerance.
                          # Empirically verified (not assumed) to give a 0%
                          # false-fire rate over a full 420-cycle run under
                          # honest conditions; 1.5 was found too tight
                          # (55% false-fire rate) and is a cautionary
                          # example of why every new threshold in this
                          # simulation is calibrated against actual
                          # noise, not chosen by intuition alone.
MANEUVER_AWARE_Q = True   # scale each EKF's process noise by the
                          # observing drone's own CURRENT commanded
                          # acceleration magnitude (known exactly, not
                          # estimated) rather than a constant regardless
                          # of maneuvering (Sec. 9.4/9.5's "exploiting
                          # genuine swarm dynamics as cover" pattern).
MANEUVER_Q_KAPPA = 0.5    # process noise multiplier per m/s^2 of the
                          # observing drone's own commanded acceleration.
EVIDENCE_KAPPA_COOCCURRENCE = 2.0  # super-additive bonus weight for
                          # simultaneous sub-threshold Layer1+Layer2
                          # signals on the same link (Sec. 9.5, targeting
                          # Sec. 9.4's "worst-case conjunction" pattern).
EVIDENCE_COOC_LEVEL_FLOOR = 0.4  # false-positive fix: layer1_level must
                          # clear this floor before the co-occurrence bonus
                          # engages at all -- without it, kappa=2.0 vs.
                          # lambda2=0.05 makes the bonus dominate E from
                          # ordinary noise-level (non-elevated) signals
                          # rather than genuine sub-threshold co-occurrence.
                          # See EvidenceTracker.accumulate's docstring
                          # (detection.py) for the full measured writeup.
EVIDENCE_DELTA_CAP = 0.5  # false-positive fix: per-cycle ceiling on
                          # Layer 2's delta_j (both the plain additive term
                          # and the co-occurrence bonus) -- Layer 2's score
                          # is unbounded and occasionally spikes on purely
                          # honest links (most visibly a leave-one-out
                          # fitting instability under LAYER2_LOSS_FN="tukey"
                          # on small local matrices), and without a cap a
                          # single such spike can inject several cycles'
                          # worth of evidence in one shot.
EVIDENCE_LAMBDA_AGG = 0.5  # weight on the swarm-wide aggregate term
                          # (Sec. 9.5, targeting Sec. 9.4's "broad-but-
                          # shallow falsification" pattern).

# ---- Sec. 6.3.1 upgrade: sequential witness-residual accumulator ----
# Closes the gap the instantaneous witness check (LAYER3_USE_WITNESS)
# leaves against a self-consistent falsification paced slowly enough to
# stay within LAYER3_WITNESS_TOLERANCE on any single exchange (see
# ranging.py's "fictitious_point" profile and detection.py's
# WitnessResidualGate). Default OFF: with this False, zero extra
# computation and zero extra evidence-accumulation calls happen relative
# to every previously-computed result in this codebase -- every existing
# sweep/table is reproduced bit-for-bit unless this is explicitly enabled.
USE_WITNESS_RESIDUAL_GATE = False
# ranging-stack cross-check, Stage A (fix B2): the paper-snapshot values k_w = 0.15,
# h_w = 3.0 sit BELOW the honest residual's own mean (|N(0, 0.50)| has mean
# 0.40 m), so C_w drifts upward on every link and crosses h_w within ~15
# cycles without any attack (measured: 14/14 drones "detect" the attacker
# with ATTACK_PROFILE="none"). Calibrated under the null instead
# (results_sim/stageA/calibration/witness_residual.txt): per-link false-
# alarm probability over a 420-cycle run at 70 % witness availability is
# 2.5e-6 for k_w = 0.7, h_w = 4.0 (paper values: ~1).
WITNESS_RESIDUAL_K = 0.7   # slack (m); above the null mean of |residual|
WITNESS_RESIDUAL_H = 4.0   # threshold (m*cycles)
EVIDENCE_LAMBDA_WITNESS_RESIDUAL = 3.0  # see EvidenceTracker's docstring
                          # (detection.py) for why this sits between
                          # lambda3_witness and lambda3 as an uncalibrated
                          # starting point, not a claimed-optimal value.
WITNESS_COUNT_MAX = 1     # Sec. 6.3.1 multi-witness aggregation: number of
                          # INDEPENDENT witness draws attempted per
                          # attacker-incident exchange. =1 reproduces the
                          # exact prior single-witness RNG stream (default,
                          # for backward compatibility with every existing
                          # calibrated result); >1 draws that many
                          # independent Bernoulli-gated samples and
                          # averages whichever ones actually "overheard"
                          # the exchange (see ranging.py's
                          # RangingCycle.get_witness_aggregate).
# ranging-stack cross-check, Stage A (fix B2, second half): in the paper snapshot
# the two-party recomputation and the witness estimate exist ONLY for
# attacker-incident pairs (an oracle: Layer 3 and the witness gates can then
# never fire on an honest link). True = every pair carries them, as the
# protocol of Sec. 7.2 would.
LAYER3_ALL_PAIRS = True
# ranging-stack cross-check, Stage A (fix B3): "paper" = the snapshot's aggregate
# term, added identically to E_i(j) for EVERY subject j (accuses all of i's
# neighbours at once) with its median window advanced once per subject
# (~60/(N-1) cycles). "attributed" = the excess is split over i's links in
# proportion to how far each link's own Layer-1 level sits above i's median
# link level, and the window advances once per cycle.
EVIDENCE_AGG_MODE = "attributed"

KINEMATIC_FALLBACK_MAX_SPEED = 5.0  # m/s; a generous bound on physically
                          # plausible one-cycle relative closing/opening
                          # speed, used ONLY when no witness sample is
                          # available this cycle (Sec. 6.3.1's fallback).
                          # Deliberately loose relative to this swarm's
                          # own commanded speeds (LEADER_SPEED=1.8 m/s,
                          # A_LIMIT-bounded accelerations) so it only ever
                          # flags a jump well beyond ordinary formation
                          # dynamics, not a false positive on legitimate
                          # maneuvering.
KINEMATIC_FALLBACK_SLACK = 0.3  # m; additive margin on top of the speed
                          # bound above, absorbing ordinary ranging noise.

# ---- Sec. 8.7 upgrade: closed-loop motion mode ----
# Every metric in this codebase's default (False) mode is computed with
# motion driven SOLELY by scripted leader-tracking (see the module-level
# comment in run() below) -- detection/attribution metrics are isolated
# from physical dynamics by design, matching the paper's Sec. 7.3.
# Setting this True additionally routes each VICTIM's commanded
# acceleration through CollisionSafetyFilter (model.py), using THAT
# VICTIM'S OWN pairwise EKF estimate of the ATTACKER's relative state --
# i.e., an estimate that IS fed by whatever the attacker actually
# broadcasts, falsified or not. This is what lets a run directly measure
# whether a falsified estimate suppresses a safety correction that the
# TRUE relative state would have triggered (paper Sec. 8.7's "time-to-
# harm vs. time-to-declare" comparison) -- NOT a full peer-to-peer
# formation-guidance rewrite (see model.py's FormationGuidance, still
# unused here), which would confound this specific, targeted question
# with every other pair's simultaneous formation-holding dynamics.
CLOSED_LOOP_MOTION = False
CLOSED_LOOP_D_MIN = None    # falls back to D_MIN if None
CLOSED_LOOP_ALPHA = None    # falls back to SAFETY_ALPHA if None

# ---- Leader (does not participate in the simulation at all -- Sec. n/a) ----
# The leader is not one of the N drones: it never ranges as part of the
# N(N-1) mesh, is never a possible attacker or victim, and is invisible to
# every detection layer. It exists purely to give the swarm a real,
# deliberate reference to follow -- each drone ranges to it separately
# (noisy, like any other range) and additionally corrects toward its
# nominal offset from the leader. This also fixes an unrelated cosmetic
# issue: without any absolute anchor, the swarm's centroid does a slow
# random walk driven by measurement noise (a known property of purely
# relative formation control, see "Known simplifications" in the README).
# A leader moving on a real route gives every drone a true, deliberate
# common reference, replacing that noise-driven drift with smooth,
# purposeful motion.
#
# The leader's route uses the SAME "manual motion" mechanism as the
# original source simulator (simulator/scenarios/models.py's
# RadialAcceleration, applied in runtime.py's _manual_control_command):
# rather than a closed-form parametric path, the leader's velocity is
# recomputed every cycle as the tangent direction around LEADER_CENTER
# from its CURRENT true position, with speed capped at
# sqrt(LEADER_MAX_RADIAL_ACCEL * radius) -- a physically-grounded limit
# on how tight a turn is sustainable, taken directly from the source. See
# radial_leader_velocity() below, a direct port of that logic.
#
# Each drone's formation offset is defined in the LEADER'S BODY FRAME
# (relative to its current heading) rather than as a fixed world-frame
# vector, so the whole formation rotates rigidly with the leader as it
# turns -- exactly like real formation flight banking through a turn
# together, rather than a fixed-orientation shape being dragged along an
# arc. See leader_nominal_offset_body and the target_pos/vel computation
# in run() below.
LEADER_CENTER = np.array([0.0, -40.0])     # center of the leader's circular route
LEADER_RADIUS0 = 40.0                       # initial distance from center (m)
LEADER_PHI0 = np.pi / 2                     # starting angle on the circle
LEADER_SPEED = 1.8                          # requested tangential speed (m/s),
                                              # matching the previous straight-
                                              # line speed
LEADER_MAX_RADIAL_ACCEL = 4.0               # m/s^2 -- caps speed via
                                              # sqrt(a*r), exactly the safety
                                              # cap from the source's
                                              # RadialAcceleration
LEADER_TURN_SIGN = 1.0                      # +1 = counter-clockwise

LEADER_KP, LEADER_KD = 2.5, 6.0  # KD >= 2*sqrt(KP) (~3.16 here) for
                                   # critical/over-damping; the previous
                                   # KP=KD=2.5 was underdamped, and at
                                   # DT=0.15s that discretization could
                                   # grow into a visible oscillation for
                                   # some drones' specific geometry even
                                   # with no attack involved at all
LEADER_ACCEL_LIMIT = 4.0  # m/s^2, hard saturation -- see comment at
                            # leader_accel_i below


def radial_leader_velocity(pos: np.ndarray) -> np.ndarray:
    """
    Direct port of the source simulator's RadialAcceleration manual-motion
    rule (simulator/scenarios/runtime.py, _manual_control_command): the
    tangent direction around LEADER_CENTER from the CURRENT position `pos`,
    at a speed capped by sqrt(LEADER_MAX_RADIAL_ACCEL * radius) -- the
    source's physically-grounded limit on sustainable turn tightness.
    """
    radial = pos - LEADER_CENTER
    tangent = np.array([-radial[1], radial[0]])  # cross((0,0,1), radial) in 2D
    radius = np.linalg.norm(tangent)
    max_speed = np.sqrt(LEADER_MAX_RADIAL_ACCEL * radius)
    speed = min(LEADER_SPEED, max_speed)
    direction = tangent / radius
    if LEADER_TURN_SIGN < 0:
        direction = -direction
    return direction * speed


def generate_formation(n: int, spacing: float = 3.0) -> np.ndarray:
    """
    Well-spread 2D formation for any N, via a sunflower/Fibonacci disk
    pattern: guarantees genuine 2D geometry (no accidental collinearity)
    and even spread, unlike an arbitrary hand-placed layout that only
    works for one specific N. `spacing` targets the approximate
    nearest-neighbor distance (m), matching the scale used when this was
    a fixed 6-drone layout.
    """
    golden_angle = np.pi * (3.0 - np.sqrt(5.0))
    radius_scale = spacing * np.sqrt(n / np.pi)
    pts = np.zeros((n, 2))
    for k in range(n):
        r = radius_scale * np.sqrt((k + 0.5) / n)
        theta = k * golden_angle
        pts[k] = [r * np.cos(theta), r * np.sin(theta)]
    return pts


INITIAL_POS = generate_formation(N, spacing=6.0)

# Victims are chosen at random from a dedicated, seeded generator (kept
# separate from the ranging-noise generator inside run(), so victim
# selection is reproducible independent of anything else). Not restricted
# to nearest neighbors -- a real attacker has no reason to prefer them,
# and physical danger is no longer the point of this simulation (see
# README): the question here is purely whether the swarm detects and
# identifies a compromised drone, regardless of which links it targets.
_victim_rng = np.random.default_rng(RNG_SEED)
VICTIMS = sorted(_victim_rng.choice(
    [i for i in range(N) if i != ATTACKER], size=N_VICTIMS, replace=False
).tolist())
VICTIM = VICTIMS[0]  # representative victim, used for single-link illustrative plots


# ranging-stack cross-check: RFS_PAPER_MODE=1 restores every Stage-A-changed
# setting to the paper snapshot's value, so the submitted numbers stay
# reproducible from this branch (checked against outputs/eval/*).
PAPER_MODE_VALUES = dict(LAYER3_ALL_PAIRS=False, EVIDENCE_AGG_MODE="paper",
                         WITNESS_RESIDUAL_K=0.15, WITNESS_RESIDUAL_H=3.0)
if os.environ.get("RFS_PAPER_MODE") == "1":
    globals().update(PAPER_MODE_VALUES)

def run():
    rng = np.random.default_rng(RNG_SEED)
    swarm = SwarmState(INITIAL_POS)

    # NOTE: peer-to-peer FormationGuidance and CollisionSafetyFilter
    # (Sec. 5.2's original formation spring and collision-avoidance net)
    # are intentionally NOT used to drive motion -- see the comment at the
    # leader-only guidance block below. Motion depends solely on each
    # drone's own leader-tracking EKF.

    # Each drone maintains one relative-state EKF per neighbor (Sec. 2.3 / 5.2).
    ekfs: dict[tuple[int, int], RelativeRangeEKF] = {}
    for i in range(N):
        for j in range(N):
            if i != j:
                ekfs[(i, j)] = RelativeRangeEKF(
                    initial_p=INITIAL_POS[j] - INITIAL_POS[i],
                    initial_v=np.zeros(2),
                    process_noise_q=PROCESS_NOISE_Q, range_noise_std=SIGMA_RANGE,
                )

    # --- Leader tracking: does not count in the simulation at all (never
    # touched by Layer 1/2/3 or evidence accumulation, never appears in the
    # N(N-1) ranging matrix, never eligible as attacker or victim).
    #
    # IMPORTANT: this does NOT reuse the range-only RelativeRangeEKF used
    # for peer tracking. That was tried first and found, by direct
    # inspection, to suffer a textbook range-only bearing ambiguity: with
    # only a scalar distance (no bearing) and no bounds on how close the
    # true relative position could pass to zero, the filter would
    # occasionally lock onto the wrong direction once distance shrank
    # toward zero and grew again on the "other side" -- a well-known
    # failure mode of scalar-range tracking, not fixable by gain tuning
    # (verified: gain sweeps and output saturation did not fix it, only
    # bounded the resulting blowup). Since the leader explicitly does not
    # count in the simulation at all, there is no reason to route this
    # auxiliary, non-adversarial control channel through the same noisy,
    # ambiguity-prone estimator used for the (attackable, detection-
    # relevant) peer links. Direct PD control on true position/velocity
    # error to a scripted target is unconditionally stable and has no
    # such ambiguity, and does not touch anything detection depends on.
    #
    # Offsets are stored as plain WORLD-FRAME vectors at t=0 (the initial
    # true offset from the leader) -- NOT pre-rotated into any "body
    # frame". Each cycle, this initial offset is rotated by the
    # INCREMENTAL heading change since t=0 (identity at t=0 by
    # construction, so the initial condition is exactly correct); this is
    # what makes the formation rotate rigidly with the leader through a
    # turn rather than being dragged along at a fixed absolute
    # orientation. Target velocity is obtained by finite-differencing the
    # rotated target position cycle-to-cycle rather than a closed-form
    # derivative, since the leader's own velocity (radial_leader_velocity)
    # is itself a feedback rule recomputed from its current position, not
    # a closed-form function of time -- finite-differencing works
    # correctly regardless of the underlying leader motion law.
    leader_pos = LEADER_CENTER + LEADER_RADIUS0 * np.array(
        [np.cos(LEADER_PHI0), np.sin(LEADER_PHI0)])
    leader_vel0 = radial_leader_velocity(leader_pos)
    heading0 = np.arctan2(leader_vel0[1], leader_vel0[0])
    leader_nominal_offset_world0 = {
        i: INITIAL_POS[i] - leader_pos for i in range(N)
    }
    prev_target_pos = {i: INITIAL_POS[i].copy() for i in range(N)}

    attack = AttackConfig(ATTACKER, VICTIMS, ATTACK_DIRECTION, ATTACK_MAGNITUDE_M,
                           ATTACK_ONSET_CYCLE, profile=ATTACK_PROFILE,
                           step_every=ATTACK_STEP_EVERY, step_size_m=ATTACK_STEP_SIZE_M,
                           ramp_cycles=ATTACK_RAMP_CYCLES,
                           amplitude_m=ATTACK_AMPLITUDE_M, period_cycles=ATTACK_PERIOD_CYCLES,
                           pulse_on_cycles=ATTACK_PULSE_ON_CYCLES,
                           pulse_off_cycles=ATTACK_PULSE_OFF_CYCLES,
                           sophistication=ATTACK_SOPHISTICATION)

    # ---- Sec. 9.5 upgrade state: one TemporalDeltaTracker per observer
    # (Layer 2's optional EWMA persistence) and one AdaptiveLayer3Gate per
    # ordered pair (Layer 3's per-link adaptive tolerance) ----
    temporal_delta: dict[int, TemporalDeltaTracker] = {i: TemporalDeltaTracker(alpha=LAYER2_TEMPORAL_ALPHA)
                                                        for i in range(N)}
    layer3_gates: dict[tuple[int, int], AdaptiveLayer3Gate] = {
        (i, j): AdaptiveLayer3Gate() for i in range(N) for j in range(N) if i != j
    }
    # ---- Sec. 6.3.1 upgrade state: one WitnessResidualGate per ordered
    # pair (harmless to always instantiate; only ever updated when
    # USE_WITNESS_RESIDUAL_GATE is True) plus the previous cycle's
    # reported distance per pair, needed for the kinematic fallback's
    # one-cycle delta ----
    witness_residual_gates: dict[tuple[int, int], WitnessResidualGate] = {
        (i, j): WitnessResidualGate(k_w=WITNESS_RESIDUAL_K, h_w=WITNESS_RESIDUAL_H)
        for i in range(N) for j in range(N) if i != j
    }
    prev_reported: dict[tuple[int, int], float] = {}

    # ---- Detection state (Sec. 6) ----
    layer1_gates: dict[tuple[int, int], PerLinkGate] = {k: PerLinkGate() for k in ekfs}
    evidence = {i: EvidenceTracker(N, kappa_cooccurrence=EVIDENCE_KAPPA_COOCCURRENCE,
                                    lambda_agg=EVIDENCE_LAMBDA_AGG,
                                    cooc_level_floor=EVIDENCE_COOC_LEVEL_FLOOR,
                                    delta_cap=EVIDENCE_DELTA_CAP,
                                    lambda3_witness_residual=EVIDENCE_LAMBDA_WITNESS_RESIDUAL,
                                    agg_mode=EVIDENCE_AGG_MODE)
                for i in range(N)}  # each drone's local view

    # ---- History for plotting ----
    hist_pos = np.zeros((CYCLES, N, 2))
    hist_leader_pos = np.zeros((CYCLES, 2))
    hist_true_dist = np.zeros((CYCLES, N, N))
    hist_nis_link = np.zeros(CYCLES)          # representative victim's EKF-for-attacker
    hist_cplus = np.zeros(CYCLES)
    hist_cminus = np.zeros(CYCLES)
    hist_delta = np.zeros((CYCLES, N))        # Layer-2 leave-one-out score per node
    hist_evidence_attacker = np.zeros((CYCLES, N))  # E_i(attacker) for every observer i
    hist_layer3_flag = np.zeros(CYCLES, dtype=bool)  # representative victim's link only
    hist_n_detected = np.zeros(CYCLES, dtype=int)    # how many observers have detected, by this cycle
    hist_n_false_positives = np.zeros(CYCLES, dtype=int)  # cumulative distinct (observer, wrongly-accused) pairs
    false_positive_seen: set[tuple[int, int]] = set()  # (observer, wrongly-accused honest drone)
    false_positive_log: list[tuple[int, int, int]] = []  # (cycle, observer, wrongly-accused)
    detection_cycle_per_observer = {i: None for i in range(N) if i != ATTACKER}
    true_min_sep_series = np.zeros(CYCLES)
    collision_cycle = None
    # Sec. 6.3.1 diagnostic: representative victim's link only (mirrors
    # hist_nis_link/hist_cplus/hist_cminus's existing single-link pattern).
    hist_witness_residual_cw = np.zeros(CYCLES)
    hist_witness_residual_flag = np.zeros(CYCLES, dtype=bool)
    # Sec. 8.7 closed-loop diagnostic: per victim, the TRUE attacker-victim
    # separation (what actually happens) vs. what the SAME safety filter
    # would have produced using ground truth instead of the (possibly
    # falsified) estimate -- lets a run directly show whether the
    # falsified estimate suppressed a correction the true state would
    # have triggered. NaN-filled (not just zero) when CLOSED_LOOP_MOTION
    # is off, so it's unambiguous in saved results that these are unused.
    hist_victim_attacker_true_sep = np.full((CYCLES, len(VICTIMS)), np.nan)
    hist_victim_attacker_est_sep = np.full((CYCLES, len(VICTIMS)), np.nan)
    hist_safety_would_have_corrected = np.zeros((CYCLES, len(VICTIMS)), dtype=bool)

    for c in range(CYCLES):
        cyc = RangingCycle(swarm, SIGMA_RANGE, rng, attack, c,
                           witness_count_max=WITNESS_COUNT_MAX,
                           layer3_all_pairs=LAYER3_ALL_PAIRS)
        # Leader state for this cycle: velocity is a feedback rule on the
        # CURRENT position (radial_leader_velocity), matching the source's
        # RadialAcceleration manual-motion mechanism -- not a closed-form
        # function of time.
        leader_true_pos = leader_pos
        leader_true_vel = radial_leader_velocity(leader_true_pos)

        # --- EKF predict+update for every ordered pair (i observes j) ---
        # accelerations realized last step are shared (only RANGE is attacked,
        # per the paper's threat model, Sec. 3) -- filled in after control below.
        estimates: dict[int, dict[int, tuple[np.ndarray, np.ndarray]]] = {i: {} for i in range(N)}
        for i in range(N):
            for j in range(N):
                if i == j:
                    continue
                ek = ekfs[(i, j)]
                last_accel_all = getattr(swarm, "_last_accel", np.zeros((N, 2)))
                u = last_accel_all[j] - last_accel_all[i]
                if MANEUVER_AWARE_Q:
                    # Sec. 9.5: the observing drone i's OWN commanded
                    # acceleration is known to it exactly, not estimated
                    # -- scale its expectation of "normal" process noise
                    # up during a genuine maneuver, closing the gap an
                    # attacker could otherwise borrow from legitimately
                    # elevated dynamics (Sec. 9.4's maneuver-cover pattern).
                    ek.q = ek.base_q * (1.0 + MANEUVER_Q_KAPPA * float(np.linalg.norm(last_accel_all[i])))
                ek.predict(u, DT)
                # a rational attacker does not fool its own controller (Sec. 3):
                # it uses the TRUE distance for its own EKFs.
                z = cyc.true_dist[(min(i, j), max(i, j))] + rng.normal(0, SIGMA_RANGE) \
                    if i == ATTACKER else cyc.get(i, j)
                ek.update(z)
                estimates[i][j] = (ek.rel_pos, ek.rel_vel)

                # ---- Layer 1 (Sec. 6.1) ----
                gate = layer1_gates[(i, j)]
                gate.update(ek.last_nis, ek.standardized_innovation)

        # --- Leader-following: direct PD control on TRUE position/velocity
        # error to a target that ROTATES with the leader's current heading
        # (see module-level comment above) -- not a fixed world-frame
        # offset. Target velocity comes from finite-differencing the
        # rotated target position cycle-to-cycle, which is correct
        # regardless of the underlying leader motion law. No estimator in
        # this loop at all -- see the module-level comment above for why.
        # Detection (Sec. 6) is entirely unaffected: it still runs on the
        # full peer EKFs/ranging exactly as before, independent of what
        # drives physical motion.
        heading_t = np.arctan2(leader_true_vel[1], leader_true_vel[0])
        delta_theta = heading_t - heading0
        ct, st = np.cos(delta_theta), np.sin(delta_theta)
        Rt = np.array([[ct, -st], [st, ct]])

        accel = np.zeros((N, 2))
        for i in range(N):
            target_pos = leader_true_pos + Rt @ leader_nominal_offset_world0[i]
            target_vel = (target_pos - prev_target_pos[i]) / DT if c > 0 else leader_true_vel
            prev_target_pos[i] = target_pos.copy()
            pos_error = target_pos - swarm.pos[i]
            vel_error = target_vel - swarm.vel[i]
            a = LEADER_KP * pos_error + LEADER_KD * vel_error
            a_norm = np.linalg.norm(a)
            if a_norm > LEADER_ACCEL_LIMIT:
                a = a * (LEADER_ACCEL_LIMIT / a_norm)
            accel[i] = a

        # ---- Sec. 8.7 closed-loop motion mode (default OFF; see the
        # module-level CLOSED_LOOP_MOTION comment for why this is scoped
        # to just the attacker<->victim relationship rather than a full
        # peer-to-peer formation-guidance rewrite). When enabled, each
        # VICTIM's leader-tracking acceleration above is additionally
        # passed through the SAME CollisionSafetyFilter twice: once using
        # that victim's own EKF estimate of the attacker (which IS driven
        # by whatever the attacker actually broadcasts, falsified or not
        # -- this is what actually drives physical motion), and once
        # using ground truth (diagnostic only, never fed back into
        # motion) -- so a run directly shows whether the falsified
        # estimate suppressed a correction the true state would have
        # triggered. ----
        if CLOSED_LOOP_MOTION:
            d_min_cl = CLOSED_LOOP_D_MIN if CLOSED_LOOP_D_MIN is not None else D_MIN
            alpha_cl = CLOSED_LOOP_ALPHA if CLOSED_LOOP_ALPHA is not None else SAFETY_ALPHA
            for vidx, v in enumerate(VICTIMS):
                a_baseline = accel[v].copy()  # leader-tracking accel, before either correction

                p_hat, v_hat = estimates[v][ATTACKER]
                est_filter = CollisionSafetyFilter(d_min=d_min_cl, alpha=alpha_cl)
                corrected_est = est_filter.filter(a_baseline, neighbors=[ATTACKER],
                                                   estimates={ATTACKER: (p_hat, v_hat)})
                accel[v] = corrected_est  # this is what actually drives motion

                p_true, v_true = swarm.true_relative(v, ATTACKER)
                truth_filter = CollisionSafetyFilter(d_min=d_min_cl, alpha=alpha_cl)
                corrected_truth = truth_filter.filter(a_baseline, neighbors=[ATTACKER],
                                                       estimates={ATTACKER: (p_true, v_true)})

                hist_victim_attacker_est_sep[c, vidx] = float(np.linalg.norm(p_hat))
                hist_victim_attacker_true_sep[c, vidx] = float(np.linalg.norm(p_true))
                # True iff ground truth would have demanded a MATERIALLY
                # different correction than the (possibly falsified)
                # estimate actually produced -- i.e. the estimate
                # suppressed (or wrongly triggered) a safety response.
                hist_safety_would_have_corrected[c, vidx] = bool(
                    np.linalg.norm(corrected_truth - corrected_est) > 1e-9)

        swarm._last_accel = accel
        swarm.step(accel, DT)

        # Advance leader state for next cycle (after this cycle's targets
        # were computed from its current position, matching how the
        # source's manual-motion velocity command is applied per-step).
        leader_pos = leader_true_pos + leader_true_vel * DT

        # --- Layer 2 (Sec. 6.2): PER-DRONE local matrix, not a shared
        # global one -- each drone k only uses entries it could actually
        # overhear (see HEARING_RANGE_M comment above). For any i,j both
        # within k's hearing range (or equal to k, since k always has its
        # own direct measurements), the exchange is audible to k because
        # at least one endpoint is within range of k by construction; this
        # guarantees the restricted submatrix is fully observed without
        # needing a separate max-clique search.
        #
        # deltas_per_observer[k] is a dict {node: delta} for EVERY node in
        # k's local audible set, not just the real attacker -- this is
        # what lets the evaluation measure false positives (evidence
        # wrongly accumulating against an honest drone), not only true
        # detections. A node absent from k's audible set, or a k with
        # <4 audible nodes total (Sec. 6.2's redundancy requirement),
        # simply contributes no Layer 2 evidence about that node this
        # cycle -- not zero evidence per se, just no data point.
        #
        # Sec. 9.5 upgrades applied here: (a) an NLOS-quality prior fused
        # into the IRLS weighting, down-weighting an edge already
        # suspected of a benign physical-layer anomaly before checking
        # geometric consistency at all; (b) local_matrix_confidence(),
        # scaling this observer's WHOLE delta vector down when its own
        # local neighborhood is close to geometrically degenerate; (c) a
        # 70/30 blend with a slow EWMA of past deltas (TemporalDeltaTracker),
        # giving Layer 2 a (still optional, still not its primary design)
        # chance at a bias whose instantaneous magnitude never quite
        # crosses threshold but is sustained over many cycles.
        deltas_per_observer: dict[int, dict[int, float]] = {}
        confidence_per_observer: dict[int, float] = {}
        for k in range(N):
            audible = [k] + [j for j in range(N) if j != k
                              and cyc.true_dist[(min(k, j), max(k, j))] < HEARING_RANGE_M]
            if len(audible) < 4:
                deltas_per_observer[k] = {}
                confidence_per_observer[k] = 1.0
                continue
            idx = {node: local for local, node in enumerate(audible)}
            D_k = np.zeros((len(audible), len(audible)))
            prior_k = np.ones((len(audible), len(audible)))
            for a in range(len(audible)):
                for b in range(a + 1, len(audible)):
                    d = cyc.get(audible[a], audible[b])
                    D_k[a, b] = D_k[b, a] = d
                    if LAYER2_USE_NLOS_PRIOR:
                        q_ab = cyc.get_quality(audible[a], audible[b])
                        prior_k[a, b] = prior_k[b, a] = q_ab ** 2

            confidence_per_observer[k] = local_matrix_confidence(D_k) if LAYER2_CONFIDENCE_WEIGHTING else 1.0

            if LAYER2_MODE == "robust":
                local_deltas = robust_leave_one_out_scores(
                    D_k, loss_fn=LAYER2_LOSS_FN,
                    prior_weights=prior_k if LAYER2_USE_NLOS_PRIOR else None)
            else:
                local_deltas = leave_one_out_scores(D_k)
            instant_deltas = {node: float(local_deltas[idx[node]]) for node in audible}
            ewma_deltas = temporal_delta[k].update(instant_deltas)
            deltas_per_observer[k] = {node: 0.7 * instant_deltas[node] + 0.3 * ewma_deltas.get(node, 0.0)
                                        for node in audible}

        # --- Layer 3 (Sec. 6.3): checked independently for every ordered
        # pair (i initiating against j), not just against the real
        # attacker -- generalizes to any number of simultaneously
        # falsified links AND lets the evaluation confirm Layer 3's
        # false-positive rate is exactly zero by construction (it only
        # ever has a non-None recompute value for pairs actually involving
        # the attacker, per ranging.py; honest-honest pairs never even
        # produce a comparison, let alone a mismatch).
        #
        # Sec. 9.5 upgrades: (a) AdaptiveLayer3Gate replaces the fixed
        # global tolerance with a per-link rolling estimate; (b) a third-
        # party witness cross-check (third_witness_check) runs ALONGSIDE
        # the two-party check specifically to catch SELF-CONSISTENT
        # ("smart") fabrication, which defeats the two-party check by
        # construction regardless of tolerance -- flagged if EITHER check
        # fires. ---
        l3_flag_per_pair: dict[tuple[int, int], bool] = {}
        l3_witness_flag_per_pair: dict[tuple[int, int], bool] = {}
        l3_witness_residual_flag_per_pair: dict[tuple[int, int], bool] = {}
        for i in range(N):
            for j in range(N):
                if i == j:
                    continue
                recompute = cyc.get_layer3(min(i, j), max(i, j))
                if recompute is not None:
                    reported = cyc.get(i, j)
                    if LAYER3_USE_ADAPTIVE_DELTA:
                        two_party_flag = layer3_gates[(i, j)].check(reported, recompute)
                    else:
                        two_party_flag = layer3_check(reported, recompute)
                    witness_flag = False
                    if LAYER3_USE_WITNESS:
                        witness = cyc.get_witness(min(i, j), max(i, j))
                        if witness is not None:
                            witness_flag = third_witness_check(reported, witness, LAYER3_WITNESS_TOLERANCE)
                    l3_flag_per_pair[(i, j)] = two_party_flag
                    l3_witness_flag_per_pair[(i, j)] = witness_flag

                    # ---- Sec. 6.3.1: sequential witness-residual gate ----
                    witness_residual_flag = False
                    if USE_WITNESS_RESIDUAL_GATE:
                        agg_witness = cyc.get_witness_aggregate(min(i, j), max(i, j))
                        if agg_witness is not None:
                            residual = abs(reported - agg_witness)
                            witness_residual_gates[(i, j)].update(residual)
                            witness_residual_flag = witness_residual_gates[(i, j)].flag
                        else:
                            # No witness overheard this cycle (connectivity-
                            # dependent, Sec. 7.2): fall back to a coarse
                            # kinematic plausibility bound instead, per
                            # detection.py's kinematic_plausibility_flag.
                            prev = prev_reported.get((i, j))
                            if prev is not None:
                                witness_residual_flag = kinematic_plausibility_flag(
                                    reported - prev, DT, KINEMATIC_FALLBACK_MAX_SPEED,
                                    KINEMATIC_FALLBACK_SLACK)
                        prev_reported[(i, j)] = reported
                    l3_witness_residual_flag_per_pair[(i, j)] = witness_residual_flag
                else:
                    l3_flag_per_pair[(i, j)] = False
                    l3_witness_flag_per_pair[(i, j)] = False
                    l3_witness_residual_flag_per_pair[(i, j)] = False
        l3_flag_per_observer = {i: l3_flag_per_pair.get((i, ATTACKER), False) for i in range(N)}

        # --- Sec. 6.4: combine into each observer's local evidence about
        # EVERY other drone, not just the real attacker. This is what
        # makes the false-positive rate measurable: for each observer i
        # and each honest subject h != ATTACKER, evidence[i].accumulate(h, ...)
        # runs the identical rule that catches the real attacker -- if it
        # never fires for an honest subject, that is a real, tested
        # negative result, not an assumption.
        #
        # Sec. 9.5 upgrades wired in here: layer1_alarm now uses
        # gate.any_flag (covers the magnitude and ramp sub-detectors, not
        # just the original sequential CUSUM); delta_j is scaled by this
        # observer's own local_matrix_confidence (Sec. 9.4's "local
        # geometric degeneracy" pattern); layer1_level feeds the super-
        # additive co-occurrence bonus; swarm_avg_level (this observer's
        # OWN average Layer 1 level across all its links this cycle)
        # feeds the swarm-wide aggregate term against broad-but-shallow
        # falsification. ---
        n_detected_this_cycle = 0
        false_positive_events_this_cycle: list[tuple[int, int]] = []  # (observer, wrongly-accused)
        for i in range(N):
            if i == ATTACKER:
                continue  # a compromised drone's own "detections" are not a
                          # meaningful signal for anyone in the swarm;
                          # false-positive rate is about HONEST observers
            confidence_i = confidence_per_observer.get(i, 1.0)
            swarm_avg_level_i = float(np.mean([layer1_gates[(i, j)].level for j in range(N) if j != i]))
            if EVIDENCE_AGG_MODE == "attributed":
                evidence[i].begin_cycle(swarm_avg_level_i,
                                        {j: layer1_gates[(i, j)].level for j in range(N) if j != i})
            for j in range(N):
                if i == j:
                    continue
                gate = layer1_gates[(i, j)]
                evidence[i].accumulate(
                    j,
                    layer1_alarm=gate.any_flag,
                    delta_j=confidence_i * deltas_per_observer.get(i, {}).get(j, 0.0),
                    layer3_flag=l3_flag_per_pair.get((i, j), False),
                    layer1_level=gate.level,
                    swarm_avg_level=swarm_avg_level_i,
                    layer3_witness_flag=l3_witness_flag_per_pair.get((i, j), False),
                    layer3_witness_residual_flag=l3_witness_residual_flag_per_pair.get((i, j), False),
                )
                if j == ATTACKER:
                    hist_evidence_attacker[c, i] = evidence[i].E[ATTACKER]
                    if detection_cycle_per_observer[i] is None and ATTACKER in evidence[i].declared_compromised:
                        detection_cycle_per_observer[i] = c
                    if ATTACKER in evidence[i].declared_compromised:
                        n_detected_this_cycle += 1
                elif j in evidence[i].declared_compromised and (i, j) not in false_positive_seen:
                    # An observer declared an HONEST drone compromised.
                    false_positive_seen.add((i, j))
                    false_positive_events_this_cycle.append((i, j))
        hist_n_detected[c] = n_detected_this_cycle
        hist_n_false_positives[c] = len(false_positive_seen)
        false_positive_log.extend(
            (c, i, j) for (i, j) in false_positive_events_this_cycle
        )

        # Also save the representative observer's (VICTIM's) full per-node
        # vector, for the Layer 2 illustrative plot -- NaN for any node
        # outside VICTIM's own audible set, since under partial
        # connectivity there is no longer one shared global vector every
        # observer sees identically (each observer has its own local view;
        # VICTIM's is just the one plotted as an example).
        victim_delta_vec = np.full(N, np.nan)
        for node, val in deltas_per_observer.get(VICTIM, {}).items():
            victim_delta_vec[node] = val

        # --- bookkeeping ---
        hist_pos[c] = swarm.pos
        hist_leader_pos[c] = leader_true_pos
        for i in range(N):
            for j in range(N):
                hist_true_dist[c, i, j] = np.linalg.norm(swarm.pos[j] - swarm.pos[i]) if i != j else 0.0
        g = layer1_gates[(VICTIM, ATTACKER)]
        hist_nis_link[c] = ekfs[(VICTIM, ATTACKER)].last_nis
        hist_cplus[c] = g.C_plus
        hist_cminus[c] = g.C_minus
        wg = witness_residual_gates[(VICTIM, ATTACKER)]
        hist_witness_residual_cw[c] = wg.C_w
        hist_witness_residual_flag[c] = wg.flag
        hist_delta[c] = victim_delta_vec
        hist_layer3_flag[c] = l3_flag_per_observer.get(VICTIM, False)
        min_sep = swarm.min_pairwise_distance()
        true_min_sep_series[c] = min_sep
        if collision_cycle is None and min_sep < D_MIN:
            collision_cycle = c

    return dict(
        hist_pos=hist_pos, hist_leader_pos=hist_leader_pos,
        hist_true_dist=hist_true_dist, hist_nis_link=hist_nis_link,
        hist_cplus=hist_cplus, hist_cminus=hist_cminus, hist_delta=hist_delta,
        hist_evidence_attacker=hist_evidence_attacker, hist_layer3_flag=hist_layer3_flag,
        hist_n_detected=hist_n_detected, hist_n_false_positives=hist_n_false_positives,
        false_positive_log=false_positive_log,
        detection_cycle_per_observer=detection_cycle_per_observer,
        true_min_sep_series=true_min_sep_series, collision_cycle=collision_cycle,
        attack=attack,
        # Sec. 6.3.1 diagnostics (representative VICTIM-ATTACKER link;
        # all-zero/all-False unless USE_WITNESS_RESIDUAL_GATE is True):
        hist_witness_residual_cw=hist_witness_residual_cw,
        hist_witness_residual_flag=hist_witness_residual_flag,
        # Sec. 8.7 closed-loop diagnostics (NaN-filled unless
        # CLOSED_LOOP_MOTION is True; one column per entry in VICTIMS):
        hist_victim_attacker_true_sep=hist_victim_attacker_true_sep,
        hist_victim_attacker_est_sep=hist_victim_attacker_est_sep,
        hist_safety_would_have_corrected=hist_safety_would_have_corrected,
    )


# ----------------------------------------------------------------------
# Plotting
# ----------------------------------------------------------------------
def make_plots(res: dict) -> None:
    t_full = np.arange(CYCLES) * DT
    onset_t = ATTACK_ONSET_CYCLE * DT

    # Truncate plotting shortly after a true collision: physically the
    # swarm has already "stopped functioning" at that point (Sec. 1), and
    # continuing to integrate the simplified formation controller well
    # past that point produces unbounded drift from having no absolute
    # position anchor -- a known limitation of purely relative-only
    # formation control, not part of the phenomenon being demonstrated
    # here. Detection (Part 2) is unaffected: it resolves at t=9.6-19.5s,
    # well before this cutoff.
    if res["collision_cycle"] is not None:
        cutoff = min(CYCLES, res["collision_cycle"] + 60)
    else:
        cutoff = CYCLES
    t = t_full[:cutoff]

    # ---- Part 1a: trajectories ----
    fig, ax = plt.subplots(figsize=(7, 6))
    labels = [f"D{k+1}" for k in range(N)]
    other_labeled = False
    victim_labeled = False
    for k in range(N):
        traj = res["hist_pos"][:cutoff, k, :]
        if k == ATTACKER:
            color, lbl = "#d62728", f"{labels[k]} (attacker)"
        elif k in VICTIMS:
            color = "#1f77b4"
            lbl = ("victims: " + ", ".join(labels[v] for v in VICTIMS)) if not victim_labeled else None
            victim_labeled = True
        else:
            color = "#7f7f7f"
            lbl = "other drones" if not other_labeled else None
            other_labeled = True
        lw = 1.8 if k in (ATTACKER, *VICTIMS) else 0.8
        alpha = 1.0 if k in (ATTACKER, *VICTIMS) else 0.6
        ax.plot(traj[:, 0], traj[:, 1], color=color, lw=lw, alpha=alpha, label=lbl)
        ax.scatter(*traj[0], marker="o", color=color, s=30, zorder=5)
        ax.scatter(*traj[-1], marker="s", color=color, s=30, zorder=5)
    leader_traj = res["hist_leader_pos"][:cutoff]
    ax.plot(leader_traj[:, 0], leader_traj[:, 1], color="black", lw=1.5, ls="--", zorder=6, label="leader")
    ax.scatter(*leader_traj[0], marker="*", color="black", s=120, zorder=7)
    ax.scatter(*leader_traj[-1], marker="*", color="black", s=120, zorder=7)
    ax.set_title("Part 1: ground-truth trajectories under an undefended range-falsification attack\n"
                 "(circles = start, squares/star = end)")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ax.legend(fontsize=8, loc="best")
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "part1_trajectories.png"), dpi=150)
    plt.close(fig)

    # ---- Part 1b: minimum pairwise separation vs time ----
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(t, res["true_min_sep_series"][:cutoff], color="#333333", lw=1.5, label="true min. pairwise separation")
    ax.axhline(D_MIN, color="#d62728", ls="--", lw=1.2, label=f"collision radius ({D_MIN} m)")
    ax.axvline(onset_t, color="#999999", ls=":", lw=1.2, label="attack onset")
    if res["collision_cycle"] is not None:
        ax.axvline(res["collision_cycle"] * DT, color="#d62728", ls="-", lw=1.0, alpha=0.6,
                   label="collision threshold crossed")
    ax.set_title("Part 1: swarm safety margin with NO detection/mitigation active")
    ax.set_xlabel("time (s)"); ax.set_ylabel("distance (m)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "part1_min_separation.png"), dpi=150)
    plt.close(fig)

    # ---- Part 2a: Layer 1 (NIS + CUSUM) on the attacked link ----
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    axes[0].plot(t_full, res["hist_nis_link"], color="#333333", lw=1.0)
    axes[0].axhline(10.83, color="#d62728", ls="--", lw=1.0, label=r"$\chi^2_1$ threshold (p=0.001)")
    axes[0].axvline(onset_t, color="#999999", ls=":", lw=1.0)
    axes[0].set_ylabel("NIS")
    axes[0].set_title(f"Part 2, Layer 1: instantaneous gate on link "
                      f"(D{VICTIM+1} observes D{ATTACKER+1})")
    axes[0].legend(fontsize=8)
    axes[1].plot(t_full, res["hist_cplus"], color="#d62728", lw=1.3, label=r"$C^+$ accumulator")
    axes[1].plot(t_full, res["hist_cminus"], color="#1f77b4", lw=1.3, label=r"$C^-$ accumulator")
    axes[1].axhline(5.0, color="#333333", ls="--", lw=1.0, label="alarm threshold h")
    axes[1].axvline(onset_t, color="#999999", ls=":", lw=1.0, label="attack onset")
    axes[1].set_ylabel("CUSUM statistic"); axes[1].set_xlabel("time (s)")
    axes[1].set_title("Two-sided CUSUM (Sec. 6.1): either accumulator crossing h flags a\n"
                      "sustained anomaly the instantaneous gate above mostly misses")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "part2_layer1.png"), dpi=150)
    plt.close(fig)

    # ---- Part 2b: Layer 2 leave-one-out attribution ----
    fig, ax = plt.subplots(figsize=(8, 4.5))
    other_labeled = False
    for k in range(N):
        if k == ATTACKER:
            ax.plot(t_full, res["hist_delta"][:, k], color="#d62728", lw=2.2,
                    label=f"{labels[k]} (attacker)", zorder=5)
        else:
            ax.plot(t_full, res["hist_delta"][:, k], color="#7f7f7f", lw=0.8, alpha=0.7,
                    label="other drones" if not other_labeled else None)
            other_labeled = True
    ax.axvline(onset_t, color="#999999", ls=":", lw=1.0, label="attack onset")
    ax.set_title(r"Part 2, Layer 2: $D{}$'s local leave-one-out attribution $\Delta_m$ (Algorithm 2)"
                 .format(VICTIM + 1))
    ax.set_xlabel("time (s)"); ax.set_ylabel(r"$\Delta_m$")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "part2_layer2.png"), dpi=150)
    plt.close(fig)

    # ---- Part 2c: combined evidence E_i(attacker) per observer ----
    fig, ax = plt.subplots(figsize=(8, 4.5))
    other_labeled = False
    victim_labeled = False
    for i in range(N):
        if i == ATTACKER:
            continue
        if i in VICTIMS:
            ax.plot(t_full, res["hist_evidence_attacker"][:, i], color="#1f77b4", lw=2.0,
                    label="victims' view (Layer 3 available)" if not victim_labeled else None, zorder=5)
            victim_labeled = True
        else:
            ax.plot(t_full, res["hist_evidence_attacker"][:, i], color="#7f7f7f", lw=0.8, alpha=0.7,
                    label="other drones' view" if not other_labeled else None)
            other_labeled = True
    ax.axhline(3.0, color="#333333", ls="--", lw=1.0, label=r"declare-compromised threshold $\Theta$")
    ax.axvline(onset_t, color="#999999", ls=":", lw=1.0, label="attack onset")
    dc = res["detection_cycle_per_observer"].get(VICTIM)
    if dc is not None:
        ax.axvline(dc * DT, color="#2ca02c", ls="-", lw=1.3,
                  label=f"D{VICTIM+1} (a victim) declares D{ATTACKER+1} compromised (t={dc*DT:.2f}s)")
    ax.set_title(r"Part 2, Sec. 6.4: each drone's local evidence score $E_i(\mathrm{attacker})$")
    ax.set_xlabel("time (s)"); ax.set_ylabel(r"$E_i(j{=}\mathrm{attacker})$")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "part2_evidence.png"), dpi=150)
    plt.close(fig)

    # ---- Part 2d: how many drones have detected AND identified the attacker ----
    fig, ax = plt.subplots(figsize=(8, 4.5))
    n_others = N - 1
    ax.plot(t_full, res["hist_n_detected"], color="#2ca02c", lw=2.0, drawstyle="steps-post")
    ax.axhline(n_others, color="#999999", ls="--", lw=1.0, label=f"all {n_others} other drones")
    ax.axvline(onset_t, color="#999999", ls=":", lw=1.0, label="attack onset")
    ax.set_ylim(-0.5, n_others + 1)
    ax.set_title(f"Part 2: number of drones that have identified D{ATTACKER+1} as compromised")
    ax.set_xlabel("time (s)"); ax.set_ylabel("drones that have declared the attacker compromised")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "part2_detection_count.png"), dpi=150)
    plt.close(fig)


def write_summary(res: dict) -> None:
    lines = []
    lines.append("=== Baseline outcome (no mitigation, Sec. 3 scope; physical danger not the focus) ===")
    if res["collision_cycle"] is not None:
        lines.append(f"Collision threshold ({D_MIN} m) crossed at cycle {res['collision_cycle']} "
                      f"(t = {res['collision_cycle']*DT:.2f}s)")
    else:
        lines.append(f"Collision threshold ({D_MIN} m) never crossed in {CYCLES} cycles "
                      f"(min separation reached: {res['true_min_sep_series'].min():.2f} m)")
    lines.append("")
    lines.append("=== Detection outcome (Sec. 6) ===")
    n_others = N - 1
    n_ever_detected = sum(1 for c in res["detection_cycle_per_observer"].values() if c is not None)
    lines.append(f"{n_ever_detected} / {n_others} other drones detected and identified "
                 f"D{ATTACKER+1} as the compromised drone by the end of the simulation.")
    lines.append("")
    for i, c in sorted(res["detection_cycle_per_observer"].items(), key=lambda kv: (kv[1] is None, kv[1])):
        label = f"D{i+1}"
        tag = " (victim)" if i in VICTIMS else ""
        if c is None:
            lines.append(f"  {label}{tag}: never declared D{ATTACKER+1} compromised in {CYCLES} cycles")
        else:
            lines.append(f"  {label}{tag}: declared D{ATTACKER+1} compromised at cycle {c} (t = {c*DT:.2f}s)")
    lines.append("")
    n_fp = len(res["false_positive_log"])
    if n_fp == 0:
        lines.append("False positives: none. No observer ever declared an honest drone compromised.")
    else:
        lines.append(f"False positives: {n_fp} (observer, wrongly-accused) events:")
        for (fc, obs, accused) in res["false_positive_log"]:
            lines.append(f"  D{obs+1} wrongly declared D{accused+1} compromised at cycle {fc} (t = {fc*DT:.2f}s)")
    lines.append("")
    victim_labels = ", ".join(f"D{v+1}" for v in VICTIMS)
    profile_desc = {
        "constant": f"step to {ATTACK_MAGNITUDE_M} m at onset",
        "staircase": f"staircase +{ATTACK_STEP_SIZE_M} m every {ATTACK_STEP_EVERY} cycles",
        "ramp": f"linear ramp to {ATTACK_MAGNITUDE_M} m over {ATTACK_RAMP_CYCLES} cycles",
        "oscillating": f"sinusoid, amplitude {ATTACK_AMPLITUDE_M} m, period {ATTACK_PERIOD_CYCLES} cycles",
        "intermittent": f"pulsed {ATTACK_MAGNITUDE_M} m, {ATTACK_PULSE_ON_CYCLES} on / {ATTACK_PULSE_OFF_CYCLES} off cycles",
        "none": "no falsification (control condition)",
    }[ATTACK_PROFILE]
    lines.append(f"Attack: D{ATTACKER+1} -> {{{victim_labels}}} ({len(VICTIMS)} simultaneously "
                 f"falsified links), {ATTACK_DIRECTION}, profile={ATTACK_PROFILE} ({profile_desc}), "
                 f"onset cycle {ATTACK_ONSET_CYCLE}, hearing range {HEARING_RANGE_M} m")
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(OUT, "summary.txt"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    result = run()
    make_plots(result)
    write_summary(result)
    print(f"\nPlots written to {OUT}")
