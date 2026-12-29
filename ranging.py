"""
ranging.py
==========
Simulates one full-mesh ranging cycle (Sec. "TDMA Mesh Schedule": every
pair ranges once per cycle) and the attacker's range-falsification
mechanism (Sec. 3, "Mechanism of Range Falsification").

Attacker model implemented here (documented explicitly, since the paper's
Layer 3 defense depends on exactly *how* the lie is introduced):
the compromised drone's raw DS-TWR timestamp components are computed
honestly by its own firmware; the single point of tampering is the final
reported distance scalar it broadcasts, overwritten just before
transmission -- mirroring the original (unmodified) implementation's
`n_dist_cm[idx]` assignment. Consequently:
  - The falsified value is what every OTHER drone's pairwise EKF and Layer-2
    matrix observe for that link.
  - The attacker's own raw components remain honest, so an honest
    initiator's independent recomputation (Layer 3, Sec. 6.3) reproduces the
    TRUE distance and will mismatch the attacker's tampered broadcast.
This is one faithful, natural realization of "numeric fabrication"
(Sec. 3, Sec. 6.3) -- not the only conceivable one, but the one that keeps
the attacker's local raw timestamps genuinely honest.
"""
from __future__ import annotations
import numpy as np


class AttackConfig:
    """
    Attack profile taxonomy (Sec. "Evaluation"). Each profile stresses a
    different piece of the detection architecture; see bias_at() for the
    exact rule and the evaluation writeup for what each is meant to show.

    profile="constant": full bias applied abruptly at onset_cycle and held.
        Stresses Layer 1's instantaneous chi-square gate -- the easy case,
        expected to be caught immediately.

    profile="staircase" (default, matches earlier versions of this sim):
        the reported distance jumps by step_size_m every step_every
        cycles until magnitude_m is reached, then holds. Stresses Layer
        1's CUSUM accumulator specifically -- individually-small jumps
        that a single-sample gate can miss but a sequential test cannot.

        IMPORTANT, learned the hard way while scaling this simulation to
        larger N: magnitude_m is a CEILING, not a target automatically
        reached. Within a finite simulation of C cycles the actual
        achieved bias by the end is
            min(magnitude_m, ((C - onset_cycle) // step_every) * step_size_m).
        If magnitude_m is set well above what the ramp rate can reach in
        the simulated duration, changing magnitude_m has NO effect at
        all -- only step_size_m (and step_every) do.

    profile="ramp": smooth linear increase from 0 to magnitude_m over
        ramp_cycles. NEGATIVE RESULT, reported honestly rather than
        avoided: verified empirically that a smooth linear ramp is
        perfectly absorbed by a constant-velocity EKF's velocity state (a
        linear range ramp is indistinguishable from the neighbor
        legitimately moving away at constant speed) -- Layer 1 is
        structurally blind to this profile regardless of tuning. Included
        specifically so the evaluation states this limitation plainly.

    profile="oscillating": zero-mean sinusoidal bias, amplitude_m and
        period_cycles. Tests whether CUSUM's net-drift accumulation
        (which relies on a persistently-signed residual) is blind to a
        bias that never holds a consistent sign for long -- expected yes,
        an honest limitation to demonstrate rather than a strength.

    profile="intermittent": square-wave on/off pulsing at magnitude_m,
        pulse_on_cycles on and pulse_off_cycles off, starting at
        onset_cycle. Tests detection latency under a "hit and run"
        strategy -- does an accumulator reset during the off-phase before
        crossing threshold?

    profile="none": no bias ever (a control condition, not a real
        attack) -- used to measure the false-positive rate in the absence
        of any actual falsification.

    sophistication="naive" (default): the attacker's raw DS-TWR
        timestamp components remain honest; only the final broadcast
        scalar is tampered (see module docstring). Layer 3's two-party
        cross-check (Sec. 6.3) catches this unambiguously, since
        recomputing from the honest raw components reproduces the true
        distance.

    sophistication="smart": Sec. 9.3/9.5's "self-consistent fabrication"
        limitation, actually modeled rather than only discussed --
        the attacker fabricates its raw components AND the final result
        TOGETHER, consistently, so an honest initiator's two-party
        recomputation reproduces the SAME falsified value rather than the
        true one. This defeats the baseline two-party Layer 3 check by
        construction; see third_witness_check() in detection.py and
        RangingCycle.witness_estimate below for the Sec. 9.5 upgrade that
        targets this specific gap with a third, independent witness.

    profile="fictitious_point" (paper Sec. 3.1 / Sec. 6.2's "Bounding the
        fictitious-point construction"): rather than adding a scalar bias
        to each victim's reported distance independently, the attacker
        picks a single fictitious point q and reports, to EVERY neighbor
        it ranges against this cycle (not just the drones in `victims` --
        see the module-level note in RangingCycle.__init__ for why),
        the honest Euclidean distance from q to that neighbor. Because
        every one of these reports is computed from the same real point
        q, the resulting local sub-matrix any observer builds is a
        genuinely valid Euclidean configuration -- this is exactly what
        makes it undetectable by Layer 2's consistency checks by
        construction (see detection.py's leave_one_out_scores /
        robust_leave_one_out_scores, which only ever check internal
        consistency, never ground truth). `magnitude_m` and
        `ramp_cycles` are reused here as the displacement ‖q - p_A‖'s
        ceiling and ramp duration (identical growth law to profile=
        "ramp"), specifically so this profile can be compared against a
        matched-rate ordinary ramp attacker at the same displacement
        schedule (the paper's Sec. 8.7 "time-to-harm vs. time-to-declare"
        comparison). `direction` ("enlarge"/"reduce") controls whether q
        moves away from or toward the first victim in `victims` (used
        only to pick a physically meaningful default direction; see
        `fictitious_direction` to override it explicitly).
    """

    def __init__(self, attacker: int, victims: list[int], direction: str,
                 magnitude_m: float, onset_cycle: int,
                 profile: str = "staircase",
                 step_every: int = 10, step_size_m: float = 0.05,
                 ramp_cycles: int = 60,
                 amplitude_m: float | None = None, period_cycles: int = 40,
                 pulse_on_cycles: int = 20, pulse_off_cycles: int = 20,
                 sophistication: str = "naive",
                 fictitious_direction: np.ndarray | None = None):
        assert direction in ("enlarge", "reduce")
        assert profile in ("constant", "staircase", "ramp", "oscillating",
                            "intermittent", "none", "fictitious_point")
        assert sophistication in ("naive", "smart")
        self.attacker = attacker
        self.victims = set(victims)
        self.direction = direction
        self.magnitude_m = magnitude_m
        self.onset_cycle = onset_cycle
        self.profile = profile
        self.step_every = max(step_every, 1)
        self.step_size_m = step_size_m
        self.ramp_cycles = max(ramp_cycles, 1)
        self.amplitude_m = amplitude_m if amplitude_m is not None else magnitude_m
        self.period_cycles = max(period_cycles, 1)
        self.pulse_on_cycles = max(pulse_on_cycles, 1)
        self.pulse_off_cycles = max(pulse_off_cycles, 1)
        self.sophistication = sophistication
        # Sec. 3.1/6.2 upgrade: explicit override for q's displacement
        # direction (a 2D unit-ish vector; normalized internally). If
        # None (default), RangingCycle computes a physically meaningful
        # default from swarm geometry each cycle (see its docstring).
        self.fictitious_direction = fictitious_direction

    def fictitious_displacement(self, cycle_idx: int) -> float:
        """Scalar magnitude ||q - p_A|| at this cycle, for profile=
        "fictitious_point" only. Deliberately IDENTICAL growth law to the
        "ramp" profile (linear 0 -> magnitude_m over ramp_cycles) so the
        two can be directly rate-matched in the paper's closed-loop
        time-to-harm comparison (Sec. 8.7)."""
        if cycle_idx < self.onset_cycle:
            return 0.0
        t = cycle_idx - self.onset_cycle
        frac = min(1.0, t / self.ramp_cycles)
        return self.magnitude_m * frac

    def bias_at(self, cycle_idx: int) -> float:
        """Signed bias (m) added to the honest distance at this cycle."""
        if self.profile == "none":
            return 0.0
        if cycle_idx < self.onset_cycle:
            return 0.0
        sign = 1.0 if self.direction == "enlarge" else -1.0
        t = cycle_idx - self.onset_cycle

        if self.profile == "constant":
            magnitude = self.magnitude_m

        elif self.profile == "staircase":
            n_steps = t // self.step_every
            magnitude = min(self.magnitude_m, n_steps * self.step_size_m)

        elif self.profile == "ramp":
            frac = min(1.0, t / self.ramp_cycles)
            magnitude = self.magnitude_m * frac

        elif self.profile == "oscillating":
            # Zero-mean: can swing negative, so this does not use `sign` --
            # the direction parameter is not meaningful for this profile.
            return self.amplitude_m * np.sin(2 * np.pi * t / self.period_cycles)

        elif self.profile == "intermittent":
            period = self.pulse_on_cycles + self.pulse_off_cycles
            in_pulse = (t % period) < self.pulse_on_cycles
            magnitude = self.magnitude_m if in_pulse else 0.0

        elif self.profile == "fictitious_point":
            # Never actually reached in the normal falsification loop
            # (RangingCycle.__init__ takes the dedicated q-based path for
            # this profile and never calls bias_at() post-onset) -- this
            # branch exists only so a direct/incidental call doesn't raise.
            return 0.0

        else:
            raise ValueError(f"unknown profile: {self.profile}")

        return sign * magnitude

    def affects(self, i: int, j: int) -> bool:
        """True if this exchange has the attacker reporting to a victim."""
        if self.attacker == i:
            return j in self.victims
        if self.attacker == j:
            return i in self.victims
        return False


class RangingCycle:
    """
    One full-mesh ranging cycle's results, for a given swarm ground truth.

    Sec. 9.5 upgrades over the original version of this class:
      - NLOS simulation: a random subset of pairs each cycle experience a
        benign non-line-of-sight event, biasing the TRUE measurement
        (independent of any attack -- this can happen to any pair,
        including honest ones) and producing a lower simulated "quality"
        value that Layer 2 can use to down-weight that edge before
        checking geometric consistency (Sec. 9.2's "no distinction
        between malicious and benign inconsistency" limitation).
      - `witness_estimate`: for attacked pairs, an independent, coarse,
        third-party physical-layer distance estimate (larger noise, not
        derived from either exchanging party's self-reported timestamps
        at all) -- the Sec. 9.5 upgrade against self-consistent
        ("smart") fabrication, which defeats the two-party Layer 3 check
        by construction. See third_witness_check() in detection.py.

    Sec. 6.2/6.3.1 upgrade (this round):
      - `profile="fictitious_point"` falsifies EVERY pair incident on the
        attacker this cycle (not just `attack.victims`), computed from a
        single fictitious point q rather than an independent per-victim
        bias -- see AttackConfig's docstring for why this specific
        construction is what defeats Layer 2. This is a deliberate,
        documented departure from every other profile's `attack.affects()`
        gating (see the loop below).
      - `witness_samples`: when `witness_count_max > 1`, ADDITIONAL
        independent witness draws beyond the original single sample
        (Sec. 6.3.1's multi-witness aggregation). The original single
        sample's RNG draw is unchanged in position/order for backward
        compatibility -- `witness_count_max=1` (the default) reproduces
        the prior version's exact RNG stream and hence every existing
        calibrated result bit-for-bit; only `witness_count_max > 1`
        consumes additional draws, and only for attacker-incident pairs.
    """

    def __init__(self, swarm, sigma_range: float, rng: np.random.Generator,
                 attack: AttackConfig | None, cycle_idx: int,
                 quantization_std: float = 0.01,
                 nlos_prob: float = 0.008, nlos_bias_range: tuple[float, float] = (0.06, 0.25),
                 witness_noise_std: float = 0.5, witness_available_prob: float = 0.7,
                 witness_count_max: int = 1, layer3_all_pairs: bool = False):
        n = swarm.n
        self.true_dist: dict[tuple[int, int], float] = {}
        self.reported_dist: dict[tuple[int, int], float] = {}
        # Layer-3 independent recomputation, only meaningful/used for pairs
        # where the attacker is the responder (Sec. 6.3).
        self.layer3_recompute: dict[tuple[int, int], float] = {}
        # Sec. 9.5: third-party witness estimate, for the same pairs, used
        # against "smart" (self-consistent) fabrication specifically.
        # Kept as a single scalar (first sample) for exact backward
        # compatibility with every existing calibrated witness-tolerance
        # result -- see `witness_samples` below for the (opt-in) multi-
        # witness list used by the new sequential accumulator.
        self.witness_estimate: dict[tuple[int, int], float] = {}
        self.witness_samples: dict[tuple[int, int], list[float]] = {}
        self.attacked_pairs: set[tuple[int, int]] = set()
        # Sec. 9.5: NLOS quality in [0, 1] per pair, 1.0 = clean line-of-sight.
        self.quality: dict[tuple[int, int], float] = {}
        self.nlos_pairs: set[tuple[int, int]] = set()

        # Sec. 3.1/6.2: for profile="fictitious_point", compute the
        # attacker's single fictitious point q ONCE per cycle (not per
        # pair) -- every one of the attacker's incident edges this cycle
        # reports the honest distance FROM q, which is exactly what makes
        # the resulting local sub-matrix a genuine Euclidean configuration
        # (see AttackConfig's docstring). Direction defaults to the axis
        # through the attacker's true position and its first victim
        # (away from it for "enlarge", toward it for "reduce"), unless
        # `attack.fictitious_direction` overrides it explicitly.
        q_pos = None
        if (attack is not None and attack.profile == "fictitious_point"
                and cycle_idx >= attack.onset_cycle):
            p_a = swarm.pos[attack.attacker]
            displacement = attack.fictitious_displacement(cycle_idx)
            if attack.fictitious_direction is not None:
                d = np.asarray(attack.fictitious_direction, dtype=float)
                norm = np.linalg.norm(d)
                direction = d / norm if norm > 1e-9 else np.array([1.0, 0.0])
            elif attack.victims:
                p_v = swarm.pos[sorted(attack.victims)[0]]
                axis = p_a - p_v
                norm = np.linalg.norm(axis)
                away = axis / norm if norm > 1e-9 else np.array([1.0, 0.0])
                direction = away if attack.direction == "enlarge" else -away
            else:
                direction = np.array([1.0, 0.0])
            q_pos = p_a + displacement * direction

        for i in range(n):
            for j in range(i + 1, n):
                d_true = float(np.linalg.norm(swarm.pos[j] - swarm.pos[i]))
                self.true_dist[(i, j)] = d_true

                # --- Benign NLOS event (Sec. 3.3): independent of any
                # attack, biases the TRUE measurement positive (a
                # reflected/diffracted path is always longer than the
                # direct one) and degrades the observable quality metric.
                is_nlos = rng.random() < nlos_prob
                nlos_bias = 0.0
                if is_nlos:
                    nlos_bias = rng.uniform(*nlos_bias_range)
                    self.nlos_pairs.add((i, j))
                self.quality[(i, j)] = float(rng.uniform(0.1, 0.4) if is_nlos else rng.uniform(0.7, 1.0))

                noisy = d_true + nlos_bias + rng.normal(0.0, sigma_range)
                reported = noisy
                is_fictitious_pair = (q_pos is not None and
                                      (i == attack.attacker or j == attack.attacker))
                if is_fictitious_pair:
                    # Sec. 3.1/6.2: report the honest distance from q to
                    # the OTHER endpoint, for every attacker-incident edge
                    # this cycle -- deliberately bypasses attack.affects()
                    # (which only gates `victims`), since this construction
                    # is only geometrically self-consistent, and hence only
                    # undetectable by Layer 2, when it is applied to ALL of
                    # the attacker's edges an observer might overhear, not
                    # just the drones it intends physical harm against.
                    other = j if i == attack.attacker else i
                    reported = float(np.linalg.norm(q_pos - swarm.pos[other])) + rng.normal(0.0, sigma_range)
                    self.attacked_pairs.add((i, j))
                elif attack is not None and attack.affects(i, j):
                    bias = attack.bias_at(cycle_idx)
                    if bias != 0.0:
                        reported = noisy + bias
                        self.attacked_pairs.add((i, j))
                self.reported_dist[(i, j)] = reported

                # Honest raw-component recomputation an initiator could do:
                # it recomputes from the SAME underlying exchange (same raw
                # timestamps, same noise realization), not a fresh independent
                # measurement -- so absent an attack it agrees with `noisy`
                # up to only quantization-scale residual (Sec. 6.3), not the
                # full ranging-noise std used for `noisy` itself.
                # layer3_all_pairs (ranging-stack cross-check, Stage A): every
                # exchange carries Rb/Db and can be overheard, not only the
                # attacker's -- otherwise Layer 3 and the witness gates are
                # an oracle that can never fire on an honest link.
                if layer3_all_pairs or (attack is not None and (i == attack.attacker or j == attack.attacker)):
                    if (attack is not None and attack.sophistication == "smart"
                            and (i, j) in self.attacked_pairs):
                        # Sec. 9.5: the attacker fabricates its raw
                        # components to match the ALREADY-falsified
                        # reported value, so the two-party recomputation
                        # reproduces the lie rather than the truth --
                        # this is what makes "smart" fabrication defeat
                        # the baseline Layer 3 check by construction.
                        self.layer3_recompute[(i, j)] = reported + rng.normal(0.0, quantization_std)
                    else:
                        self.layer3_recompute[(i, j)] = noisy + rng.normal(0.0, quantization_std)

                    # Sec. 9.5 third witness: an independent overhearing
                    # drone's own coarse physical-layer estimate of this
                    # same exchange. Based on the TRUE distance (a passive
                    # listener observes the real radio burst, not either
                    # party's self-reported timestamps), so it is
                    # unaffected by either naive OR smart fabrication --
                    # only available with `witness_available_prob`
                    # probability (modeling that not every exchange has a
                    # third drone in range to overhear it).
                    #
                    # This FIRST draw's rng consumption is unchanged from
                    # every prior version of this file (same two rng calls,
                    # same order) -- exact backward compatibility for
                    # witness_count_max=1 (the default).
                    samples: list[float] = []
                    if rng.random() < witness_available_prob:
                        w0 = d_true + rng.normal(0.0, witness_noise_std)
                        self.witness_estimate[(i, j)] = w0
                        samples.append(w0)
                    # Sec. 6.3.1 multi-witness aggregation upgrade: only
                    # consumes EXTRA rng draws (beyond the original single
                    # sample above) when explicitly requested.
                    for _ in range(witness_count_max - 1):
                        if rng.random() < witness_available_prob:
                            samples.append(d_true + rng.normal(0.0, witness_noise_std))
                    if samples:
                        self.witness_samples[(i, j)] = samples

    def get(self, i: int, j: int) -> float:
        return self.reported_dist[(i, j)] if i < j else self.reported_dist[(j, i)]

    def get_layer3(self, i: int, j: int) -> float | None:
        key = (i, j) if i < j else (j, i)
        return self.layer3_recompute.get(key)

    def get_witness(self, i: int, j: int) -> float | None:
        key = (i, j) if i < j else (j, i)
        return self.witness_estimate.get(key)

    def get_witness_aggregate(self, i: int, j: int) -> float | None:
        """Sec. 6.3.1: mean of every independent witness sample available
        this cycle for (i, j) (inverse-variance weighting collapses to a
        plain mean under the identical-noise model used here), or None if
        no witness overheard this exchange at all. Used by the sequential
        witness-residual accumulator; the original single-sample
        get_witness() above is untouched and still drives the existing
        instantaneous witness check."""
        key = (i, j) if i < j else (j, i)
        samples = self.witness_samples.get(key)
        return float(np.mean(samples)) if samples else None

    def get_quality(self, i: int, j: int) -> float:
        key = (i, j) if i < j else (j, i)
        return self.quality.get(key, 1.0)
