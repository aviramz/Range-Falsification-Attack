"""
detection.py
============
Implements the paper's three detection layers (Sec. 6) plus the local
per-neighbor evidence combination (Sec. 6.4), UPGRADED per the discussion
section's "Toward Addressing These Limitations" (Sec. 9.5): every upgrade
proposed there is implemented, EXCEPT the two that are out of scope given
the single-attacker model this paper (and this codebase) assumes
throughout:
  - Layer 2's gossip/relay mitigation for sparse connectivity is NOT
    implemented -- it directly contradicts an assumption already stated
    in the threat model (Sec. 3): "we do not consider mechanisms for
    propagating range information between drones that cannot directly
    overhear one another."
  - Layer 2's IMU cross-check against consistency-preserving (uniform
    scaling/rotation) attacks is NOT implemented -- that attack class is
    already excluded from the threat model (Sec. 3.4) as requiring
    capabilities beyond a single compromised drone.

This simulation models partial connectivity (see HEARING_RANGE_M in
simulate.py). Layer 1 and Layer 3 only ever use a drone's own direct
measurement, which always exists (ranging is still full-mesh every cycle).
Layer 2's leave_one_out_scores()/robust_leave_one_out_scores() are called
once PER OBSERVER in simulate.py's main loop, each on that observer's own
local matrix restricted to whichever other drones are within its hearing
range -- the paper's actual per-drone/local design, not a simplification.

None of the upgrades below have been evaluated at paper scale (see
EVALUATION.md); each is a first-pass, reasonable-default implementation
intended to be tunable and testable, not a claim of optimality.
"""
from __future__ import annotations
import collections
import numpy as np


# ----------------------------------------------------------------------
# Layer 1: per-link statistical gate (Sec. 6.1), upgraded per Sec. 9.5
# ----------------------------------------------------------------------
class PerLinkGate:
    """
    Sec. 9.5 upgrades over the baseline two-sided CUSUM, all individually
    inspectable via their own flag/level so the baseline behavior remains
    understandable on its own:

    1. Magnitude-based accumulator (C_mag): sums |standardized innovation|
       regardless of sign, catching a sign-alternating (oscillating) bias
       that resets both signed accumulators before either crosses
       threshold (Sec. 9.4's "sign-alternating bias" discussion).
    2. Leaky decay (gamma < 1 multiplicative retention, applied before the
       usual subtractive slack): during an "off" period of an intermittent
       attack, this decays large accumulated values more slowly than a
       purely subtractive max(0, C-k) does, retaining more evidence across
       repeated short bursts (Sec. 9.1's "intermittent falsification").
    3. Adaptive slack (k re-estimated from a rolling window of recent
       |standardized innovation|, rather than a single fixed global
       constant): removes the fixed, effectively-public target an
       attacker could otherwise pace a bias just underneath
       (Sec. 9.1's "pacing under a known slack").
    4. Ramp-matched detector: a sliding-window linear regression of the
       standardized innovation against cycle index. A sustained ramp
       produces a statistically significant nonzero slope even while
       remaining within any single-sample or level-change test's blind
       spot (Sec. 9.1's "smooth, gradual change" limitation).
    """

    def __init__(self, chi2_thresh: float = 10.83, k: float = 0.3, h: float = 5.0,
                 h_mag: float = 20.0, leak_gamma: float = 0.98,
                 adaptive_k: bool = True, k_window: int = 40, k_multiplier: float = 1.5,
                 ramp_window: int = 15, ramp_slope_thresh: float = 0.3,
                 k_mag: float = 0.85):
        self.chi2_thresh = chi2_thresh
        self.k_fixed = k
        self.h = h
        self.h_mag = h_mag
        self.leak_gamma = leak_gamma
        self.adaptive_k = adaptive_k
        self.k_multiplier = k_multiplier
        self.ramp_slope_thresh = ramp_slope_thresh
        # C_mag accumulates |standardized_innovation|, a FOLDED (always >= 0)
        # quantity whose null-hypothesis mean is E[|Z|] ~= sqrt(2/pi) ~= 0.80
        # for a well-calibrated N(0,1) innovation -- NOT 0, unlike C_plus/
        # C_minus's signed innovation. Reusing k_fixed=0.3 (calibrated for
        # the signed statistic) as C_mag's slack leaves positive drift
        # (~0.8 - 0.3 = +0.5/cycle) baked in regardless of any attack, so
        # C_mag climbs unboundedly on every honest link given enough cycles
        # and will eventually cross any finite h_mag. k_mag is C_mag's own,
        # separately-calibrated slack, set near the true null-hypothesis
        # mean so drift is ~0 absent a genuine bias.
        self.k_mag_fixed = k_mag

        self.C_plus = 0.0
        self.C_minus = 0.0
        self.C_mag = 0.0
        self.instant_flag = False
        self.sequential_flag = False
        self.magnitude_flag = False
        self.ramp_flag = False
        self.direction: str | None = None

        self._innov_window: collections.deque = collections.deque(maxlen=k_window)
        self._ramp_window: collections.deque = collections.deque(maxlen=ramp_window)

    @property
    def k(self) -> float:
        """Adaptive slack: k_multiplier times the recent mean |innovation|,
        falling back to the fixed constant until enough history exists."""
        if not self.adaptive_k or len(self._innov_window) < self._innov_window.maxlen:
            return self.k_fixed
        return max(self.k_fixed, self.k_multiplier * float(np.mean(self._innov_window)))

    @property
    def k_mag(self) -> float:
        """
        C_mag's own slack, calibrated to the null-hypothesis mean of
        |standardized_innovation| itself (NOT k_multiplier times it --
        that multiplier is what makes the signed CUSUM's k deliberately
        larger than typical spread, to resist pacing; applying the same
        multiplier here would just recreate a drift/threshold mismatch in
        the other direction). Falls back to the fixed constant until
        enough history exists, matching k's behavior.
        """
        if not self.adaptive_k or len(self._innov_window) < self._innov_window.maxlen:
            return self.k_mag_fixed
        return max(self.k_mag_fixed, float(np.mean(self._innov_window)))

    def update(self, nis: float, standardized_innovation: float) -> None:
        self.instant_flag = nis > self.chi2_thresh

        # Calibrate the adaptive slack(s) ONCE from the link's early
        # history, then freeze -- do not keep rolling new samples in
        # forever. A live rolling window lets a growing attack bias
        # contaminate its own calibration data (k, k_mag would rise in
        # lockstep with the bias), mirroring the exact self-poisoning
        # failure mode AdaptiveLayer3Gate already guards against ("so a
        # real, sustained attack does not inflate its own tolerance").
        # Freezing after the initial fill (which completes well before
        # this simulation's attack onset) keeps both slacks anchored to
        # the link's true ambient noise permanently.
        if len(self._innov_window) < self._innov_window.maxlen:
            self._innov_window.append(abs(standardized_innovation))
        k = self.k
        k_mag = self.k_mag

        self.C_plus = max(0.0, self.leak_gamma * self.C_plus + standardized_innovation - k)
        self.C_minus = max(0.0, self.leak_gamma * self.C_minus - standardized_innovation - k)
        self.C_mag = max(0.0, self.leak_gamma * self.C_mag + abs(standardized_innovation) - k_mag)

        self.sequential_flag = (self.C_plus > self.h) or (self.C_minus > self.h)
        self.magnitude_flag = self.C_mag > self.h_mag
        if self.C_plus > self.h:
            self.direction = "enlarge"
        elif self.C_minus > self.h:
            self.direction = "reduce"

        self._ramp_window.append(standardized_innovation)
        self.ramp_flag = False
        if len(self._ramp_window) == self._ramp_window.maxlen:
            y = np.array(self._ramp_window)
            x = np.arange(len(y), dtype=float)
            x_mean, y_mean = x.mean(), y.mean()
            denom = np.sum((x - x_mean) ** 2)
            if denom > 1e-9:
                slope = np.sum((x - x_mean) * (y - y_mean)) / denom
                if abs(slope) * len(y) > self.ramp_slope_thresh * len(y):
                    self.ramp_flag = True

    @property
    def any_flag(self) -> bool:
        """Any of the four Layer 1 sub-detectors firing on this link."""
        return self.instant_flag or self.sequential_flag or self.magnitude_flag or self.ramp_flag

    @property
    def level(self) -> float:
        """
        Continuous "how close to alarm" ratio, the maximum across all
        three accumulator-based sub-detectors' own normalized scale. Used
        by the evidence combination's super-additive co-occurrence bonus
        (Sec. 9.5) to detect co-occurring SUB-THRESHOLD signals across
        layers (Sec. 9.4's "worst-case conjunction" pattern), not just
        post-threshold alarms.
        """
        return max(self.C_plus / self.h, self.C_minus / self.h, self.C_mag / self.h_mag)


# ----------------------------------------------------------------------
# Layer 2: distributed geometric consistency (Sec. 6.2), upgraded per Sec. 9.5
# ----------------------------------------------------------------------
def classical_mds_2d(D: np.ndarray) -> np.ndarray:
    n = D.shape[0]
    D2 = D ** 2
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ D2 @ J
    eigvals, eigvecs = np.linalg.eigh(B)
    order = np.argsort(eigvals)[::-1][:2]
    top_vals = np.clip(eigvals[order], 0, None)
    L = np.diag(np.sqrt(top_vals))
    return eigvecs[:, order] @ L


def local_matrix_confidence(D: np.ndarray) -> float:
    """
    Sec. 9.5 upgrade: a conditioning proxy for a local distance matrix,
    used to down-weight Layer 2's contribution when the observer's own
    local neighborhood is close to geometrically degenerate (near-
    collinear), per Sec. 9.4's "local geometric degeneracy" pattern --
    the non-collinearity assumption is stated globally (Sec. 3.1) but
    does not preclude a locally-degenerate sub-neighborhood.

    Ratio of the second-largest to the largest eigenvalue of the doubly-
    centered Gram matrix B used by classical MDS: near 1 for a well-
    spread 2D configuration, near 0 for a configuration collapsing toward
    a line (where only one dimension carries real geometric information).
    """
    n = D.shape[0]
    D2 = D ** 2
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ D2 @ J
    eigvals = np.sort(np.linalg.eigvalsh(B))[::-1]
    top2 = np.clip(eigvals[:2], 0, None)
    if top2[0] < 1e-9:
        return 0.0
    return float(top2[1] / top2[0])


def _stress(D: np.ndarray, P: np.ndarray) -> float:
    n = P.shape[0]
    total = 0.0
    for a in range(n):
        for b in range(a + 1, n):
            dhat = np.linalg.norm(P[a] - P[b])
            r = D[a, b] - dhat
            total += r * r
    return total


def _weighted_stress(D: np.ndarray, P: np.ndarray, W: np.ndarray) -> float:
    n = P.shape[0]
    total = 0.0
    for a in range(n):
        for b in range(a + 1, n):
            dhat = np.linalg.norm(P[a] - P[b])
            r = D[a, b] - dhat
            total += W[a, b] * r * r
    return total


def _smacof_weighted(D: np.ndarray, W: np.ndarray, X_init: np.ndarray, n_iter: int = 12) -> np.ndarray:
    """Weighted SMACOF majorization (Guttman transform), used as the
    refitting step inside the IRLS loop below."""
    X = X_init.copy()
    Wsym = W.copy()
    np.fill_diagonal(Wsym, 0.0)
    V = -Wsym.copy()
    np.fill_diagonal(V, -V.sum(axis=1))
    V_pinv = np.linalg.pinv(V)
    for _ in range(n_iter):
        diff = X[:, None, :] - X[None, :, :]
        d = np.linalg.norm(diff, axis=2)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(d > 1e-9, Wsym * D / d, 0.0)
        B = -ratio
        np.fill_diagonal(B, -B.sum(axis=1))
        X = V_pinv @ B @ X
    return X


def _irls_weights(R: np.ndarray, delta: float, loss_fn: str) -> np.ndarray:
    """
    Sec. 9.5 upgrade: robust weight function, now selectable between
    Huber (down-weights large residuals proportionally, w -> 0 slowly)
    and Tukey's biweight (fully zeroes out residuals beyond the cutoff,
    a harder rejection). Tukey is the "harder-rejecting loss function"
    proposed in Sec. 9.5 as a stronger fix for Layer 2's leverage-effect
    misattribution than Huber weighting alone.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        if loss_fn == "huber":
            W = np.where(R <= delta, 1.0, delta / np.maximum(R, 1e-9))
        elif loss_fn == "tukey":
            u = np.clip(R / delta, 0.0, 1.0)
            W = np.where(R <= delta, (1.0 - u ** 2) ** 2, 0.0)
        else:
            raise ValueError(f"unknown loss_fn: {loss_fn}")
    np.fill_diagonal(W, 0.0)
    return W


def robust_mds_2d(D: np.ndarray, huber_delta: float = 0.3,
                   n_irls: int = 3, n_smacof: int = 12, loss_fn: str = "huber",
                   prior_weights: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """
    Robust (IRLS-reweighted) counterpart to classical_mds_2d, per the
    paper's Sec. 6.2 "robust reconstruction" design: after an initial
    plain-MDS fit, edges with large residual are down-weighted (Huber or
    Tukey, see _irls_weights), the embedding is refit under those weights
    (weighted SMACOF majorization), and this repeats for a few outer IRLS
    iterations. This is what keeps a single falsified edge from dragging
    the whole embedding off course (the "leverage effect", Sec. 9.2).

    `prior_weights`, if given, is an additional multiplicative weight
    prior applied every iteration -- the Sec. 9.5 upgrade for fusing an
    independent physical-layer NLOS quality signal (see ranging.py) into
    Layer 2 directly, letting it down-weight an edge already suspected of
    a benign, non-malicious anomaly BEFORE checking geometric consistency
    at all (Sec. 9.2's "no distinction between malicious and benign
    inconsistency" limitation).

    Returns (positions, final_weights).
    """
    P = classical_mds_2d(D)
    n = D.shape[0]
    W = np.ones((n, n))
    for _ in range(n_irls):
        diff = P[:, None, :] - P[None, :, :]
        dhat = np.linalg.norm(diff, axis=2)
        R = np.abs(D - dhat)
        W = _irls_weights(R, huber_delta, loss_fn)
        if prior_weights is not None:
            W = W * prior_weights
        P = _smacof_weighted(D, W, P, n_iter=n_smacof)
    return P, W


def leave_one_out_scores(D: np.ndarray) -> np.ndarray:
    """Delta_m per Algorithm 2 (Sec. 6.2): stress reduction from removing node m."""
    n = D.shape[0]
    P_full = classical_mds_2d(D)
    stress_full = _stress(D, P_full)
    deltas = np.zeros(n)
    for m in range(n):
        idx = [k for k in range(n) if k != m]
        D_sub = D[np.ix_(idx, idx)]
        if D_sub.shape[0] < 4:
            continue  # need >=4 nodes for a meaningful embedding (Sec. 6.2)
        P_sub = classical_mds_2d(D_sub)
        stress_sub = _stress(D_sub, P_sub)
        deltas[m] = stress_full - stress_sub
    return deltas


def robust_leave_one_out_scores(D: np.ndarray, loss_fn: str = "huber",
                                  prior_weights: np.ndarray | None = None,
                                  huber_delta: float = 0.3,
                                  score_loss_fn: str = "huber") -> np.ndarray:
    """
    Robust (IRLS-weighted) counterpart to leave_one_out_scores, using
    robust_mds_2d + weighted stress instead of plain classical_mds_2d +
    unweighted stress -- what the paper's Sec. 6.2 actually specifies.
    `loss_fn` and `prior_weights` are the Sec. 9.5 upgrades described in
    robust_mds_2d's docstring.

    `loss_fn` (used to FIT the embedding) and `score_loss_fn` (used to
    SCORE it afterward) are deliberately separate parameters. A harder-
    rejecting loss like Tukey is genuinely useful for fitting: it keeps a
    falsified edge from dragging the recovered geometry off course. But
    reusing that SAME hard-zeroed weight matrix to compute the leave-one-
    out stress is self-defeating -- once an edge's weight is exactly zero
    in both the full and the leave-one-out fit, removing that node barely
    changes the (already edge-excluding) stress, so the very delta score
    meant to flag the attacker collapses toward zero. Scoring always uses
    a softer, non-zeroing weight (Huber by default) computed fresh from
    each fit's own final residuals, regardless of which loss_fn produced
    the positions -- so hard rejection can still protect the geometry
    without erasing the evidence.
    """
    n = D.shape[0]

    def _score_weights(P: np.ndarray, D_local: np.ndarray,
                        prior_local: np.ndarray | None) -> np.ndarray:
        diff = P[:, None, :] - P[None, :, :]
        dhat = np.linalg.norm(diff, axis=2)
        R = np.abs(D_local - dhat)
        W = _irls_weights(R, huber_delta, score_loss_fn)
        if prior_local is not None:
            W = W * prior_local
        return W

    P_full, _ = robust_mds_2d(D, loss_fn=loss_fn, prior_weights=prior_weights)
    W_score_full = _score_weights(P_full, D, prior_weights)
    stress_full = _weighted_stress(D, P_full, W_score_full)
    deltas = np.zeros(n)
    for m in range(n):
        idx = [k for k in range(n) if k != m]
        D_sub = D[np.ix_(idx, idx)]
        if D_sub.shape[0] < 4:
            continue
        prior_sub = prior_weights[np.ix_(idx, idx)] if prior_weights is not None else None
        P_sub, _ = robust_mds_2d(D_sub, loss_fn=loss_fn, prior_weights=prior_sub)
        W_score_sub = _score_weights(P_sub, D_sub, prior_sub)
        stress_sub = _weighted_stress(D_sub, P_sub, W_score_sub)
        deltas[m] = stress_full - stress_sub
    return deltas


class TemporalDeltaTracker:
    """
    Sec. 9.5 upgrade: an exponentially-weighted moving average of Layer
    2's per-node delta scores over cycles, per observer. Layer 2 is
    designed to be memoryless BY DEFAULT (Sec. 9.2/9.4's discussion of why
    that is actually a strength against temporally-shaped attacks) --
    this tracker is an OPTIONAL additional signal, not a replacement,
    specifically to also give Layer 2 a chance at a bias whose
    instantaneous magnitude never quite crosses the per-cycle threshold
    but is sustained over many cycles (Sec. 9.2's "bias within the local
    noise floor" limitation). Smoothing is applied per (observer,
    candidate-node) pair independently.
    """

    def __init__(self, alpha: float = 0.05):
        self.alpha = alpha
        self._ewma: dict[int, float] = {}

    def update(self, deltas: dict[int, float]) -> dict[int, float]:
        for node, val in deltas.items():
            prev = self._ewma.get(node, val)
            self._ewma[node] = (1 - self.alpha) * prev + self.alpha * val
        return dict(self._ewma)


# ----------------------------------------------------------------------
# Layer 3: dual-computation cross-check (Sec. 6.3), upgraded per Sec. 9.5
# ----------------------------------------------------------------------
def layer3_check(reported: float, recomputed: float, delta: float = 0.05) -> bool:
    """|d_A - d_B| > delta => flag the responder as the attacker for this exchange."""
    return abs(reported - recomputed) > delta


class AdaptiveLayer3Gate:
    """
    Sec. 9.5 upgrade: per-link adaptive tolerance for Layer 3's comparison,
    replacing a single fixed global `delta`. Maintains a rolling estimate
    of this specific link's typical two-party agreement noise and sets
    the tolerance from it, tightening automatically where the link's own
    hardware/geometry supports a tighter bound and loosening only where
    actual quantization noise on that link justifies it
    (Sec. 9.3's "tolerance calibration" limitation).
    """

    def __init__(self, margin_multiplier: float = 10.0, window: int = 30, floor: float = 0.02):
        self.margin_multiplier = margin_multiplier
        self.floor = floor
        self._window: collections.deque = collections.deque(maxlen=window)

    def check(self, reported: float, recomputed: float) -> bool:
        discrepancy = abs(reported - recomputed)
        if len(self._window) < self._window.maxlen:
            delta = self.floor * 2  # conservative default until history builds up
        else:
            delta = max(self.floor, self.margin_multiplier * float(np.median(self._window)))
        flagged = discrepancy > delta
        # Only feed "normal" discrepancies back into the noise estimate,
        # so a real, sustained attack does not inflate its own tolerance.
        if not flagged:
            self._window.append(discrepancy)
        return flagged


def third_witness_check(reported: float, witness_estimate: float, tolerance: float) -> bool:
    """
    Sec. 9.5 upgrade against SELF-CONSISTENT fabrication (Sec. 9.3's
    hardest Layer 3 limitation): the two-party cross-check can be
    defeated by an attacker who fabricates the raw timestamp components
    and the final result together, consistently. This closes that gap
    with a THIRD, independent witness: an overhearing drone's own coarse,
    physical-layer estimate of the same exchange (e.g. an RSS-based
    distance estimate) that neither of the two exchanging parties
    controls, in the spirit of distance-bounding protocols that rely on
    an independently-verifiable physical constraint. See ranging.py for
    how the witness estimate itself is simulated.
    """
    return abs(reported - witness_estimate) > tolerance


class WitnessResidualGate:
    """
    Paper Sec. 6.3.1 / Algorithm 3: sequential (CUSUM-style) accumulator
    over the WITNESS RESIDUAL |d_A - d_witness|, closing the specific gap
    the instantaneous third_witness_check() above leaves open: a
    falsification paced slowly enough to stay within `tolerance` on any
    single exchange (e.g. ranging.py's "fictitious_point" profile,
    drifting q away from A's true position by a small amount per cycle)
    still leaves A's own SELF-reported numbers smooth -- which is exactly
    what defeats Layer 2 (Sec. 6.2) -- but it does NOT leave the gap
    between A's claim and an INDEPENDENT PHYSICAL estimate smooth in the
    same way, since that gap is not something A controls at all. A small
    residual sustained over many cycles therefore crosses `h_w` in
    exactly the way a small but sustained standardized innovation crosses
    Layer 1's `h` (see PerLinkGate above) -- this class is deliberately
    structured as a one-sided version of that same accumulator.

    This is a genuinely new, physically-grounded evidence source, not a
    tuning variant of anything already in this file: it is the one
    mitigation in this codebase that does not rely on checking A's own
    reports for internal consistency (which the fictitious-point
    construction is specifically designed to survive).
    """

    def __init__(self, k_w: float = 0.15, h_w: float = 3.0):
        self.k_w = k_w
        self.h_w = h_w
        self.C_w = 0.0
        self.flag = False

    def update(self, residual: float) -> None:
        self.C_w = max(0.0, self.C_w + residual - self.k_w)
        self.flag = self.C_w > self.h_w

    @property
    def level(self) -> float:
        """Continuous "how close to alarm" ratio, matching PerLinkGate's
        `level` property so the two can be combined/compared the same way
        if a future co-occurrence-style term wants both."""
        return self.C_w / self.h_w


def kinematic_plausibility_flag(delta_reported: float, dt: float,
                                 max_relative_speed: float, slack: float = 0.0) -> bool:
    """
    Sec. 6.3.1 kinematic fallback, used when no witness sample is
    available this cycle (witness availability is inherently connectivity-
    dependent -- see WitnessResidualGate's docstring and Sec. 7.2). Flags
    an implausible one-cycle CHANGE in the reported range against a
    simple ballistic bound derived from a known physical limit on
    relative closing/opening speed (e.g. the swarm's own commanded
    acceleration limits), independent of anything either exchanging party
    reports -- so, unlike the two-party check, it cannot be defeated by
    an attacker fabricating consistent raw components.

    Deliberately coarse, and explicitly NOT a claim of full attribution
    power on its own (see the paper's Sec. 6.3.1 caveat): a sufficiently
    patient attacker paced within `max_relative_speed * dt + slack` on
    every single cycle is not caught by this check alone. It costs
    nothing (no connectivity, no extra broadcast) and raises the
    attacker's required patience specifically in the sparse-connectivity
    regime where the witness mechanism above is least available.
    """
    return abs(delta_reported) > max_relative_speed * dt + slack


# ----------------------------------------------------------------------
# Sec. 6.4: local per-neighbor evidence combination, upgraded per Sec. 9.5
# ----------------------------------------------------------------------
class EvidenceTracker:
    """
    Maintains, for a single observing drone, a running evidence score
    E_i(j) per neighbor j, combining Layer 1/2/3 signals per the weighted
    sum in Sec. 6.4 (lambda_3 >> lambda_2 >> lambda_1), UPGRADED per
    Sec. 9.5 with two additional terms:

    1. Super-additive co-occurrence bonus (kappa term): when Layer 1's
       continuous "level" (PerLinkGate.level) and Layer 2's delta are
       SIMULTANEOUSLY elevated on the same link in the same cycle, even
       if neither alone has crossed its own threshold, this adds a bonus
       proportional to their PRODUCT -- disproportionately larger than
       either term's independent additive contribution. This directly
       targets Sec. 9.4's "worst-case conjunction" pattern: an attacker
       who keeps each individual layer's signal just under its own
       threshold has a much harder time keeping the PRODUCT of two
       simultaneously-elevated (but individually sub-threshold) signals
       negligible as well.
    2. Swarm-wide aggregate term (lambda_agg): each call also accepts the
       observer's own average Layer 1 level across ALL of its links this
       cycle. A systemic, small-bias-on-every-link attack (Sec. 9.4's
       "broad-but-shallow falsification") may never cross any single
       link's threshold, but can still elevate the AVERAGE level across
       an observer's whole neighborhood in a way a purely per-link rule
       cannot see.
    """

    def __init__(self, n_drones: int, lambda1: float = 0.4, lambda2: float = 0.05,
                 lambda3: float = 6.0, lambda3_witness: float = 2.0,
                 lambda3_witness_residual: float = 3.0,
                 theta: float = 3.0, sustain_cycles: int = 2,
                 kappa_cooccurrence: float = 2.0, lambda_agg: float = 0.5,
                 agg_baseline_multiplier: float = 1.5,
                 cooc_level_floor: float = 0.4, delta_cap: float = 0.5,
                 agg_mode: str = "paper"):
        assert agg_mode in ("paper", "attributed")
        self.agg_mode = agg_mode
        self._agg_excess = 0.0
        self._agg_share: dict[int, float] = {}
        self.n = n_drones
        self.lambda1 = lambda1
        self.lambda2 = lambda2
        self.lambda3 = lambda3
        self.lambda3_witness = lambda3_witness
        # Sec. 6.3.1/6.4 upgrade: the sequential witness-residual
        # accumulator's flag (WitnessResidualGate above) is given its own
        # weight rather than sharing lambda3_witness, since it is a
        # persistent, physically-grounded signal (immune to the
        # fictitious-point construction's self-consistency loophole,
        # Sec. 3.1) rather than a single-exchange flag. Paper Sec. 6.4:
        # "we treat its appropriate magnitude relative to lambda3 as a
        # calibration question to be resolved empirically... plausibly
        # warrants a weight closer to lambda3 than to lambda2." Set here
        # between lambda3_witness (2.0) and lambda3 (6.0) as a reasonable
        # starting point, NOT a calibrated value -- see EVALUATION.md /
        # the paper's Sec. 8.7 for the pending calibration ablation.
        self.lambda3_witness_residual = lambda3_witness_residual
        self.theta = theta
        self.sustain_cycles = sustain_cycles
        self.kappa_cooccurrence = kappa_cooccurrence
        self.lambda_agg = lambda_agg
        self.agg_baseline_multiplier = agg_baseline_multiplier
        # Post-hoc calibration fix (see accumulate()'s docstring for the full
        # story): cooc_level_floor gates the co-occurrence bonus so it only
        # engages once Layer 1's level is actually "elevated" rather than
        # firing on any nonzero product, and delta_cap bounds any single
        # cycle's Layer-2 delta contribution (both the plain additive term
        # and the co-occurrence bonus) so one anomalous geometric-fit
        # residual can't inject several cycles' worth of evidence at once.
        self.cooc_level_floor = cooc_level_floor
        self.delta_cap = delta_cap
        self.E = np.zeros(n_drones)
        self._above_streak = np.zeros(n_drones, dtype=int)
        self.declared_compromised: set[int] = set()
        self._swarm_level_history: collections.deque = collections.deque(maxlen=60)

    def begin_cycle(self, swarm_avg_level: float, link_levels: dict[int, float]) -> None:
        """ranging-stack cross-check, Stage A (fix B3), agg_mode="attributed" only.
        Called ONCE per cycle per observer, before accumulate() for each
        subject. Advances the aggregate term's baseline window by one cycle
        (the paper snapshot advanced it once per subject) and splits the
        excess of this observer's average Layer-1 level over its baseline
        across its links in proportion to max(level_ij - median_k level_ik, 0),
        so the term names the links that raised the average instead of
        adding the same amount to every neighbour."""
        self._agg_excess = 0.0
        self._agg_share = {}
        self._swarm_level_history.append(swarm_avg_level)
        if len(self._swarm_level_history) < self._swarm_level_history.maxlen:
            return
        baseline = self.agg_baseline_multiplier * float(np.median(self._swarm_level_history))
        excess = max(0.0, swarm_avg_level - baseline)
        if excess <= 0.0 or not link_levels:
            return
        med = float(np.median(list(link_levels.values())))
        above = {j: max(0.0, lv - med) for j, lv in link_levels.items()}
        total = sum(above.values())
        if total <= 0.0:
            return
        self._agg_excess = excess
        self._agg_share = {j: a / total for j, a in above.items() if a > 0.0}

    def accumulate(self, j: int, layer1_alarm: bool, delta_j: float, layer3_flag: bool,
                   layer1_level: float = 0.0, swarm_avg_level: float | None = None,
                   layer3_witness_flag: bool = False,
                   layer3_witness_residual_flag: bool = False) -> None:
        """
        `layer3_flag` is the original two-party cross-check (Sec. 6.3):
        near-instant and unambiguous by design, weighted `lambda3`.
        `layer3_witness_flag` (Sec. 9.5) is the SEPARATE third-witness
        signal against self-consistent fabrication -- given its own,
        smaller weight `lambda3_witness` rather than sharing `lambda3`,
        since the witness estimate itself is coarser and noisier (larger
        measurement noise, see ranging.py) than the fine-grained two-
        party comparison. Sharing a single large weight across BOTH paths
        was found, empirically, to make the combined system's false-
        positive rate driven almost entirely by whichever single check
        has the (individually rare, but nonzero) higher false-alarm rate
        -- since either one alone was sufficient to cross theta in one
        event, and both are checked on every one of the attacker's many
        exchanges over a full run, giving many independent chances for a
        rare event to occur at least once.

        CALIBRATION FIX (post-upgrade false-positive investigation): the
        co-occurrence bonus as originally specified, `kappa_cooccurrence *
        layer1_level * max(delta_j, 0.0)`, has two compounding problems,
        found by instrumenting E's term-by-term composition at the moment
        each false-positive crossing actually happened:

        1. No floor on `layer1_level`. The bonus fired on ANY positive
           product, including layer1_level ~ 0.05-0.1 -- pure ambient
           noise on a perfectly honest link, nowhere near "elevated." The
           docstring's own intent ("SIMULTANEOUSLY elevated," Sec. 9.4's
           worst-case-conjunction pattern) implies both signals should be
           meaningfully close to their own alarm thresholds, not merely
           nonzero. Worse, kappa_cooccurrence=2.0 versus lambda2=0.05 means
           the bonus's per-unit-delta weight is 40x the plain additive
           Layer-2 term's -- so even a small, noise-level `layer1_level`
           made the bonus dominate over the term it was meant to
           supplement. Measured on honest (non-attacker) subject links
           with all upgrades on: the co-occurrence bonus was the single
           largest contributor to 40-90% of individual false-positive
           events, exceeding lambda1+lambda2+lambda3 combined -- for a
           term explicitly meant to be a secondary "bonus." Since E never
           decays, this small-but-nonzero per-cycle bias just accumulates
           toward theta given enough cycles, on any link.
        2. Unbounded `delta_j`. Layer 2's leave-one-out score is not scale-
           normalized, and (independent of any attack) occasionally spikes
           to values comparable to the true attacker's own signal -- most
           visibly with the Tukey loss upgrade (Sec. 9.5): its hard
           (zero/nonzero) edge rejection can converge to a different local
           optimum between the full-graph fit and an (n-1)-node leave-one-
           out subset fit, especially on the small local matrices this
           partial-connectivity model produces, producing a large one-off
           weighted-stress mismatch with nothing to do with the real
           attacker. A single such spike, multiplied through the
           co-occurrence bonus, can inject several cycles' worth of
           evidence in one shot -- exactly the kind of one-cycle outlier
           the rest of this file (CUSUM accumulators, `sustain_cycles`)
           is deliberately built to be robust against.

        Fix: `cooc_level_floor` subtracts a floor from `layer1_level`
        before the product (so the bonus is zero until Layer 1 is
        genuinely elevated, not just noisy), and `delta_cap` bounds
        `delta_j` for BOTH the plain additive term and the bonus (so no
        single cycle's Layer-2 score, however it was produced, can
        dominate the accumulation). Tuned against the fast CYCLES=250
        harness across the full all-upgrades configuration: this
        eliminates effectively all of the co-occurrence-attributable
        false-positive excess (confirmed by comparing against
        kappa_cooccurrence=0) while leaving true-attacker detection
        unchanged, and is stable across a wide neighborhood of both
        parameters (not a knife-edge fit to one seed).
        """
        if j in self.declared_compromised:
            return  # already declared; no need to keep piling up evidence

        delta_j_capped = min(max(delta_j, 0.0), self.delta_cap)
        gated_level = max(layer1_level - self.cooc_level_floor, 0.0)
        cooccurrence_bonus = self.kappa_cooccurrence * gated_level * delta_j_capped

        agg_term = 0.0
        if self.agg_mode == "attributed":
            agg_term = self._agg_excess * self._agg_share.get(j, 0.0)
        elif swarm_avg_level is not None:
            self._swarm_level_history.append(swarm_avg_level)
            if len(self._swarm_level_history) == self._swarm_level_history.maxlen:
                baseline = self.agg_baseline_multiplier * float(np.median(self._swarm_level_history))
                agg_term = max(0.0, swarm_avg_level - baseline)

        self.E[j] += (self.lambda1 * float(layer1_alarm)
                      + self.lambda2 * delta_j_capped
                      + self.lambda3 * float(layer3_flag)
                      + self.lambda3_witness * float(layer3_witness_flag)
                      + self.lambda3_witness_residual * float(layer3_witness_residual_flag)
                      + cooccurrence_bonus
                      + self.lambda_agg * agg_term)
        if self.E[j] > self.theta:
            self._above_streak[j] += 1
        else:
            self._above_streak[j] = 0
        if self._above_streak[j] >= self.sustain_cycles:
            self.declared_compromised.add(j)
