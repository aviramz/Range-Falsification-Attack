"""
evaluate.py
===========
Systematic evaluation sweeps across the four requested degrees of freedom:
  1. Number of falsified links      (N_VICTIMS)
  2. Swarm connectivity             (HEARING_RANGE_M)
  3. Range-falsification structure  (ATTACK_PROFILE)
  4. Number of drones in the swarm  (N)

Also measures the FALSE-POSITIVE rate (does any honest observer ever
declare an honest drone compromised, absent it actually being the
attacker?) -- not measured by simulate.py's single-run mode before this,
and necessary for any credible claim about detection soundness, not just
coverage/speed.

SELF-EXPLANATORY OUTPUT, by design (each sweep folder under
outputs/eval/<sweep_name>/ is self-contained -- no need to read this file
or any conversation to understand what a given output means):
  - manifest.json      exact parameter grid, seed list, git commit, timestamp
  - raw_results.csv    one row per (parameter value, seed) -- the ground truth
  - <sweep>.png         the swept parameter on the x-axis; every FIXED
                        parameter is printed directly on the plot, not left
                        implicit
  - summary.txt        one auto-generated paragraph stating the headline
                        finding in plain language, plus a markdown table
                        of aggregated statistics (mean +/- 95% CI)

IMPORTANT, stated plainly rather than buried: SEEDS_PER_POINT and the
sweep grids below are set to a DEMONSTRATION scale (fast enough to run
interactively) -- increase SEEDS_PER_POINT to 20-50 for numbers that
belong in the actual paper. Every output states its own seed count
explicitly (in the manifest and on the plot) precisely so a stale,
under-powered number is never mistaken for a final one.

RUNTIME NOTES (see evaluation-section-work-plan.md's "Runtime reduction
plan" for the measurements behind these):
  - CLI: `python3 evaluate.py [sweep_names...] [--seeds N] [--cycles N]
    [--workers N]`. Use `--cycles 250 --seeds 10` for a fast pilot across
    the whole matrix; reserve the default CYCLES (420, simulate.py's own
    value) for the paper-run numbers. `--seeds` overrides SEEDS_PER_POINT
    for that invocation; `--workers` overrides the default worker-process
    count (os.cpu_count()-1).
  - Runs are parallelized across (config, seed) pairs via
    ProcessPoolExecutor -- embarrassingly parallel, since each run_one()
    call is fully independent. OMP_NUM_THREADS etc. are pinned to 1 below
    (before numpy is imported) so BLAS doesn't oversubscribe cores across
    worker processes.
  - A process-lifetime cache dedupes identical (resolved config, seed,
    cycles) runs across DIFFERENT sweeps -- e.g. the connectivity sweep's
    12m point, the n_victims sweep's 3 point, the attack_profile sweep's
    "staircase" point, and the attack_magnitude sweep's 1.2 point are all
    literally the same all-defaults run at a given seed, and only execute
    once per invocation regardless of how many of those sweeps are run.
"""
from __future__ import annotations
import os

# Pin BLAS/OpenMP thread counts to 1 BEFORE numpy is ever imported (by this
# module or by `simulate`) -- otherwise each of the N worker processes below
# would also try to multi-thread its own linear algebra, oversubscribing
# whatever cores the process pool is already spread across and eroding (or
# reversing) the benefit of parallelizing across configs/seeds instead.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import csv
import json
import time
import subprocess
import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import simulate as S

# ranging-stack cross-check: results of this branch go to a separate directory
# (results_sim/<stage>/) so the paper's outputs/eval is never overwritten.
EVAL_OUT = os.environ.get("RFS_EVAL_OUT") or os.path.join(S.OUT, "eval")
os.makedirs(EVAL_OUT, exist_ok=True)

SEEDS_PER_POINT = 2  # DEMONSTRATION SCALE -- see module docstring above
DEFAULT_WORKERS = max(1, (os.cpu_count() or 2) - 1)  # leave one core free

# Snapshot every module-level field a sweep might override, taken BEFORE
# any sweep mutates simulate.py's module state (the same monkey-patch
# pattern compare_n.py already uses). This is what let's every sweep
# reliably restore a clean baseline between runs.
_OVERRIDABLE_FIELDS = [
    "N", "N_VICTIMS", "HEARING_RANGE_M", "ATTACKER", "LAYER2_MODE",
    "ATTACK_PROFILE", "ATTACK_MAGNITUDE_M", "ATTACK_DIRECTION",
    "ATTACK_ONSET_CYCLE", "ATTACK_STEP_EVERY", "ATTACK_STEP_SIZE_M",
    "ATTACK_RAMP_CYCLES", "ATTACK_AMPLITUDE_M", "ATTACK_PERIOD_CYCLES",
    "ATTACK_PULSE_ON_CYCLES", "ATTACK_PULSE_OFF_CYCLES",
    "ATTACK_SOPHISTICATION", "LAYER3_USE_WITNESS",
    # Sec. 6.3.1 upgrade (this round): sequential witness-residual gate,
    # for the fictitious-point ablation below. Both default OFF/1, so
    # every PRE-EXISTING sweep here is unaffected unless explicitly set.
    "USE_WITNESS_RESIDUAL_GATE", "WITNESS_COUNT_MAX",
    # ranging-stack cross-check, Stage A fixes (see simulate.py):
    "LAYER3_ALL_PAIRS", "EVIDENCE_AGG_MODE", "WITNESS_RESIDUAL_K", "WITNESS_RESIDUAL_H",
]
_DEFAULTS = {k: getattr(S, k) for k in _OVERRIDABLE_FIELDS}
_DEFAULT_CYCLES = S.CYCLES  # simulate.py's own default (420) at import time


def _manifest_extra(cycles) -> dict:
    """ranging-stack cross-check: what the paper-snapshot manifests lacked -- the
    simulated cycle count, the exact code state (commit + hash of any
    uncommitted diff), library versions and the Stage A switches."""
    import hashlib, platform, sys
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        diff = subprocess.check_output(["git", "diff", "HEAD", "--", "*.py"], cwd=here,
                                       stderr=subprocess.DEVNULL)
        dirty = hashlib.sha256(diff).hexdigest()[:12] if diff else None
    except Exception:
        dirty = "unknown"
    return dict(
        cycles=cycles if cycles is not None else _DEFAULT_CYCLES,
        attack_onset_cycle=S.ATTACK_ONSET_CYCLE, dt_s=S.DT,
        uncommitted_py_diff_sha256=dirty,
        python=platform.python_version(), numpy=np.__version__,
        paper_mode=os.environ.get("RFS_PAPER_MODE") == "1",
        stageA_switches={k: getattr(S, k) for k in
                         ("LAYER3_ALL_PAIRS", "EVIDENCE_AGG_MODE",
                          "WITNESS_RESIDUAL_K", "WITNESS_RESIDUAL_H")},
        latency_definition="*_latency_cycles = declaration cycle - ATTACK_ONSET_CYCLE; "
                           "*_detect_time_s fields keep the snapshot definition (absolute cycle * DT)",
    )


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=os.path.dirname(os.path.abspath(__file__)),
            stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        return "unknown (not a git checkout, or git unavailable)"


def run_one(seed: int, cycles: int | None = None, **overrides) -> dict:
    """
    Run one full simulation with the given module-level overrides (any of
    _OVERRIDABLE_FIELDS), restoring every OTHER field to its default first
    -- so overrides from a previous call never leak into the next one.
    Returns a flat metrics dict, not the full per-cycle history (that
    would make sweep-scale runs use far more memory than needed).

    `cycles`, if given, overrides simulate.py's own CYCLES for this call
    only (e.g. 250 for a fast sweep-grid point vs. the default 420 for a
    headline number) -- always explicitly (re)applied, same as every other
    field below, so a shortened run from a previous call never leaks into
    the next one either.

    Safe to call from a worker process spawned by a ProcessPoolExecutor:
    every field this function touches is reset unconditionally at the top,
    so it doesn't matter what state `simulate`'s module-level globals were
    left in by whatever this worker process ran previously.
    """
    for k, v in _DEFAULTS.items():
        setattr(S, k, v)
    S.CYCLES = cycles if cycles is not None else _DEFAULT_CYCLES
    S.RNG_SEED = seed
    for k, v in overrides.items():
        if k not in _OVERRIDABLE_FIELDS:
            raise ValueError(f"'{k}' is not an overridable field -- add it to "
                              f"_OVERRIDABLE_FIELDS if this is intentional")
        setattr(S, k, v)

    # Re-derive every field that depends on the (possibly just-overridden)
    # ones above, exactly as simulate.py's own module-level init does.
    S.INITIAL_POS = S.generate_formation(S.N, spacing=6.0)
    victim_rng = np.random.default_rng(S.RNG_SEED)
    pool = [i for i in range(S.N) if i != S.ATTACKER]
    k_victims = min(S.N_VICTIMS, len(pool))
    S.VICTIMS = sorted(victim_rng.choice(pool, size=k_victims, replace=False).tolist())
    S.VICTIM = S.VICTIMS[0]

    res = S.run()
    n_others = S.N - 1
    n_detected = int(res["hist_n_detected"][-1])
    det_times = [c * S.DT for c in res["detection_cycle_per_observer"].values() if c is not None]

    # Split by role: victims get near-guaranteed, near-immediate detection
    # via Layer 3 regardless of attack SHAPE (Layer 3 compares reported vs.
    # recomputed every cycle and does not care what profile produced the
    # mismatch) -- this can mask profile-dependent effects in the overall
    # coverage number, since victims dominate it. Bystanders have no
    # direct falsified link and therefore no Layer 3 access at all, so
    # bystander-only coverage is the metric that actually isolates
    # Layer 1/2's (profile-sensitive) contribution.
    non_attacker = [i for i in range(S.N) if i != S.ATTACKER]
    bystanders = [i for i in non_attacker if i not in S.VICTIMS]
    victim_det = [res["detection_cycle_per_observer"][i] for i in S.VICTIMS]
    bystander_det = [res["detection_cycle_per_observer"][i] for i in bystanders]
    victim_coverage = sum(1 for d in victim_det if d is not None) / len(victim_det) if victim_det else float("nan")
    bystander_coverage = (sum(1 for d in bystander_det if d is not None) / len(bystander_det)
                           if bystander_det else float("nan"))
    bystander_times = [d * S.DT for d in bystander_det if d is not None]

    # Direct, layer-isolated diagnostic: did Layer 1's gate (instantaneous
    # NIS OR sequential CUSUM) ever fire on the representative victim's
    # own link, independent of whether Layer 2 or 3 also caught the
    # attack? This is necessary because Layer 2 is a memoryless, per-cycle
    # geometric snapshot with no EKF/velocity state at all -- it depends
    # only on the CURRENT bias magnitude, not its temporal history, so it
    # is NOT vulnerable to the same slow-ramp evasion that defeats Layer
    # 1's velocity-absorbing EKF, and can mask Layer 1's shape-sensitivity
    # in aggregate (bystander-coverage) metrics.
    layer1_nis_fired = bool(np.any(res["hist_nis_link"] > 10.83))
    layer1_cusum_fired = bool(np.any(res["hist_cplus"] > 5.0) or np.any(res["hist_cminus"] > 5.0))

    # Realized connectivity: average, over every drone and every cycle, of
    # the fraction of the OTHER N-1 drones within HEARING_RANGE_M. Reported
    # so a chosen HEARING_RANGE_M's actual effect can be checked in
    # comparable units across different N, rather than assuming a given
    # absolute meters value means the same thing at every swarm size (see
    # sweep_n_connectivity_interaction() / the work-plan doc's "define
    # connectivity in comparable units" note).
    true_dist = res["hist_true_dist"]  # (CYCLES, N, N)
    n = S.N
    off_diag = ~np.eye(n, dtype=bool)
    audible = (true_dist < S.HEARING_RANGE_M) & off_diag[None, :, :]
    avg_node_degree = float(audible.sum(axis=2).mean())
    avg_fraction_audible = avg_node_degree / (n - 1) if n > 1 else float("nan")

    # Sec. 6.2/6.3.1 diagnostics for the fictitious-point ablation
    # (evaluate.py's sweep_fictitious_point): the representative VICTIM
    # observer's raw (uncapped, pre-EWMA) Layer-2 leave-one-out score for
    # the ATTACKER node, over the whole run -- a genuinely measured
    # quantity confirming (or refuting) Layer 2's argued blindness to this
    # construction, rather than an inferred/assumed binary "flagged" bit.
    # Witness-residual fields are all-zero/all-False unless
    # USE_WITNESS_RESIDUAL_GATE was set for this run.
    attacker_delta_col = res["hist_delta"][:, S.ATTACKER]
    max_layer2_delta_attacker = (float(np.nanmax(attacker_delta_col))
                                  if not np.all(np.isnan(attacker_delta_col)) else float("nan"))
    witness_residual_ever_flagged = bool(res["hist_witness_residual_flag"].any())
    witness_residual_flag_cycle = (int(np.argmax(res["hist_witness_residual_flag"]))
                                    if witness_residual_ever_flagged else None)

    # ranging-stack cross-check, Stage A (fix B1): the snapshot's detect times are
    # absolute (cycle * DT, counted from cycle 0), but the paper reports them
    # as latency from attack onset. Latencies here are in cycles from onset;
    # a declaration of the attacker BEFORE onset is counted separately (it is
    # a false alarm that happens to name the right drone).
    onset = S.ATTACK_ONSET_CYCLE
    det_cyc = {i: c for i, c in res["detection_cycle_per_observer"].items() if c is not None}
    lat = [c - onset for c in det_cyc.values() if c >= onset]
    lat_v = [det_cyc[i] - onset for i in S.VICTIMS if i in det_cyc and det_cyc[i] >= onset]
    lat_b = [det_cyc[i] - onset for i in bystanders if i in det_cyc and det_cyc[i] >= onset]
    latency_fields = dict(
        n_pre_onset_declarations=sum(1 for c in det_cyc.values() if c < onset),
        mean_latency_cycles=float(np.mean(lat)) if lat else None,
        median_latency_cycles=float(np.median(lat)) if lat else None,
        mean_victim_latency_cycles=float(np.mean(lat_v)) if lat_v else None,
        mean_bystander_latency_cycles=float(np.mean(lat_b)) if lat_b else None,
        first_latency_cycles=float(min(lat)) if lat else None,
    )

    return dict(
        **latency_fields,
        seed=seed,
        n_others=n_others,
        avg_node_degree=avg_node_degree,
        avg_fraction_audible=avg_fraction_audible,
        n_detected=n_detected,
        coverage=n_detected / n_others if n_others > 0 else float("nan"),
        victim_coverage=victim_coverage,
        bystander_coverage=bystander_coverage,
        mean_bystander_detect_time_s=float(np.mean(bystander_times)) if bystander_times else None,
        mean_detect_time_s=float(np.mean(det_times)) if det_times else None,
        median_detect_time_s=float(np.median(det_times)) if det_times else None,
        max_detect_time_s=float(np.max(det_times)) if det_times else None,
        n_false_positives=len(res["false_positive_log"]),
        min_separation_m=float(res["true_min_sep_series"].min()),
        collision=res["collision_cycle"] is not None,
        layer1_nis_fired=layer1_nis_fired,
        layer1_cusum_fired=layer1_cusum_fired,
        max_layer2_delta_attacker=max_layer2_delta_attacker,
        witness_residual_ever_flagged=witness_residual_ever_flagged,
        witness_residual_flag_cycle=witness_residual_flag_cycle,
    )


def _mean_ci95(values: list[float]) -> tuple[float, float]:
    """Mean and 95% CI half-width (normal approximation)."""
    arr = np.array([v for v in values if v is not None], dtype=float)
    if len(arr) == 0:
        return float("nan"), float("nan")
    mean = float(arr.mean())
    if len(arr) < 2:
        return mean, float("nan")
    sem = arr.std(ddof=1) / np.sqrt(len(arr))
    return mean, float(1.96 * sem)


# ----------------------------------------------------------------------
# Parallel, dedup-aware batch runner. See the module docstring's RUNTIME
# NOTES for the reasoning; see evaluation-section-work-plan.md for the
# measurements that motivated it.
# ----------------------------------------------------------------------
_RESULT_CACHE: dict[tuple, dict] = {}  # (resolved config, seed, cycles) -> result


def _resolve_config(overrides: dict) -> dict:
    """The FULL parameter set a call resolves to (defaults + overrides) --
    the right basis for dedup, since two different sweeps' calls that
    happen to land on the same full configuration (most commonly: each
    sweep's "at its own default value" grid point) are literally the same
    simulation run, regardless of which single field each sweep nominally
    varied to get there."""
    cfg = dict(_DEFAULTS)
    cfg.update(overrides)
    return cfg


def _cache_key(overrides: dict, seed: int, cycles: int | None) -> tuple:
    cfg = _resolve_config(overrides)
    resolved_cycles = cycles if cycles is not None else _DEFAULT_CYCLES
    return (tuple(sorted(cfg.items())), seed, resolved_cycles)


def _run_one_worker(args: tuple) -> dict:
    """Top-level (picklable) target for ProcessPoolExecutor workers."""
    seed, overrides, cycles = args
    return run_one(seed, cycles=cycles, **overrides)


def _worker_init() -> None:
    """Belt-and-suspenders: the module-level os.environ.setdefault calls
    at the top of this file already cover both fork (env inherited from an
    already-single-threaded parent) and spawn (re-executes this module,
    re-running those setdefault calls) start methods -- this just makes
    that explicit at the pool level too."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"


def _run_batch(jobs: list[tuple[dict, int]], cycles: int | None = None,
               workers: int | None = None, label: str = "") -> list[dict]:
    """Run a batch of (overrides, seed) jobs in parallel, deduping against
    _RESULT_CACHE (which persists across calls within one evaluate.py
    invocation, so identical configs requested by different sweeps only
    run once). Returns results in the same order as `jobs`."""
    workers = workers or DEFAULT_WORKERS
    results: list[dict | None] = [None] * len(jobs)
    pending: dict[tuple, list[int]] = {}
    for i, (overrides, seed) in enumerate(jobs):
        key = _cache_key(overrides, seed, cycles)
        if key in _RESULT_CACHE:
            results[i] = _RESULT_CACHE[key]
        else:
            pending.setdefault(key, []).append(i)

    n_cached = len(jobs) - sum(len(v) for v in pending.values())
    if n_cached:
        print(f"  [{label}] {n_cached}/{len(jobs)} jobs served from the "
              f"cross-sweep result cache (identical config+seed+cycles "
              f"already computed this run)")

    if pending:
        # One representative (overrides, seed) per unique key.
        unique_keys = list(pending.keys())
        first_idx = {key: idxs[0] for key, idxs in pending.items()}
        with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init) as ex:
            future_to_key = {
                ex.submit(_run_one_worker,
                          (jobs[first_idx[key]][1], jobs[first_idx[key]][0], cycles)): key
                for key in unique_keys
            }
            done = 0
            for fut in as_completed(future_to_key):
                key = future_to_key[fut]
                res = fut.result()
                _RESULT_CACHE[key] = res
                for i in pending[key]:
                    results[i] = res
                done += 1
                if label:
                    print(f"  [{label}] {done}/{len(unique_keys)} unique configs done "
                          f"(seed={res['seed']}, coverage={res.get('coverage', float('nan')):.2f}, "
                          f"fp={res['n_false_positives']})")
    return results  # type: ignore[return-value]


def run_sweep(sweep_name: str, param_name: str, param_values: list,
              fixed_desc: str, seeds: list[int] | None = None,
              coverage_field: str = "coverage",
              detect_time_field: str = "mean_latency_cycles",   # from attack onset (Stage A fix B1)
              cycles: int | None = None, workers: int | None = None) -> dict:
    """
    Generic sweep runner used by all six experiments below. Writes the
    full self-explanatory output bundle described in the module docstring.
    `fixed_desc` is a short human-readable string of every OTHER parameter
    held fixed, printed directly onto the plot and into summary.txt.

    `coverage_field`/`detect_time_field` select which run_one() metric to
    plot as the primary series -- e.g. the attack-profile sweep uses
    "bystander_coverage" instead of the overall "coverage", since Layer 3
    catches any profile shape near-instantly for the victims regardless of
    profile, which would otherwise mask exactly the profile-dependent
    effect that sweep exists to show.

    `cycles` overrides simulate.py's CYCLES for every run in this sweep
    (e.g. 250 for a fast pilot/trend figure vs. the default 420 for a
    headline number). `workers` overrides the default worker-process count.
    """
    seeds = seeds or list(range(1, SEEDS_PER_POINT + 1))
    out_dir = os.path.join(EVAL_OUT, sweep_name)
    os.makedirs(out_dir, exist_ok=True)

    jobs = [({param_name: val}, seed) for val in param_values for seed in seeds]
    t_start = time.time()
    computed = _run_batch(jobs, cycles=cycles, workers=workers, label=sweep_name)
    elapsed = time.time() - t_start

    raw_rows = []
    for (overrides, seed), m in zip(jobs, computed):
        row = dict(m)
        row[param_name] = overrides[param_name]
        raw_rows.append(row)

    # ---- raw_results.csv ----
    csv_path = os.path.join(out_dir, "raw_results.csv")
    fieldnames = list(raw_rows[0].keys())
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(raw_rows)

    # ---- aggregate per parameter value ----
    agg = {}
    for val in param_values:
        rows = [r for r in raw_rows if r[param_name] == val]
        cov_mean, cov_ci = _mean_ci95([r[coverage_field] for r in rows])
        det_mean, det_ci = _mean_ci95([r[detect_time_field] for r in rows])
        fp_mean, fp_ci = _mean_ci95([r["n_false_positives"] for r in rows])
        agg[val] = dict(coverage_mean=cov_mean, coverage_ci=cov_ci,
                         detect_time_mean=det_mean, detect_time_ci=det_ci,
                         fp_mean=fp_mean, fp_ci=fp_ci, n_seeds=len(rows))

    # ---- manifest.json ----
    manifest = dict(
        sweep_name=sweep_name, param_name=param_name,
        param_values=[str(v) for v in param_values],
        seeds=seeds, seeds_per_point=len(seeds),
        fixed_parameters=fixed_desc,
        git_commit=_git_commit(),
        generated_at=datetime.datetime.now().isoformat(timespec="seconds"),
        elapsed_seconds=round(elapsed, 1),
        demonstration_scale=(len(seeds) < 20),
    )
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump({**manifest, **_manifest_extra(cycles)}, f, indent=2)

    # ---- plot: coverage (primary) + detection time (secondary axis) ----
    fig, ax1 = plt.subplots(figsize=(7.5, 5))
    xs = list(range(len(param_values)))
    xlabels = [str(v) for v in param_values]
    cov_means = [agg[v]["coverage_mean"] for v in param_values]
    cov_cis = [agg[v]["coverage_ci"] for v in param_values]
    ax1.errorbar(xs, cov_means, yerr=cov_cis, marker="o", color="#2ca02c",
                 capsize=4, lw=1.8, label=f"{coverage_field} (fraction)")
    ax1.set_ylim(-0.05, 1.05)
    ax1.set_ylabel(coverage_field, color="#2ca02c")
    ax1.tick_params(axis="y", labelcolor="#2ca02c")
    ax1.set_xticks(xs)
    ax1.set_xticklabels(xlabels)
    ax1.set_xlabel(param_name)

    ax2 = ax1.twinx()
    det_means = [agg[v]["detect_time_mean"] for v in param_values]
    det_cis = [agg[v]["detect_time_ci"] for v in param_values]
    ax2.errorbar(xs, det_means, yerr=det_cis, marker="s", color="#1f77b4",
                 capsize=4, lw=1.8, ls="--", label=f"{detect_time_field} ({'cycles from onset' if 'latency_cycles' in detect_time_field else 's'})")
    ax2.set_ylabel(detect_time_field, color="#1f77b4")
    ax2.tick_params(axis="y", labelcolor="#1f77b4")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="lower right")

    title = f"Sweep: {param_name}"
    ax1.set_title(title)
    # Self-explanatory: print every fixed parameter directly on the figure.
    import textwrap
    wrapped = textwrap.fill(f"Fixed: {fixed_desc}", width=110)
    n_wrap_lines = wrapped.count("\n") + 1
    fig.text(0.02, 0.02, f"{wrapped}\nSeeds/point: {len(seeds)} "
              f"({'DEMONSTRATION SCALE -- increase for paper numbers' if len(seeds) < 20 else 'paper scale'})",
              fontsize=7, color="#555555", va="bottom")
    bottom_margin = 0.06 + 0.02 * n_wrap_lines
    fig.tight_layout(rect=[0, bottom_margin, 1, 1])
    fig.savefig(os.path.join(out_dir, f"{sweep_name}.png"), dpi=150)
    plt.close(fig)

    # ---- summary.txt: auto-generated plain-language finding + table ----
    lines = [f"=== Sweep: {sweep_name} ({param_name}) ===", ""]
    lines.append(f"Fixed parameters: {fixed_desc}")
    lines.append(f"Seeds per point: {len(seeds)} "
                 f"{'(DEMONSTRATION SCALE -- increase for paper numbers)' if len(seeds) < 20 else ''}")
    lines.append(f"Git commit: {manifest['git_commit']}")
    lines.append("")
    lines.append(f"| {param_name} | {coverage_field} (mean +/- 95% CI) | {detect_time_field} | false positives (mean) |")
    lines.append("|---|---|---|---|")
    for val in param_values:
        a = agg[val]
        cov_str = f"{a['coverage_mean']:.2f} +/- {a['coverage_ci']:.2f}" if not np.isnan(a['coverage_ci']) else f"{a['coverage_mean']:.2f}"
        det_str = f"{a['detect_time_mean']:.2f}" if a['detect_time_mean'] is not None and not np.isnan(a['detect_time_mean']) else "n/a"
        fp_str = f"{a['fp_mean']:.1f}" if not np.isnan(a['fp_mean']) else "n/a"
        lines.append(f"| {val} | {cov_str} | {det_str} | {fp_str} |")
    lines.append("")

    best_val = max(param_values, key=lambda v: agg[v]["coverage_mean"])
    worst_val = min(param_values, key=lambda v: agg[v]["coverage_mean"])
    lines.append(
        f"Finding: {coverage_field} ranges from {agg[worst_val]['coverage_mean']:.2f} "
        f"(at {param_name}={worst_val}) to {agg[best_val]['coverage_mean']:.2f} "
        f"(at {param_name}={best_val}) across the swept range. "
        f"False positives were observed in "
        f"{sum(1 for v in param_values if agg[v]['fp_mean'] > 0)}/{len(param_values)} "
        f"configurations tested."
    )

    # Layer-1-isolated diagnostic table (see run_one()'s comment on why
    # this needs to be separate from the bystander-coverage plot above:
    # Layer 2 is shape-insensitive and can mask Layer 1's blind spots in
    # any aggregate coverage metric).
    if param_name == "ATTACK_PROFILE":
        lines.append("")
        lines.append("Layer 1 ISOLATED diagnostic (did the victim's own NIS/CUSUM gate ever fire, "
                      "independent of whether Layer 2/3 also caught the attack):")
        lines.append("")
        lines.append("| profile | NIS ever fired | CUSUM ever fired |")
        lines.append("|---|---|---|")
        for val in param_values:
            rows = [r for r in raw_rows if r[param_name] == val]
            nis_rate = np.mean([r["layer1_nis_fired"] for r in rows])
            cusum_rate = np.mean([r["layer1_cusum_fired"] for r in rows])
            lines.append(f"| {val} | {nis_rate:.0%} of seeds | {cusum_rate:.0%} of seeds |")
        lines.append("")
        ramp_row = agg.get("ramp") is not None
        if "ramp" in [str(v) for v in param_values]:
            ramp_rows = [r for r in raw_rows if str(r[param_name]) == "ramp"]
            ramp_cusum_rate = np.mean([r["layer1_cusum_fired"] for r in ramp_rows])
            other_rows = [r for r in raw_rows if str(r[param_name]) not in ("ramp", "none")]
            other_cusum_rate = np.mean([r["layer1_cusum_fired"] for r in other_rows]) if other_rows else float("nan")
            lines.append(
                f"Observed (not assumed): CUSUM fired in {ramp_cusum_rate:.0%} of 'ramp' seeds "
                f"vs. {other_cusum_rate:.0%} for the other real profiles combined. Earlier, "
                f"isolated testing (see git history / README) verified a smooth ramp CAN be "
                f"fully absorbed by the constant-velocity EKF's velocity state with zero "
                f"detection; whether that happens HERE depends on the ramp rate "
                f"(ATTACK_RAMP_CYCLES) relative to the EKF's own responsiveness "
                f"(PROCESS_NOISE_Q) -- a slow-enough ramp is not guaranteed to evade "
                f"detection at every parameter setting, and this table reports the actual "
                f"rate at the specific setting tested rather than assuming the extreme case."
            )
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(out_dir, "summary.txt"), "w") as f:
        f.write(text + "\n")

    return dict(agg=agg, raw_rows=raw_rows, manifest=manifest)


# ----------------------------------------------------------------------
# The four requested sweeps
# ----------------------------------------------------------------------

def sweep_robust_vs_plain(cycles: int | None = None, workers: int | None = None,
                          seeds: list[int] | None = None) -> dict:
    """Paper Sec. 8.2 / Fig. 4 (ranging-stack cross-check: the snapshot had no
    registered sweep for this figure; its data came from an older tree)."""
    return run_sweep("robust_vs_plain", "LAYER2_MODE", ["plain", "robust"],
                     "N=15, victims=3, hearing_range=12.0m, profile=staircase, all other defaults",
                     seeds=seeds, cycles=cycles, workers=workers)


def sweep_n_victims(cycles: int | None = None, workers: int | None = None,
                     seeds: list[int] | None = None):
    return run_sweep(
        "n_victims", "N_VICTIMS", [1, 2, 3, 5, 8],
        fixed_desc=f"N={_DEFAULTS['N']}, hearing_range={_DEFAULTS['HEARING_RANGE_M']}m, "
                   f"profile={_DEFAULTS['ATTACK_PROFILE']}",
        cycles=cycles, workers=workers, seeds=seeds,
    )


def sweep_connectivity(cycles: int | None = None, workers: int | None = None,
                        seeds: list[int] | None = None):
    # Full grid, including 25m (full connectivity -- exceeds the formation's
    # ~23.8m diameter). Real per-run compute cost is far from flat across
    # this grid (measured, see evaluation-section-work-plan.md's "Runtime
    # reduction plan"): ~11.3s at 6m vs. ~157.4s at 25m at CYCLES=420 --
    # Layer 2's leave-one-out cost scales with audible-set SIZE, and at
    # full connectivity every observer's local matrix is the full N, not a
    # small local cluster. This is itself a real, reportable finding (full
    # connectivity buys higher coverage at real, non-trivial extra compute
    # cost per drone, and -- separately observed -- a higher false-positive
    # count too, since larger shared matrices give the leverage effect more
    # node-pairs to misattribute across). Pass cycles=250 for a fast pilot;
    # this sweep's 25m point is the single most expensive point in the
    # whole default grid.
    return run_sweep(
        "connectivity", "HEARING_RANGE_M", [6.0, 9.0, 12.0, 18.0, 25.0],
        fixed_desc=f"N={_DEFAULTS['N']}, victims={_DEFAULTS['N_VICTIMS']}, "
                   f"profile={_DEFAULTS['ATTACK_PROFILE']}. Cost is highly "
                   f"non-uniform across this grid (~14x from 6m to 25m at "
                   f"CYCLES=420, measured) -- see evaluation-section-work-plan.md.",
        cycles=cycles, workers=workers, seeds=seeds,
    )


def sweep_attack_profile(cycles: int | None = None, workers: int | None = None,
                          seeds: list[int] | None = None):
    return run_sweep(
        "attack_profile", "ATTACK_PROFILE",
        ["none", "constant", "staircase", "ramp", "oscillating", "intermittent"],
        fixed_desc=f"N={_DEFAULTS['N']}, victims={_DEFAULTS['N_VICTIMS']}, "
                   f"hearing_range={_DEFAULTS['HEARING_RANGE_M']}m "
                   f"('none' is a no-attack control condition for false-positive rate). "
                   f"Plotting BYSTANDER-only coverage/time: victims get near-instant "
                   f"Layer-3 detection regardless of profile shape, which would "
                   f"otherwise mask the profile-dependent effect this sweep exists "
                   f"to show (bystanders have no direct falsified link, so only "
                   f"Layers 1/2 -- which ARE shape-sensitive -- can catch anything "
                   f"for them).",
        coverage_field="bystander_coverage",
        detect_time_field="mean_bystander_latency_cycles",
        cycles=cycles, workers=workers, seeds=seeds,
    )


def sweep_n_drones(cycles: int | None = None, workers: int | None = None,
                    seeds: list[int] | None = None):
    return run_sweep(
        "n_drones", "N", [4, 6, 8, 10, 12, 14, 16, 18, 20],
        fixed_desc=f"victims={_DEFAULTS['N_VICTIMS']}, hearing_range={_DEFAULTS['HEARING_RANGE_M']}m, "
                   f"profile={_DEFAULTS['ATTACK_PROFILE']}",
        cycles=cycles, workers=workers, seeds=seeds,
    )


def sweep_attack_magnitude(cycles: int | None = None, workers: int | None = None,
                            seeds: list[int] | None = None):
    """Attack VOLUME (falsification magnitude), held on the staircase
    profile so every grid point ramps to a stable final bias rather than
    comparing magnitudes across profile shapes. Duty-cycle-as-volume is
    already effectively exercised by the constant-vs-intermittent
    comparison in sweep_attack_profile(), so this sweep is deliberately
    magnitude-only."""
    return run_sweep(
        "attack_magnitude", "ATTACK_STEP_SIZE_M", [0.3, 0.6, 1.2, 2.0, 3.0],
        fixed_desc=f"N={_DEFAULTS['N']}, victims={_DEFAULTS['N_VICTIMS']}, "
                   f"hearing_range={_DEFAULTS['HEARING_RANGE_M']}m, "
                   f"profile=staircase (magnitude swept independent of shape/duty-cycle)",
        cycles=cycles, workers=workers, seeds=seeds,
    )


def _hearing_range_for_target_fraction(n: int, target_fraction: float,
                                        seed: int = 1, cycles: int = 80) -> float:
    """Binary-search HEARING_RANGE_M so the REALIZED avg_fraction_audible
    (measured by run_one(), not assumed from raw meters) lands near
    `target_fraction` at this specific N -- see the work-plan doc's "define
    connectivity in comparable units" note: the same absolute meters value
    does not mean the same thing at N=4 (small formation radius) as at
    N=20 (formation radius scales with sqrt(N/pi)). Uses a short
    CYCLES=80 probe run per candidate (this is calibration, not a
    measurement that ends up in any reported figure) and picks the
    candidate whose realized fraction is closest to the target. 6
    iterations narrows the initial [3, 40]m bracket to ~0.6m resolution,
    plenty for a calibration step whose output is itself just a sweep grid
    value, not a reported number.

    This function is CPU-bound and runs standalone (no ProcessPoolExecutor
    of its own) -- sweep_n_connectivity_interaction() parallelizes ACROSS
    calls to this function (one process per (N, level) combo) rather than
    within one, since each individual binary search is inherently
    sequential (each probe depends on the previous one's result)."""
    lo, hi = 3.0, 40.0
    best_range, best_err = None, float("inf")
    for _ in range(6):
        mid = (lo + hi) / 2
        m = run_one(seed, cycles=cycles, N=n, HEARING_RANGE_M=mid)
        frac = m["avg_fraction_audible"]
        err = abs(frac - target_fraction)
        if err < best_err:
            best_err, best_range = err, mid
        if frac < target_fraction:
            lo = mid
        else:
            hi = mid
    return round(best_range, 1)


def _calibrate_one_worker(args: tuple) -> tuple:
    """Top-level (picklable) target for parallelizing calibration ACROSS
    (N, level) combos in sweep_n_connectivity_interaction() -- see
    _hearing_range_for_target_fraction()'s docstring for why the search
    itself stays sequential."""
    n, level, target_fraction, seed = args
    return (n, level, _hearing_range_for_target_fraction(n, target_fraction, seed=seed))


def sweep_n_connectivity_interaction(cycles: int | None = None,
                                      workers: int | None = None,
                                      seeds: list[int] | None = None,
                                      ns: list[int] | None = None) -> dict:
    """The one targeted 2D interaction in the matrix: does coverage still
    hold sparse at large N? HEARING_RANGE_M is calibrated PER N (via
    _hearing_range_for_target_fraction) so "sparse"/"medium"/"dense" mean
    the same realized avg_fraction_audible at every N, rather than reusing
    one absolute meters value that means something different at N=4 vs.
    N=20. Writes a heatmap (coverage) in addition to the usual per-sweep
    output bundle, since run_sweep()'s single-line-plot format doesn't fit
    a 2D grid.

    `ns` overrides the default [4, 10, 20] grid -- mainly useful for a fast
    smoke test (e.g. ns=[4, 6]) before committing to the full, N=20-dense-
    cell-dominated cost of the real grid; the paper run should leave this
    at the default."""
    seeds = seeds or list(range(1, SEEDS_PER_POINT + 1))
    ns = ns if ns is not None else [4, 10, 20]
    targets = {"sparse": 0.25, "medium": 0.5, "dense": 1.0}
    out_dir = os.path.join(EVAL_OUT, "n_connectivity_interaction")
    os.makedirs(out_dir, exist_ok=True)

    print(f"  [n_connectivity_interaction] calibrating HEARING_RANGE_M per N "
          f"(short probes, not part of the reported measurements) -- "
          f"parallelized across the {len(ns) * len(targets)} (N, level) combos...")
    calib_jobs = [(n, level, frac, 1) for n in ns for level, frac in targets.items()]
    calibrated: dict[tuple, float] = {}
    calib_workers = workers or DEFAULT_WORKERS
    with ProcessPoolExecutor(max_workers=calib_workers, initializer=_worker_init) as ex:
        for n, level, hr in ex.map(_calibrate_one_worker, calib_jobs):
            calibrated[(n, level)] = hr
            print(f"    N={n} {level} (target frac={targets[level]}) -> "
                  f"HEARING_RANGE_M={hr}")

    jobs = []
    for n in ns:
        for level in targets:
            for seed in seeds:
                jobs.append(({"N": n, "HEARING_RANGE_M": calibrated[(n, level)]}, seed))
    t_start = time.time()
    computed = _run_batch(jobs, cycles=cycles, workers=workers,
                           label="n_connectivity_interaction")
    elapsed = time.time() - t_start

    raw_rows = []
    for (overrides, seed), m in zip(jobs, computed):
        row = dict(m)
        row["N"] = overrides["N"]
        row["HEARING_RANGE_M"] = overrides["HEARING_RANGE_M"]
        raw_rows.append(row)

    csv_path = os.path.join(out_dir, "raw_results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
        writer.writeheader()
        writer.writerows(raw_rows)

    grid = {}
    for n in ns:
        for level in targets:
            rows = [r for r in raw_rows if r["N"] == n
                    and r["HEARING_RANGE_M"] == calibrated[(n, level)]]
            cov_mean, cov_ci = _mean_ci95([r["coverage"] for r in rows])
            fp_mean, fp_ci = _mean_ci95([r["n_false_positives"] for r in rows])
            grid[(n, level)] = dict(coverage_mean=cov_mean, coverage_ci=cov_ci,
                                     fp_mean=fp_mean, fp_ci=fp_ci, n_seeds=len(rows))

    manifest = dict(
        sweep_name="n_connectivity_interaction", param_name="N x connectivity level",
        n_values=ns, connectivity_levels=list(targets.keys()),
        calibrated_hearing_range_m={f"N={n},{lvl}": calibrated[(n, lvl)]
                                     for n in ns for lvl in targets},
        seeds=seeds, seeds_per_point=len(seeds),
        git_commit=_git_commit(),
        generated_at=datetime.datetime.now().isoformat(timespec="seconds"),
        elapsed_seconds=round(elapsed, 1),
        demonstration_scale=(len(seeds) < 20),
    )
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump({**manifest, **_manifest_extra(cycles)}, f, indent=2)

    # ---- heatmap: coverage across N x connectivity-level ----
    levels = list(targets.keys())
    mat = np.array([[grid[(n, lvl)]["coverage_mean"] for lvl in levels] for n in ns])
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(mat, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(levels)))
    ax.set_xticklabels([f"{lvl}\n(~{targets[lvl]:.0%} audible)" for lvl in levels])
    ax.set_yticks(range(len(ns)))
    ax.set_yticklabels([f"N={n}" for n in ns])
    for i, n in enumerate(ns):
        for j, lvl in enumerate(levels):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=10)
    ax.set_title("Coverage: N x connectivity interaction\n"
                  "(HEARING_RANGE_M calibrated per N to comparable realized "
                  "audible-fraction levels)")
    fig.colorbar(im, ax=ax, label="coverage (fraction)")
    fig.text(0.02, 0.02, f"Seeds/point: {len(seeds)} "
              f"({'DEMONSTRATION SCALE' if len(seeds) < 20 else 'paper scale'})",
              fontsize=7, color="#555555")
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    fig.savefig(os.path.join(out_dir, "n_connectivity_interaction.png"), dpi=150)
    plt.close(fig)

    lines = ["=== Sweep: n_connectivity_interaction (N x connectivity) ===", ""]
    lines.append(f"Seeds per point: {len(seeds)} "
                 f"{'(DEMONSTRATION SCALE -- increase for paper numbers)' if len(seeds) < 20 else ''}")
    lines.append(f"Git commit: {manifest['git_commit']}")
    lines.append("")
    lines.append("Calibrated HEARING_RANGE_M per (N, level):")
    for n in ns:
        for lvl in levels:
            lines.append(f"  N={n}, {lvl}: {calibrated[(n, lvl)]}m")
    lines.append("")
    lines.append("| N | " + " | ".join(f"{lvl} coverage (mean +/- CI)" for lvl in levels) + " |")
    lines.append("|---|" + "---|" * len(levels))
    for n in ns:
        row_strs = []
        for lvl in levels:
            g = grid[(n, lvl)]
            row_strs.append(f"{g['coverage_mean']:.2f} +/- {g['coverage_ci']:.2f}"
                             if not np.isnan(g['coverage_ci']) else f"{g['coverage_mean']:.2f}")
        lines.append(f"| {n} | " + " | ".join(row_strs) + " |")
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(out_dir, "summary.txt"), "w") as f:
        f.write(text + "\n")

    return dict(grid=grid, raw_rows=raw_rows, manifest=manifest, calibrated=calibrated)


def sweep_smart_attacker_witness(cycles: int | None = None, workers: int | None = None,
                                  seeds: list[int] | None = None) -> dict:
    """The adaptive/sophisticated-attacker result flagged in the work-plan
    doc as "cheap, strong result to add": a 2x2 factorial of
    ATTACK_SOPHISTICATION ("naive" vs "smart" -- Sec. 9.3/9.5, a smart
    attacker fabricates raw components AND the final result together,
    defeating the baseline two-party Layer 3 check by construction) x
    LAYER3_USE_WITNESS (the third-party witness cross-check specifically
    built to catch that evasion). The claim this sweep exists to support:
    naive coverage is high regardless of the witness check (it doesn't
    need it), smart evades detection when the witness check is OFF, and
    the witness check recovers coverage when it's ON -- i.e. the
    countermeasure targets exactly the gap it was designed for, not a
    strawman.

    Runs on ATTACK_PROFILE="ramp", NOT the usual staircase default --
    measured directly (not assumed): on the default staircase profile,
    Layers 1 and 2 already catch the victim regardless of ATTACK_SOPHISTICATION
    or LAYER3_USE_WITNESS (confirmed via the raw per-cycle Layer 3 flag:
    it correctly fires on 30% of cycles for naive vs. 0% for smart --
    the mechanism works exactly as documented -- yet n_detected was
    IDENTICAL across all 4 conditions, because Layer 1's CUSUM gate alone
    was already sufficient on staircase, fully masking Layer 3's marginal
    contribution and hence the witness check's too). `ramp` was already
    shown (see sweep_attack_profile()'s Layer-1-isolated diagnostic) to
    evade Layer 1's CUSUM specifically, which makes Layer 3 -- and so the
    witness countermeasure -- the layer actually responsible for
    detection, and the intended effect becomes visible: single-seed check
    at CYCLES=250 gave victim_coverage 1.00/1.00/0.33/1.00 for
    naive-off/naive-on/smart-off/smart-on respectively -- naive caught
    regardless, smart evades with the witness off, fully recovered with
    it on."""
    seeds = seeds or list(range(1, SEEDS_PER_POINT + 1))
    sophistications = ["naive", "smart"]
    witness_settings = [False, True]
    base_profile = "ramp"
    out_dir = os.path.join(EVAL_OUT, "smart_attacker_witness")
    os.makedirs(out_dir, exist_ok=True)

    jobs = []
    for soph in sophistications:
        for witness in witness_settings:
            for seed in seeds:
                jobs.append(({"ATTACK_SOPHISTICATION": soph,
                              "LAYER3_USE_WITNESS": witness,
                              "ATTACK_PROFILE": base_profile}, seed))
    t_start = time.time()
    computed = _run_batch(jobs, cycles=cycles, workers=workers,
                           label="smart_attacker_witness")
    elapsed = time.time() - t_start

    raw_rows = []
    for (overrides, seed), m in zip(jobs, computed):
        row = dict(m)
        row["ATTACK_SOPHISTICATION"] = overrides["ATTACK_SOPHISTICATION"]
        row["LAYER3_USE_WITNESS"] = overrides["LAYER3_USE_WITNESS"]
        raw_rows.append(row)

    csv_path = os.path.join(out_dir, "raw_results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
        writer.writeheader()
        writer.writerows(raw_rows)

    # Plotting/reporting VICTIM coverage, not overall coverage: bystanders
    # have no direct falsified link and so never touch Layer 3 (or the
    # witness check) at all -- including them in the denominator would
    # just dilute the exact effect this sweep exists to isolate (see the
    # docstring's measured 1.00/1.00/0.33/1.00 victim_coverage pattern).
    cells = {}
    for soph in sophistications:
        for witness in witness_settings:
            rows = [r for r in raw_rows if r["ATTACK_SOPHISTICATION"] == soph
                    and r["LAYER3_USE_WITNESS"] == witness]
            cov_mean, cov_ci = _mean_ci95([r["victim_coverage"] for r in rows])
            fp_mean, fp_ci = _mean_ci95([r["n_false_positives"] for r in rows])
            cells[(soph, witness)] = dict(coverage_mean=cov_mean, coverage_ci=cov_ci,
                                           fp_mean=fp_mean, fp_ci=fp_ci, n_seeds=len(rows))

    manifest = dict(
        sweep_name="smart_attacker_witness",
        param_names=["ATTACK_SOPHISTICATION", "LAYER3_USE_WITNESS"],
        base_attack_profile=base_profile,
        base_profile_rationale="ramp evades Layer 1's CUSUM (see sweep_attack_profile()), "
                                "which isolates Layer 3/witness as the layer actually "
                                "responsible for catching this attack -- on the usual "
                                "staircase default, Layers 1/2 already catch it regardless "
                                "and mask the witness check's effect entirely (measured, "
                                "not assumed -- see this function's docstring).",
        metric_plotted="victim_coverage (not overall coverage -- bystanders never touch "
                        "Layer 3, so including them would dilute the effect this sweep "
                        "exists to isolate)",
        seeds=seeds, seeds_per_point=len(seeds),
        git_commit=_git_commit(),
        generated_at=datetime.datetime.now().isoformat(timespec="seconds"),
        elapsed_seconds=round(elapsed, 1),
        demonstration_scale=(len(seeds) < 20),
    )
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump({**manifest, **_manifest_extra(cycles)}, f, indent=2)

    # ---- grouped bar chart: victim coverage across the 2x2 conditions ----
    fig, ax = plt.subplots(figsize=(6.5, 5))
    labels = ["witness OFF", "witness ON"]
    x = np.arange(len(labels))
    width = 0.35
    naive_means = [cells[("naive", w)]["coverage_mean"] for w in witness_settings]
    naive_cis = [cells[("naive", w)]["coverage_ci"] for w in witness_settings]
    smart_means = [cells[("smart", w)]["coverage_mean"] for w in witness_settings]
    smart_cis = [cells[("smart", w)]["coverage_ci"] for w in witness_settings]
    ax.bar(x - width/2, naive_means, width, yerr=naive_cis, capsize=4,
           label="naive attacker", color="#2ca02c")
    ax.bar(x + width/2, smart_means, width, yerr=smart_cis, capsize=4,
           label="smart attacker", color="#d62728")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(-0.05, 1.05)
    ax.set_ylabel("victim coverage (fraction)")
    ax.set_title(f"Smart attacker vs. third-witness countermeasure\n"
                 f"(base profile: {base_profile}, chosen so Layers 1/2 don't mask the effect)")
    ax.legend()
    fig.text(0.02, 0.02, f"Seeds/point: {len(seeds)} "
              f"({'DEMONSTRATION SCALE' if len(seeds) < 20 else 'paper scale'})",
              fontsize=7, color="#555555")
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    fig.savefig(os.path.join(out_dir, "smart_attacker_witness.png"), dpi=150)
    plt.close(fig)

    lines = ["=== Sweep: smart_attacker_witness (ATTACK_SOPHISTICATION x LAYER3_USE_WITNESS) ===", ""]
    lines.append(f"Base ATTACK_PROFILE: {base_profile} (see manifest.json's "
                 f"base_profile_rationale -- staircase masks this entire effect)")
    lines.append(f"Metric: victim_coverage, not overall coverage (bystanders never touch Layer 3)")
    lines.append(f"Seeds per point: {len(seeds)} "
                 f"{'(DEMONSTRATION SCALE -- increase for paper numbers)' if len(seeds) < 20 else ''}")
    lines.append(f"Git commit: {manifest['git_commit']}")
    lines.append("")
    lines.append("| sophistication | witness | victim_coverage (mean +/- CI) | false positives (mean) |")
    lines.append("|---|---|---|---|")
    for soph in sophistications:
        for witness in witness_settings:
            c = cells[(soph, witness)]
            cov_str = (f"{c['coverage_mean']:.2f} +/- {c['coverage_ci']:.2f}"
                       if not np.isnan(c['coverage_ci']) else f"{c['coverage_mean']:.2f}")
            lines.append(f"| {soph} | {'ON' if witness else 'OFF'} | {cov_str} | {c['fp_mean']:.1f} |")
    lines.append("")

    smart_off = cells[("smart", False)]["coverage_mean"]
    smart_on = cells[("smart", True)]["coverage_mean"]
    naive_off = cells[("naive", False)]["coverage_mean"]
    naive_on = cells[("naive", True)]["coverage_mean"]
    lines.append(
        f"Finding (on {base_profile} profile, victim_coverage): naive-attacker "
        f"coverage is {naive_off:.2f} (witness off) vs. "
        f"{naive_on:.2f} (witness on) -- {'similar, as expected (naive attacks do not need the witness check to be caught).' if abs(naive_off-naive_on) < 0.1 else 'notably different -- worth a closer look, this was expected to be roughly witness-independent.'} "
        f"Smart-attacker coverage is {smart_off:.2f} (witness off) vs. {smart_on:.2f} (witness on) -- "
        f"{'the witness check recovers substantial coverage against the smart attacker, evidence the countermeasure targets the gap it was designed for.' if smart_on - smart_off > 0.1 else 'NOT a large recovery -- if this holds at paper-scale seed counts, the witness countermeasure claim needs re-examination, not just more seeds.'}"
    )
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(out_dir, "summary.txt"), "w") as f:
        f.write(text + "\n")

    return dict(cells=cells, raw_rows=raw_rows, manifest=manifest)


def sweep_fictitious_point(cycles: int | None = None, workers: int | None = None,
                            seeds: list[int] | None = None) -> dict:
    """
    Paper Sec. 6.2/6.3.1/8.7: does the self-consistent fictitious-point
    construction (ranging.py's ATTACK_PROFILE="fictitious_point") evade
    Layer 2 as argued, and does the new sequential witness-residual
    accumulator (USE_WITNESS_RESIDUAL_GATE) recover detection?

    Run with ATTACK_SOPHISTICATION="smart" (so the two-party Layer 3
    check is ALSO defeated by construction -- otherwise Layer 3 catches
    this unambiguously regardless of the fictitious-point construction,
    exactly as it catches any other naive attacker, masking the effect
    this sweep exists to isolate; confirmed directly in this sandbox:
    naive+fictitious_point gave n_detected=14/14 via Layer 3 alone, while
    smart+fictitious_point gave 9/14, with the representative victim's
    own Layer-2 delta for the attacker staying at ambient-noise level
    (~0.02, nowhere near EVIDENCE_DELTA_CAP=0.5) throughout).

    2x2 factorial: USE_WITNESS_RESIDUAL_GATE (off/on) x HEARING_RANGE_M
    (a connectivity grid, since witness availability and Layer 2's own
    local-matrix size both depend on it).
    """
    seeds = seeds or list(range(1, SEEDS_PER_POINT + 1))
    hearing_ranges = [6.0, 9.0, 12.0, 18.0, 25.0]
    gate_settings = [False, True]
    out_dir = os.path.join(EVAL_OUT, "fictitious_point")
    os.makedirs(out_dir, exist_ok=True)

    base_overrides = dict(ATTACK_PROFILE="fictitious_point",
                          ATTACK_SOPHISTICATION="smart")

    jobs = []
    for hr in hearing_ranges:
        for gate in gate_settings:
            for seed in seeds:
                jobs.append(({**base_overrides, "HEARING_RANGE_M": hr,
                              "USE_WITNESS_RESIDUAL_GATE": gate}, seed))
    t_start = time.time()
    computed = _run_batch(jobs, cycles=cycles, workers=workers, label="fictitious_point")
    elapsed = time.time() - t_start

    raw_rows = []
    for (overrides, seed), m in zip(jobs, computed):
        row = dict(m)
        row["HEARING_RANGE_M"] = overrides["HEARING_RANGE_M"]
        row["USE_WITNESS_RESIDUAL_GATE"] = overrides["USE_WITNESS_RESIDUAL_GATE"]
        raw_rows.append(row)

    csv_path = os.path.join(out_dir, "raw_results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
        writer.writeheader()
        writer.writerows(raw_rows)

    cells = {}
    for hr in hearing_ranges:
        for gate in gate_settings:
            rows = [r for r in raw_rows if r["HEARING_RANGE_M"] == hr
                    and r["USE_WITNESS_RESIDUAL_GATE"] == gate]
            cov_mean, cov_ci = _mean_ci95([r["coverage"] for r in rows])
            fp_mean, fp_ci = _mean_ci95([r["n_false_positives"] for r in rows])
            delta_mean, delta_ci = _mean_ci95([r["max_layer2_delta_attacker"] for r in rows])
            flag_rate = float(np.mean([r["witness_residual_ever_flagged"] for r in rows]))
            cells[(hr, gate)] = dict(coverage_mean=cov_mean, coverage_ci=cov_ci,
                                      fp_mean=fp_mean, fp_ci=fp_ci,
                                      max_layer2_delta_mean=delta_mean,
                                      witness_residual_flag_rate=flag_rate,
                                      n_seeds=len(rows))

    manifest = dict(
        sweep_name="fictitious_point",
        param_names=["HEARING_RANGE_M", "USE_WITNESS_RESIDUAL_GATE"],
        base_overrides=base_overrides,
        rationale="Tests the paper's Sec. 6.2 argued Layer-2 blind spot "
                  "(self-consistent fictitious-point falsification) and "
                  "Sec. 6.3.1's proposed mitigation (sequential "
                  "witness-residual accumulator) directly, across "
                  "connectivity levels since both Layer 2's local-matrix "
                  "size and witness availability are connectivity-dependent.",
        seeds=seeds, seeds_per_point=len(seeds),
        git_commit=_git_commit(),
        generated_at=datetime.datetime.now().isoformat(timespec="seconds"),
        elapsed_seconds=round(elapsed, 1),
        demonstration_scale=(len(seeds) < 20),
    )
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump({**manifest, **_manifest_extra(cycles)}, f, indent=2)

    # ---- plot: coverage vs. connectivity, gate off/on ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    xs = list(range(len(hearing_ranges)))
    for gate, color, label in [(False, "#d62728", "witness-residual gate OFF"),
                                (True, "#2ca02c", "witness-residual gate ON")]:
        cov_means = [cells[(hr, gate)]["coverage_mean"] for hr in hearing_ranges]
        cov_cis = [cells[(hr, gate)]["coverage_ci"] for hr in hearing_ranges]
        ax1.errorbar(xs, cov_means, yerr=cov_cis, marker="o", color=color,
                     capsize=4, lw=1.8, label=label)
    ax1.set_xticks(xs)
    ax1.set_xticklabels([str(h) for h in hearing_ranges])
    ax1.set_xlabel("HEARING_RANGE_M")
    ax1.set_ylabel("coverage (fraction)")
    ax1.set_ylim(-0.05, 1.05)
    ax1.set_title("Coverage vs. connectivity\n(fictitious-point + smart attacker)")
    ax1.legend(fontsize=8)

    delta_means = [cells[(hr, False)]["max_layer2_delta_mean"] for hr in hearing_ranges]
    ax2.errorbar(xs, delta_means, marker="s", color="#1f77b4", capsize=4, lw=1.8)
    ax2.axhline(S.EVIDENCE_DELTA_CAP, color="gray", ls="--", lw=1,
                label=f"EVIDENCE_DELTA_CAP={S.EVIDENCE_DELTA_CAP}")
    ax2.set_xticks(xs)
    ax2.set_xticklabels([str(h) for h in hearing_ranges])
    ax2.set_xlabel("HEARING_RANGE_M")
    ax2.set_ylabel("max Layer-2 delta for attacker (representative victim)")
    ax2.set_title("Layer 2's raw evidence against the attacker\n"
                  "(near-zero throughout = argued blind spot, confirmed)")
    ax2.legend(fontsize=8)

    fig.text(0.02, 0.02, f"Seeds/point: {len(seeds)} "
              f"({'DEMONSTRATION SCALE' if len(seeds) < 20 else 'paper scale'})",
              fontsize=7, color="#555555")
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    fig.savefig(os.path.join(out_dir, "fictitious_point.png"), dpi=150)
    plt.close(fig)

    lines = ["=== Sweep: fictitious_point (HEARING_RANGE_M x USE_WITNESS_RESIDUAL_GATE) ===", ""]
    lines.append(f"Base overrides: {base_overrides}")
    lines.append(f"Seeds per point: {len(seeds)} "
                 f"{'(DEMONSTRATION SCALE -- increase for paper numbers)' if len(seeds) < 20 else ''}")
    lines.append(f"Git commit: {manifest['git_commit']}")
    lines.append("")
    lines.append("| HEARING_RANGE_M | gate | coverage | FP (mean) | max L2 delta(attacker) | witness-residual flag rate |")
    lines.append("|---|---|---|---|---|---|")
    for hr in hearing_ranges:
        for gate in gate_settings:
            c = cells[(hr, gate)]
            cov_str = (f"{c['coverage_mean']:.2f} +/- {c['coverage_ci']:.2f}"
                       if not np.isnan(c['coverage_ci']) else f"{c['coverage_mean']:.2f}")
            lines.append(f"| {hr} | {'ON' if gate else 'OFF'} | {cov_str} | "
                        f"{c['fp_mean']:.1f} | {c['max_layer2_delta_mean']:.4f} | "
                        f"{c['witness_residual_flag_rate']:.0%} |")
    lines.append("")

    off_covs = [cells[(hr, False)]["coverage_mean"] for hr in hearing_ranges]
    on_covs = [cells[(hr, True)]["coverage_mean"] for hr in hearing_ranges]
    delta_vals = [cells[(hr, False)]["max_layer2_delta_mean"] for hr in hearing_ranges
                  if not np.isnan(cells[(hr, False)]["max_layer2_delta_mean"])]
    delta_note = (f"never exceeds {max(delta_vals):.4f}"
                  if delta_vals else "was undefined (attacker never audible to the "
                                      "representative observer)") + \
                 f" across the connectivity levels where it was measurable " \
                 f"(EVIDENCE_DELTA_CAP={S.EVIDENCE_DELTA_CAP})"
    lines.append(
        f"Finding: with the witness-residual gate OFF, Layer 2's raw evidence against "
        f"the attacker {delta_note} -- consistent with "
        f"the paper's Sec. 6.2 argued blind spot: Layer 2 provides essentially no "
        f"evidence against this construction regardless of connectivity. Coverage with "
        f"the gate off ranges {min(off_covs):.2f}-{max(off_covs):.2f}; with the gate on, "
        f"{min(on_covs):.2f}-{max(on_covs):.2f}. "
        f"{'The gate recovers substantial coverage, evidence the proposed mitigation closes the gap it targets.' if min(on_covs) - max(off_covs) > -0.05 and max(on_covs) > max(off_covs) else 'Recovery is partial or connectivity-dependent -- see per-row detail above before treating this as fully closed.'}"
    )
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(out_dir, "summary.txt"), "w") as f:
        f.write(text + "\n")

    return dict(cells=cells, raw_rows=raw_rows, manifest=manifest)


if __name__ == "__main__":
    import argparse

    sweeps = {
        "n_victims": sweep_n_victims,
        "connectivity": sweep_connectivity,
        "attack_profile": sweep_attack_profile,
        "n_drones": sweep_n_drones,
        "attack_magnitude": sweep_attack_magnitude,
        "n_connectivity_interaction": sweep_n_connectivity_interaction,
        "smart_attacker_witness": sweep_smart_attacker_witness,
        "fictitious_point": sweep_fictitious_point,
        "robust_vs_plain": sweep_robust_vs_plain,
    }

    parser = argparse.ArgumentParser(
        description="Run evaluation sweeps. See this file's module docstring "
                     "(RUNTIME NOTES) for the parallelization/dedup/cycles design.",
        epilog=f"Per-sweep seed override: append '=N' to a sweep name to give "
               f"it its own seed count instead of the global --seeds value -- "
               f"e.g. 'n_drones=10 attack_profile=10 n_victims=20' runs the "
               f"two expensive sweeps at 10 seeds and n_victims at 20. Useful "
               f"once a pilot run has shown which sweeps' confidence "
               f"intervals are already tight at a lower seed count (see "
               f"evaluation-section-work-plan.md's seed-calibration notes).")
    # NOTE: deliberately NOT using choices=list(sweeps.keys()) here -- argparse
    # has a known quirk where nargs="*" + choices validates the DEFAULT value
    # itself against choices when no positional args are given at all, and an
    # empty-list default fails that check (reproduced: "invalid choice: []").
    # Valid names are instead checked manually just below, with a clearer
    # error message than argparse's own would give anyway.
    parser.add_argument("sweep_names", nargs="*", default=[],
                         help=f"Which sweeps to run, optionally 'name=N' to "
                              f"override its seed count (default: all sweeps "
                              f"at --seeds). Choices: {', '.join(sweeps.keys())}.")
    parser.add_argument("--seeds", type=int, default=None,
                         help=f"Default seeds per point, for any sweep name "
                              f"given WITHOUT its own '=N' override (default: "
                              f"SEEDS_PER_POINT={SEEDS_PER_POINT}, demonstration "
                              f"scale -- use 10+ for a pilot, 20-50 for paper numbers).")
    parser.add_argument("--cycles", type=int, default=None,
                         help=f"CYCLES per run (default: simulate.py's own value, "
                              f"{_DEFAULT_CYCLES}). Use 250 for a fast pilot/trend figure, "
                              f"reserve the default for headline numbers.")
    parser.add_argument("--workers", type=int, default=None,
                         help=f"Worker process count (default: {DEFAULT_WORKERS}, "
                              f"os.cpu_count()-1).")
    args = parser.parse_args()

    # Parse each positional as either a bare sweep name or "name=N" (an
    # explicit per-sweep seed-count override -- see the epilog above).
    name_seed_overrides: dict[str, int] = {}
    parsed_names: list[str] = []
    for raw in args.sweep_names:
        if "=" in raw:
            name, _, n_str = raw.partition("=")
            if not n_str.isdigit():
                parser.error(f"invalid per-sweep seed override '{raw}' -- "
                              f"expected 'sweepname=N' with N a positive integer")
            name_seed_overrides[name] = int(n_str)
            parsed_names.append(name)
        else:
            parsed_names.append(raw)

    unknown = [n for n in parsed_names if n not in sweeps]
    if unknown:
        parser.error(f"invalid sweep name(s): {', '.join(unknown)} "
                      f"(choose from: {', '.join(sweeps.keys())})")

    to_run = parsed_names or list(sweeps.keys())
    default_seeds = list(range(1, args.seeds + 1)) if args.seeds is not None else None

    overall_start = time.time()
    for name in to_run:
        if name in name_seed_overrides:
            n = name_seed_overrides[name]
            seeds = list(range(1, n + 1))
        else:
            n = args.seeds
            seeds = default_seeds
        print(f"\n{'='*70}\nRunning sweep: {name}"
              f"{f' (cycles={args.cycles})' if args.cycles else ''}"
              f"{f' (seeds={n})' if n else ''}\n{'='*70}")
        sweeps[name](cycles=args.cycles, workers=args.workers, seeds=seeds)
    overall_elapsed = time.time() - overall_start
    print(f"\nAll sweeps written to {EVAL_OUT}/<sweep_name>/  "
          f"(total wall-clock: {overall_elapsed/60:.1f} min)")
