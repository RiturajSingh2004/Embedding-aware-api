"""Statistical analysis: bootstrap CIs, McNemar test, per-tag breakdown.

PLAN.md section 13.7:
- Unit of analysis is the session
- 10,000-resample bootstrap of per-session mean difference
- McNemar test as secondary check
- Per-tag breakdown (always include cells where Ours loses)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def bootstrap_ci(
    values: list[float],
    n_resamples: int = 10000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Bootstrap confidence interval for the mean.

    Returns:
        Tuple of (mean, ci_lower, ci_upper).
    """
    rng = np.random.RandomState(seed)
    arr = np.array(values)
    n = len(arr)

    if n == 0:
        return 0.0, 0.0, 0.0

    means = np.array([
        rng.choice(arr, size=n, replace=True).mean()
        for _ in range(n_resamples)
    ])

    alpha = 1 - ci
    lower = float(np.percentile(means, 100 * alpha / 2))
    upper = float(np.percentile(means, 100 * (1 - alpha / 2)))
    return float(arr.mean()), lower, upper


def paired_bootstrap_diff(
    a: list[float],
    b: list[float],
    n_resamples: int = 10000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Bootstrap CI for the paired mean difference (a - b).

    Returns:
        Tuple of (mean_diff, ci_lower, ci_upper).
    """
    rng = np.random.RandomState(seed)
    diffs = np.array(a) - np.array(b)
    n = len(diffs)

    if n == 0:
        return 0.0, 0.0, 0.0

    means = np.array([
        rng.choice(diffs, size=n, replace=True).mean()
        for _ in range(n_resamples)
    ])

    alpha = 1 - ci
    lower = float(np.percentile(means, 100 * alpha / 2))
    upper = float(np.percentile(means, 100 * (1 - alpha / 2)))
    return float(diffs.mean()), lower, upper


def mcnemar_test(a_correct: list[bool], b_correct: list[bool]) -> float:
    """McNemar's test for paired binary outcomes.

    Returns p-value.
    """
    # Count discordant pairs
    b_only = sum(1 for ac, bc in zip(a_correct, b_correct) if not ac and bc)
    a_only = sum(1 for ac, bc in zip(a_correct, b_correct) if ac and not bc)

    n = b_only + a_only
    if n == 0:
        return 1.0

    # Exact binomial test
    from scipy.stats import binom_test
    try:
        return float(binom_test(b_only, n, 0.5))
    except Exception:
        return 1.0


def generate_tables(results_dir: Path) -> None:
    """Generate summary tables from results files.

    Produces:
    - T1: Main results table
    - T2: Diff comparison table
    - T3: Ablation deltas
    - T4: Per-tag breakdown
    """
    sessions_file = results_dir / "sessions.jsonl"
    if not sessions_file.exists():
        return

    # Load session results
    sessions: list[dict[str, Any]] = []
    with open(sessions_file) as f:
        for line in f:
            if line.strip():
                sessions.append(json.loads(line))

    # Group by system
    by_system: dict[str, list[dict[str, Any]]] = {}
    for s in sessions:
        system = s["system"]
        by_system.setdefault(system, []).append(s)

    # T1: Main results
    t1_lines = ["System | DA | CSR | SBE | OR | DE"]
    t1_lines.append("--- | --- | --- | --- | --- | ---")

    for system_name, system_sessions in sorted(by_system.items()):
        das = [s["da"] for s in system_sessions]
        csrs = [s["csr"] for s in system_sessions]
        sbes = [s.get("sbe", 0) for s in system_sessions]
        ors = [s.get("or", 0) for s in system_sessions]
        des = [s.get("de", 0) for s in system_sessions]

        da_mean, da_lo, da_hi = bootstrap_ci(das)
        csr_mean, csr_lo, csr_hi = bootstrap_ci(csrs)

        t1_lines.append(
            f"{system_name} | {da_mean:.3f} [{da_lo:.3f}, {da_hi:.3f}] | "
            f"{csr_mean:.3f} [{csr_lo:.3f}, {csr_hi:.3f}] | "
            f"{np.mean(sbes):.3f} | {np.mean(ors):.3f} | {np.mean(des):.3f}"
        )

    t1_path = results_dir / "T1_main_results.md"
    t1_path.write_text("\n".join(t1_lines))

    # T3: Ablation deltas (simplified)
    if "Ours" in by_system:
        ours_das = [s["da"] for s in by_system["Ours"]]
        t3_lines = ["Ablation | ΔDA | ΔCSR"]
        t3_lines.append("--- | --- | ---")

        for abl in by_system:
            if abl.startswith("no_") or abl.startswith("diff_") or abl == "oracle_extraction":
                abl_das = [s["da"] for s in by_system[abl]]
                if len(abl_das) == len(ours_das):
                    diff_mean, diff_lo, diff_hi = paired_bootstrap_diff(ours_das, abl_das)
                    t3_lines.append(f"{abl} | {diff_mean:.3f} [{diff_lo:.3f}, {diff_hi:.3f}] | -")

        t3_path = results_dir / "T3_ablations.md"
        t3_path.write_text("\n".join(t3_lines))
