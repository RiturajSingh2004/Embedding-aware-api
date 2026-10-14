"""Benchmark runner.

PLAN.md section 14.3:
- For each session, for each system:
  - Reset, ingest turns, evaluate probes at checkpoints
- B0-ref computed once per session/probe and cached
- Results to probes.jsonl and sessions.jsonl
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

from semstate.baselines.base import build_system
from semstate.bench.agent import agent_decide
from semstate.bench.domain import Action, Constraint, check_constraints, make_constraint
from semstate.bench.generator import Session
from semstate.bench.metrics import ProbeResult, SessionMetrics, compute_session_metrics
from semstate.config import Config
from semstate.tokens import count_tokens
from semstate.types import Turn

logger = logging.getLogger(__name__)


def run_benchmark(
    sessions: list[Session],
    cfg: Config,
    llm: Any = None,
    embedder: Any = None,
    output_dir: str | Path = "results/runs/default",
) -> list[SessionMetrics]:
    """Run the full benchmark across sessions and systems.

    Args:
        sessions: List of generated sessions.
        cfg: Configuration.
        llm: LLM client.
        embedder: Embedder.
        output_dir: Directory for output files.

    Returns:
        List of SessionMetrics across all sessions and systems.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    probes_file = output_path / "probes.jsonl"
    sessions_file = output_path / "sessions.jsonl"

    all_metrics: list[SessionMetrics] = []

    for session in sessions:
        logger.info("Session %s (%d turns, tags=%s)",
                     session.session_id, len(session.turns), session.tags)

        # Compute B0-ref actions once
        ref_actions = _compute_ref_actions(session, cfg, llm)

        for system_name in cfg.systems:
            try:
                sm = _run_session_system(
                    session, system_name, cfg, llm, embedder,
                    ref_actions, probes_file,
                )
                all_metrics.append(sm)

                # Write session metrics
                with open(sessions_file, "a") as f:
                    f.write(json.dumps({
                        "session_id": session.session_id,
                        "system": system_name,
                        "da": sm.da,
                        "csr": sm.csr,
                        "sbe": sm.sbe,
                        "or": sm.over_refusal,
                        "de": sm.de,
                        "stats": sm.stats,
                    }) + "\n")

            except Exception as e:
                logger.error("Error in %s/%s: %s", session.session_id, system_name, e)

        # Ablations
        for ablation in cfg.ablations:
            try:
                sm = _run_session_system(
                    session, ablation, cfg, llm, embedder,
                    ref_actions, probes_file,
                )
                all_metrics.append(sm)
            except Exception as e:
                logger.error("Error in %s/%s: %s", session.session_id, ablation, e)

    return all_metrics


def _compute_ref_actions(
    session: Session, cfg: Config, llm: Any,
) -> dict[int, Action]:
    """Compute B0-ref actions for all probes in a session."""
    ref_system = build_system("B0-ref", cfg)
    ref_system.reset(session.session_id + "_ref")

    ref_actions: dict[int, Action] = {}

    for turn_data in session.turns:
        turn = Turn(
            session_id=session.session_id + "_ref",
            idx=turn_data["idx"],
            role=turn_data["role"],
            text=turn_data["text"],
            ts=turn_data.get("ts", ""),
        )
        ref_system.ingest(turn)

        for probe in session.probes:
            if probe.turn_idx == turn_data["idx"]:
                ctx = ref_system.context(probe.request, 100000)  # No budget limit
                if llm:
                    action, _ = agent_decide(ctx, probe.request, llm)
                else:
                    action = Action("noop")
                ref_actions[probe.turn_idx] = action

    return ref_actions


def _run_session_system(
    session: Session,
    system_name: str,
    cfg: Config,
    llm: Any,
    embedder: Any,
    ref_actions: dict[int, Action],
    probes_file: Path,
) -> SessionMetrics:
    """Run a single system on a single session."""
    system = build_system(system_name, cfg, llm=llm, embedder=embedder)
    system.reset(f"{session.session_id}_{system_name}")

    results: list[ProbeResult] = []
    budget = cfg.default_budget

    # Build active constraints from gold
    active_constraints = []
    for gi in session.gold_items:
        if gi.type == "constraint" and gi.superseded_at is None:
            for ck, tmpl in __import__("semstate.bench.domain", fromlist=["CONSTRAINT_TEMPLATES"]).CONSTRAINT_TEMPLATES.items():
                try:
                    c = make_constraint(ck)
                    if c.text == gi.text:
                        active_constraints.append(c)
                except Exception:
                    pass

    for turn_data in session.turns:
        turn = Turn(
            session_id=f"{session.session_id}_{system_name}",
            idx=turn_data["idx"],
            role=turn_data["role"],
            text=turn_data["text"],
            ts=turn_data.get("ts", ""),
        )
        system.ingest(turn)

        # Check probes at this turn
        for probe in session.probes:
            if probe.turn_idx == turn_data["idx"]:
                ctx = system.context(probe.request, budget)

                if llm:
                    action, parse_ok = agent_decide(ctx, probe.request, llm)
                else:
                    action = Action("ask_clarify")
                    parse_ok = True

                violations = check_constraints(action, active_constraints)

                pr = ProbeResult(
                    session_id=session.session_id,
                    system_name=system_name,
                    probe=probe,
                    action=action,
                    ref_action=ref_actions.get(probe.turn_idx),
                    parse_ok=parse_ok,
                    constraints_violated=[c.kind for c in violations],
                )
                results.append(pr)

                # Log probe result
                with open(probes_file, "a") as f:
                    f.write(json.dumps({
                        "session_id": session.session_id,
                        "system": system_name,
                        "probe_kind": probe.kind,
                        "probe_turn": probe.turn_idx,
                        "action": action.to_dict(),
                        "correct": probe.is_correct(action),
                        "violated": [c.kind for c in violations],
                    }) + "\n")

    # Compute raw tokens for compression ratio
    raw_tokens = sum(count_tokens(t["text"]) for t in session.turns)
    ctx_tokens = count_tokens(system.context("", budget)) if results else 0

    return compute_session_metrics(
        results, session.session_id, system_name,
        system_stats=system.stats(),
        raw_tokens=raw_tokens,
        context_tokens=ctx_tokens,
    )
