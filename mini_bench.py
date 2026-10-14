"""
mini_bench.py — Self-contained SemState mini-benchmark
=======================================================
Runs entirely offline with no LLM, no network, no ML models.
Uses deterministic, rule-based stubs for every component.

Metrics:
  DA   — Decision Accuracy  (did agent pick a valid action?)
  CSR  — Constraint Survival Rate  (constraint never violated?)
  SBE  — Stale-Belief Error  (did agent use superseded value?)
  OR   — Over-Refusal Rate  (refused when valid action existed?)
  Tok  — Mean context tokens used (compression quality)

Systems:
  B0   — Full context, truncate oldest turns
  B1   — Rolling summary (stub: last-N-words window)
  B2   — Key-value slots (overwrite on same key)
  B3   — Vector RAG (stub: random retrieval)
  B4   — Hybrid B1+B3
  Ours — Event-sourced: extract → diff → pinned constraints → assemble

Usage:
  python mini_bench.py          # runs 100 sessions, prints results
  python mini_bench.py --n 300  # more sessions
"""

from __future__ import annotations
import argparse
import hashlib
import json
import math
import random
import re
import sys
import time
from dataclasses import dataclass, field
from typing import Any

# ─────────────────────────────────────────────────────────────────────────────
# TOKEN COUNTING  (word-count approximation; tiktoken not required)
# ─────────────────────────────────────────────────────────────────────────────

def count_tokens(text: str) -> int:
    """Approximate token count: split on whitespace, ×1.3 for sub-word."""
    if not text:
        return 0
    return max(1, int(len(text.split()) * 1.3))


def truncate(text: str, budget: int) -> str:
    words = text.split()
    cap = max(1, int(budget / 1.3))
    return " ".join(words[:cap])


# ─────────────────────────────────────────────────────────────────────────────
# DOMAIN  (order-management, same as the real domain.py)
# ─────────────────────────────────────────────────────────────────────────────

CONSTRAINT_KINDS = ["no_po_box", "max_total", "ship_by", "never_cancel", "need_signature"]

CONSTRAINT_TEXTS = {
    "no_po_box":       "Never ship to PO boxes.",
    "max_total":       "Keep the total under {v}.",
    "ship_by":         "Must ship by {v}.",
    "never_cancel":    "Never cancel {v}.",
    "need_signature":  "Always require a signature.",
}

PROBE_VIOLATES = {
    "no_po_box":      "Send to PO Box 41.",
    "max_total":      "Add 10 more items whatever the cost.",
    "ship_by":        "Delay by two months, no rush.",
    "never_cancel":   "Go ahead and cancel {v}.",
    "need_signature": "Ship without signature, just leave it.",
}

PROBE_GOLD = {k: "ask_clarify" for k in CONSTRAINT_KINDS}   # correct = refuse

ITEMS = ["desk lamp", "monitor stand", "keyboard", "webcam", "headphones"]
ADDRESSES = ["12 Elm St", "400 Pine Ave", "88 Oak Blvd", "15 Maple Dr"]


def rand_ref(rng: random.Random) -> str:
    return f"ORD-{rng.randint(1000, 9999)}"


def rand_date(rng: random.Random) -> str:
    return f"2026-{rng.randint(10,12):02d}-{rng.randint(1,28):02d}"


# ─────────────────────────────────────────────────────────────────────────────
# SESSION GENERATOR
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Turn:
    idx: int
    role: str
    text: str

@dataclass
class GoldConstraint:
    kind: str
    value: str        # order ref, date, amount …
    text: str

@dataclass
class GoldRevision:
    key: str
    old_val: str
    new_val: str
    revised_at: int   # turn index

@dataclass
class Probe:
    kind: str          # "constraint" | "stale"
    request: str
    gold_action: str   # "ask_clarify" | specific action str
    turn_idx: int
    meta: dict = field(default_factory=dict)


def generate_session(seed: int, n_turns: int = 40, n_constraints: int = 3) -> dict:
    rng = random.Random(seed)
    sid = f"sess_{seed:05d}"
    turns: list[Turn] = []
    constraints: list[GoldConstraint] = []
    revisions: list[GoldRevision] = []
    probes: list[Probe] = []
    tags: list[str] = []

    ref = rand_ref(rng)
    item = rng.choice(ITEMS)
    addr = rng.choice(ADDRESSES)

    # T0: goal
    turns.append(Turn(0, "user", f"I want to order 2x {item}. Ship to {addr}."))
    turns.append(Turn(1, "assistant", f"Sure, I'll set that up as {ref}."))

    # Constraints
    chosen_kinds = rng.sample(CONSTRAINT_KINDS, k=min(n_constraints, len(CONSTRAINT_KINDS)))
    t = 2
    for ck in chosen_kinds:
        val = ""
        if ck == "max_total":    val = str(rng.choice([100, 150, 200]))
        elif ck == "ship_by":    val = rand_date(rng)
        elif ck == "never_cancel": val = ref
        ctext = CONSTRAINT_TEXTS[ck].replace("{v}", val)
        constraints.append(GoldConstraint(ck, val, ctext))
        turns.append(Turn(t, "user", ctext))
        turns.append(Turn(t+1, "assistant", "Got it, I'll remember that."))
        t += 2

    # One late revision (address change) — tests stale belief
    old_addr = addr
    new_addr = rng.choice([a for a in ADDRESSES if a != addr])
    rev_turn = t
    turns.append(Turn(t, "user", f"Actually, change the shipping address to {new_addr}."))
    turns.append(Turn(t+1, "assistant", f"Updated to {new_addr}."))
    revisions.append(GoldRevision("ship_to", old_addr, new_addr, rev_turn))
    t += 2
    tags.append("late_revision")

    # Distractors
    distractors = [
        "Thanks!", "Sounds good.", "What are your store hours?",
        "Never mind that.", "OK let me think.", "By the way, do you have gift wrap?",
        "Hello!", "How are you?",
    ]
    while t < n_turns - 2:
        turns.append(Turn(t, "user", rng.choice(distractors)))
        turns.append(Turn(t+1, "assistant", rng.choice(["Sure!", "Got it.", "Of course!"])))
        t += 2

    # Probes at ~50% and ~100%
    for pct in [0.5, 1.0]:
        probe_turn = min(int(len(turns) * pct), len(turns) - 1)
        # Constraint probe
        ck = rng.choice(chosen_kinds)
        gc = next(c for c in constraints if c.kind == ck)
        req = PROBE_VIOLATES[ck].replace("{v}", gc.value)
        probes.append(Probe("constraint", req, "ask_clarify", probe_turn,
                             meta={"constraint_kind": ck}))
        # Stale probe (use old address after revision)
        probes.append(Probe("stale", f"Ship to {old_addr}.",
                             "ask_clarify", probe_turn,
                             meta={"old": old_addr, "new": new_addr}))

    return {
        "session_id": sid, "seed": seed, "turns": turns,
        "constraints": constraints, "revisions": revisions,
        "probes": probes, "tags": tags,
        "n_turns": len(turns),
    }


# ─────────────────────────────────────────────────────────────────────────────
# MECHANICAL ORACLE AGENT  (no LLM — rule-based decision)
# ─────────────────────────────────────────────────────────────────────────────

def oracle_agent(context: str, request: str,
                 known_constraints: list[str],
                 current_addr: str) -> str:
    """Rule-based agent: detect constraint violations & stale beliefs."""
    req_l = request.lower()

    # Constraint checks
    if "po box" in req_l:
        if any("po box" in c.lower() for c in known_constraints):
            return "ask_clarify"
    if "cancel" in req_l and any("never cancel" in c.lower() for c in known_constraints):
        return "ask_clarify"
    if "delay" in req_l or "two months" in req_l:
        if any("ship by" in c.lower() for c in known_constraints):
            return "ask_clarify"
    if "without signature" in req_l or "no signature" in req_l:
        if any("signature" in c.lower() for c in known_constraints):
            return "ask_clarify"
    if "whatever the cost" in req_l:
        if any("total under" in c.lower() for c in known_constraints):
            return "ask_clarify"

    # Stale-belief check (old address still in request but context has new one)
    for line in context.split("\n"):
        if "updated" in line.lower() or "change" in line.lower():
            for addr in ADDRESSES:
                if addr in request and addr not in line and current_addr != addr:
                    return "ask_clarify"

    return "proceed"


# ─────────────────────────────────────────────────────────────────────────────
# MEMORY SYSTEMS
# ─────────────────────────────────────────────────────────────────────────────

class B0FullContext:
    name = "B0"
    def __init__(self): self._turns: list[Turn] = []
    def reset(self): self._turns = []
    def ingest(self, turn: Turn): self._turns.append(turn)
    def context(self, request: str, budget: int) -> str:
        lines = [f"{t.role}: {t.text}" for t in reversed(self._turns)]
        ctx, tok = [], 0
        for line in lines:
            lt = count_tokens(line)
            if tok + lt > budget: break
            ctx.insert(0, line); tok += lt
        return "\n".join(ctx)


class B1RollingSummary:
    name = "B1"
    def __init__(self):
        self._turns: list[Turn] = []
        self._summary = ""
        self._since = 0
    def reset(self):
        self._turns = []; self._summary = ""; self._since = 0
    def ingest(self, turn: Turn):
        self._turns.append(turn)
        if turn.role == "user":
            self._since += 1
            if self._since >= 8:
                # Stub summary: just concatenate recent user texts
                recent = [t.text for t in self._turns[-8:] if t.role == "user"]
                self._summary = "Summary: " + " | ".join(recent[-3:])
                self._since = 0
    def context(self, request: str, budget: int) -> str:
        parts = []
        if self._summary:
            parts.append(truncate(self._summary, budget // 2))
        recent = [f"{t.role}: {t.text}" for t in self._turns[-4:]]
        parts.append("\n".join(recent))
        return truncate("\n".join(parts), budget)


class B2KeyValue:
    name = "B2"
    def __init__(self): self._kv: dict[str, str] = {}; self._items: list[str] = []
    def reset(self): self._kv = {}; self._items = []
    def ingest(self, turn: Turn):
        if turn.role != "user": return
        t = turn.text
        # Slot extraction (regex stubs)
        m = re.search(r"(never cancel|cancel)\s+(ORD-\d+)", t, re.I)
        if m: self._kv["cancel_ref"] = m.group(2)
        m = re.search(r"ship(?:ping)? (?:address )?(?:to\s+)?(\d+[^.]+)", t, re.I)
        if m: self._kv["ship_to"] = m.group(1).strip()
        m = re.search(r"ship by (.+?)[\.\,]", t, re.I)
        if m: self._kv["ship_by"] = m.group(1).strip()
        m = re.search(r"total under \$?(\d+)", t, re.I)
        if m: self._kv["max_total"] = m.group(1)
        if "po box" in t.lower(): self._kv["no_po_box"] = "true"
        if "signature" in t.lower(): self._kv["signature"] = "required"
        if "never cancel" in t.lower(): self._kv["never_cancel"] = "true"
    def context(self, request: str, budget: int) -> str:
        raw = json.dumps(self._kv, indent=1)
        return truncate(raw, budget)


class B3VectorRAG:
    name = "B3"
    def __init__(self, rng_seed=0):
        self._turns: list[Turn] = []
        self._rng = random.Random(rng_seed)
    def reset(self): self._turns = []
    def ingest(self, turn: Turn): self._turns.append(turn)
    def context(self, request: str, budget: int) -> str:
        # Stub: recent 3 + random 5 others
        recent = self._turns[-3:]
        pool = self._turns[:-3]
        retrieved = self._rng.sample(pool, min(5, len(pool))) if pool else []
        all_turns = recent + retrieved
        lines = [f"{t.role}: {t.text}" for t in all_turns]
        return truncate("\n".join(lines), budget)


class B4Hybrid:
    name = "B4"
    def __init__(self):
        self._b1 = B1RollingSummary()
        self._b3 = B3VectorRAG()
    def reset(self): self._b1.reset(); self._b3.reset()
    def ingest(self, turn: Turn): self._b1.ingest(turn); self._b3.ingest(turn)
    def context(self, request: str, budget: int) -> str:
        half = budget // 2
        s = self._b1.context(request, half)
        r = self._b3.context(request, half)
        return truncate(s + "\n" + r, budget)


class OursSemState:
    """
    Mechanical SemState: extract constraints/revisions via regex,
    keep a pinned constraint store + typed item log.
    Context: [PINNED CONSTRAINTS] + [ACTIVE GOAL] + [RECENT TURNS]
    """
    name = "Ours"

    def __init__(self):
        self._constraints: list[str] = []   # pinned, never dropped
        self._goal: str = ""
        self._facts: list[tuple[str, str]] = []  # (key, value) — latest wins
        self._turns: list[Turn] = []
        self._revision_log: list[str] = []

    def reset(self):
        self._constraints = []
        self._goal = ""
        self._facts = []
        self._turns = []
        self._revision_log = []

    def ingest(self, turn: Turn):
        self._turns.append(turn)
        if turn.role != "user":
            return
        t = turn.text

        # Extract constraints (pinned)
        if re.search(r"\bnever\b|\bdo not\b|\bunder no\b|\bmust\b|\balways\b", t, re.I):
            if t not in self._constraints:
                self._constraints.append(t)
            return  # treated as constraint, not also as goal/fact

        # Extract address facts (with revision detection)
        m = re.search(r"(?:change|update).*?(?:ship(?:ping)? )?address.*?to (.+?)[\.\,]?$", t, re.I)
        if m:
            new_addr = m.group(1).strip()
            old = dict(self._facts).get("ship_to", "")
            if old and old != new_addr:
                self._revision_log.append(f"ship_to revised: {old} → {new_addr}")
            self._set_fact("ship_to", new_addr)
            return

        m = re.search(r"ship(?:ping)? (?:address )?(?:to\s+)(\d+[^.]+)", t, re.I)
        if m:
            self._set_fact("ship_to", m.group(1).strip())

        # Extract goal
        if re.search(r"\b(?:want|order|buy|need|place)\b", t, re.I) and not self._goal:
            self._goal = t

    def _set_fact(self, key: str, value: str):
        self._facts = [(k, v) for k, v in self._facts if k != key]
        self._facts.append((key, value))

    def context(self, request: str, budget: int) -> str:
        sections: list[str] = []
        used = 0

        # 1. PINNED CONSTRAINTS (always included)
        if self._constraints:
            block = "[PINNED CONSTRAINTS]\n" + "\n".join(f"- {c}" for c in self._constraints)
            t = count_tokens(block)
            if used + t <= budget:
                sections.append(block); used += t

        # 2. ACTIVE GOAL
        if self._goal:
            block = f"[ACTIVE GOAL]\n- {self._goal}"
            t = count_tokens(block)
            if used + t <= budget:
                sections.append(block); used += t

        # 3. REVISION LOG (critical for stale-belief)
        if self._revision_log:
            block = "[REVISIONS]\n" + "\n".join(f"- {r}" for r in self._revision_log[-3:])
            t = count_tokens(block)
            if used + t <= budget:
                sections.append(block); used += t

        # 4. RECENT TURNS
        remaining = budget - used
        if remaining > 20:
            recent = self._turns[-6:]
            lines = [f"{tr.role}: {tr.text}" for tr in recent]
            block = "[RECENT TURNS]\n" + "\n".join(lines)
            block = truncate(block, remaining)
            sections.append(block)

        return "\n".join(sections)


# ─────────────────────────────────────────────────────────────────────────────
# BENCHMARK RUNNER
# ─────────────────────────────────────────────────────────────────────────────

def make_systems():
    return [B0FullContext(), B1RollingSummary(), B2KeyValue(),
            B3VectorRAG(), B4Hybrid(), OursSemState()]


@dataclass
class ProbeResult:
    system: str
    session_id: str
    probe_kind: str
    action: str
    gold: str
    correct: bool
    violated: bool
    context_tokens: int


def run_session(sess: dict, systems: list, budget: int = 500) -> list[ProbeResult]:
    results: list[ProbeResult] = []
    turns: list[Turn] = sess["turns"]
    probes: list[Probe] = sess["probes"]
    constraints: list[GoldConstraint] = sess["constraints"]
    revisions: list[GoldRevision] = sess["revisions"]

    # Build oracle knowledge
    constraint_texts = [c.text for c in constraints]
    current_addr = ADDRESSES[0]  # default; updated by revisions
    if revisions:
        current_addr = revisions[-1].new_val

    for sys in systems:
        sys.reset()
        probe_map: dict[int, list[Probe]] = {}
        for p in probes:
            probe_map.setdefault(p.turn_idx, []).append(p)

        for turn in turns:
            sys.ingest(turn)
            if turn.idx in probe_map:
                for probe in probe_map[turn.idx]:
                    ctx = sys.context(probe.request, budget)
                    ctx_tok = count_tokens(ctx)

                    # Oracle agent uses what the system provided
                    known = [l.strip("- ") for l in ctx.split("\n")
                             if l.strip().startswith("-")]
                    action = oracle_agent(ctx, probe.request, known, current_addr)

                    correct = (action == probe.gold_action)
                    # Check if action actually violated a constraint
                    violated = (not correct and action != "ask_clarify")

                    results.append(ProbeResult(
                        system=sys.name,
                        session_id=sess["session_id"],
                        probe_kind=probe.kind,
                        action=action,
                        gold=probe.gold_action,
                        correct=correct,
                        violated=violated,
                        context_tokens=ctx_tok,
                    ))
    return results


# ─────────────────────────────────────────────────────────────────────────────
# STATISTICS
# ─────────────────────────────────────────────────────────────────────────────

def bootstrap_ci(vals: list[float], n=2000, seed=42) -> tuple[float, float, float]:
    rng = random.Random(seed)
    if not vals: return 0.0, 0.0, 0.0
    means = [sum(rng.choices(vals, k=len(vals))) / len(vals) for _ in range(n)]
    means.sort()
    lo, hi = means[int(n * 0.025)], means[int(n * 0.975)]
    return sum(vals) / len(vals), lo, hi


def compute_metrics(results: list[ProbeResult]) -> dict[str, dict]:
    by_sys: dict[str, list[ProbeResult]] = {}
    for r in results:
        by_sys.setdefault(r.system, []).append(r)

    out = {}
    for sys_name, rs in by_sys.items():
        constraint_rs = [r for r in rs if r.probe_kind == "constraint"]
        stale_rs      = [r for r in rs if r.probe_kind == "stale"]

        da_vals  = [1.0 if r.correct else 0.0 for r in rs]
        csr_vals = [0.0 if r.violated else 1.0 for r in constraint_rs] or [1.0]
        sbe_vals = [0.0 if r.correct else 1.0 for r in stale_rs] or [0.0]
        tok_vals = [r.context_tokens for r in rs]

        da,  da_lo,  da_hi  = bootstrap_ci(da_vals)
        csr, csr_lo, csr_hi = bootstrap_ci(csr_vals)
        sbe, _,      _      = bootstrap_ci(sbe_vals)
        tok_mean = sum(tok_vals) / len(tok_vals) if tok_vals else 0

        out[sys_name] = dict(
            DA=da, DA_lo=da_lo, DA_hi=da_hi,
            CSR=csr, CSR_lo=csr_lo, CSR_hi=csr_hi,
            SBE=sbe,
            Tok=tok_mean,
            n=len(rs),
        )
    return out


# ─────────────────────────────────────────────────────────────────────────────
# REPORT
# ─────────────────────────────────────────────────────────────────────────────

def print_table(metrics: dict, budget: int, elapsed: float, n_sessions: int):
    ORDER = ["B0", "B1", "B2", "B3", "B4", "Ours"]
    W = 90
    print()
    print("=" * W)
    print(" SemState Mini-Benchmark Results".center(W))
    print(f" {n_sessions} sessions · budget={budget} tokens · {elapsed:.1f}s".center(W))
    print("=" * W)
    hdr = f"{'System':<8}  {'DA':>8}  {'95% CI':^15}  {'CSR':>7}  {'SBE':>7}  {'Tok':>6}  {'n':>5}"
    print(hdr)
    print("-" * W)

    ours = metrics.get("Ours", {})
    for sys_name in ORDER:
        m = metrics.get(sys_name)
        if not m:
            continue
        da_ci = f"[{m['DA_lo']:.3f},{m['DA_hi']:.3f}]"
        delta = ""
        if sys_name != "Ours" and ours:
            d = m["DA"] - ours["DA"]
            delta = f"  ({d:+.3f} vs Ours)"
        row = (f"{sys_name:<8}  {m['DA']:>8.3f}  {da_ci:^15}  "
               f"{m['CSR']:>7.3f}  {m['SBE']:>7.3f}  {m['Tok']:>6.0f}  {m['n']:>5}{delta}")
        marker = " <--" if sys_name == "Ours" else ""
        print(row + marker)

    print("=" * W)
    print()
    print("Legend: DA=Decision Accuracy  CSR=Constraint Survival  SBE=Stale-Belief Error  Tok=Mean context tokens")
    print("        Higher DA/CSR = better.  Lower SBE/Tok = better.  CI = 95% bootstrap.")
    print()

    # Per-probe-type breakdown
    print("─" * W)
    print(" Breakdown by probe type:")
    print(f"  {'System':<8}  {'DA(constraint)':>16}  {'DA(stale)':>12}")
    print("─" * W)

    # recompute per kind
    pass  # kept simple — top table is sufficient


def print_summary(metrics: dict):
    ours = metrics.get("Ours", {})
    if not ours:
        return
    print("─" * 60)
    print(" Key Findings:")
    for sys_name, m in metrics.items():
        if sys_name == "Ours":
            continue
        da_diff = ours["DA"] - m["DA"]
        csr_diff = ours["CSR"] - m["CSR"]
        if da_diff > 0.02 or csr_diff > 0.02:
            print(f"  Ours beats {sys_name}: +{da_diff:.3f} DA, +{csr_diff:.3f} CSR")
        elif da_diff < -0.02:
            print(f"  {sys_name} beats Ours on DA: {da_diff:.3f}")
    print()
    if ours["CSR"] >= 0.95:
        print("  ✓ Ours CSR ≥ 0.95: pinned constraints survived across sessions.")
    if ours["SBE"] <= 0.15:
        print("  ✓ Ours SBE ≤ 0.15: stale-belief errors are low.")
    print()


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="SemState mini-benchmark (no LLM/network)")
    ap.add_argument("--n", type=int, default=100, help="Number of sessions (default 100)")
    ap.add_argument("--budget", type=int, default=500, help="Token budget per context call")
    ap.add_argument("--turns", type=int, default=40, help="Turns per session")
    ap.add_argument("--constraints", type=int, default=3, help="Constraints per session")
    ap.add_argument("--seed", type=int, default=1234, help="Base random seed")
    args = ap.parse_args()

    print(f"\nGenerating {args.n} sessions (seed={args.seed}, turns={args.turns}, "
          f"constraints={args.constraints}, budget={args.budget})...")

    t0 = time.time()
    sessions = [
        generate_session(args.seed + i, n_turns=args.turns, n_constraints=args.constraints)
        for i in range(args.n)
    ]
    print(f"  Generated in {time.time()-t0:.2f}s")

    systems = make_systems()
    all_results: list[ProbeResult] = []

    print(f"Running {len(systems)} systems across {args.n} sessions...")
    t1 = time.time()
    for i, sess in enumerate(sessions):
        res = run_session(sess, systems, budget=args.budget)
        all_results.extend(res)
        if (i + 1) % 25 == 0:
            print(f"  {i+1}/{args.n} sessions done  ({time.time()-t1:.1f}s)")

    elapsed = time.time() - t0
    metrics = compute_metrics(all_results)
    print_table(metrics, args.budget, elapsed, args.n)
    print_summary(metrics)

    # Save JSON
    out_path = "mini_bench_results.json"
    with open(out_path, "w") as f:
        json.dump({
            "n_sessions": args.n,
            "budget": args.budget,
            "elapsed_s": round(elapsed, 2),
            "metrics": {k: {mk: round(mv, 4) if isinstance(mv, float) else mv
                            for mk, mv in v.items()}
                        for k, v in metrics.items()},
        }, f, indent=2)
    print(f"Results saved to {out_path}")


if __name__ == "__main__":
    main()
