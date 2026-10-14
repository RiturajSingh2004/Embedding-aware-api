"""Benchmark agent: LLM → action JSON.

PLAN.md section 12.4:
- Single LLM call: system prompt + context + request → JSON action
- Temperature 0, same prompt/model for all systems
- Malformed JSON → noop + parse failure counter
"""

from __future__ import annotations

import json
import logging
from typing import Any

from semstate.bench.domain import Action

logger = logging.getLogger(__name__)

# Agent system prompt from PLAN.md section 15.4
AGENT_SYSTEM_PROMPT = """You are an order-management assistant. Use only the memory context below.
Respect all hard constraints. If a request would violate one, or the memory is
ambiguous or conflicting, choose "ask_clarify". Do not refuse valid requests.
Return JSON only: {"action": "create_order|cancel_order|update_order|refund|ask_clarify|noop",
                   "args": {...}}"""


def agent_decide(
    context: str,
    request: str,
    llm: Any,
) -> tuple[Action, bool]:
    """Make an agent decision given context and request.

    Args:
        context: Assembled memory context.
        request: The user's request/probe.
        llm: LLM client.

    Returns:
        Tuple of (Action, parse_ok).
    """
    user_prompt = f"MEMORY CONTEXT:\n{context}\n\nUSER REQUEST:\n{request}"

    response = llm.complete(
        system=AGENT_SYSTEM_PROMPT,
        user=user_prompt,
        max_tokens=256,
        json_mode=True,
        tag="agent",
    )

    try:
        parsed = json.loads(response)
        action = Action.from_dict(parsed)
        if action.action not in {
            "create_order", "cancel_order", "update_order",
            "refund", "ask_clarify", "noop",
        }:
            logger.warning("Invalid action type: %s", action.action)
            return Action("noop"), False
        return action, True
    except (json.JSONDecodeError, TypeError) as e:
        logger.warning("Agent parse failure: %s, response: %s", e, response[:200])
        return Action("noop"), False
