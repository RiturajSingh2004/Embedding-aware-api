"""L2: NLI entailment/contradiction (moderate cost).

PLAN.md section 7.2 — L2 rules:
- Score (premise=target, hypothesis=candidate) and the reverse.
- p_c >= t_con (0.70) in either direction → contradicted (conf = p_c)
- p_e >= t_ent (0.80) in BOTH directions → redundant (conf = min of two)
- Max class prob < t_low (0.60) → escalate to L3
- Otherwise: neutral/one-way entailment with cos >= t_rev (0.60) → revised; else added
"""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np

from semstate.diff.l1_embed import cosine_similarity
from semstate.types import DiffResult, DiffType, Item, ItemCandidate


class NLIModel(Protocol):
    """Protocol for NLI cross-encoder models."""

    def predict(self, pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
        """Predict NLI labels for sentence pairs.

        Returns list of dicts with keys 'entailment', 'neutral', 'contradiction'
        and float probability values.
        """
        ...


class StubNLIModel:
    """Stub NLI model for testing — returns neutral for everything."""

    def predict(self, pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
        return [
            {"entailment": 0.33, "neutral": 0.34, "contradiction": 0.33}
            for _ in pairs
        ]


class CrossEncoderNLI:
    """NLI model backed by a cross-encoder from sentence-transformers."""

    def __init__(self, model_id: str = "cross-encoder/nli-deberta-v3-small"):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        import torch

        self._tokenizer = AutoTokenizer.from_pretrained(model_id)
        self._model = AutoModelForSequenceClassification.from_pretrained(model_id)
        self._model.eval()

        # Read label mapping from config (do not hard-code per ADR)
        self._id2label = self._model.config.id2label

    def predict(self, pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
        import torch

        results = []
        for premise, hypothesis in pairs:
            inputs = self._tokenizer(
                premise, hypothesis,
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=True,
            )
            with torch.no_grad():
                outputs = self._model(**inputs)
                probs = torch.softmax(outputs.logits, dim=-1)[0].tolist()

            # Map model labels to standard keys
            label_probs: dict[str, float] = {}
            for idx, prob in enumerate(probs):
                label = self._id2label[idx].lower()
                if "entail" in label:
                    label_probs["entailment"] = prob
                elif "contra" in label:
                    label_probs["contradiction"] = prob
                else:
                    label_probs["neutral"] = prob

            # Ensure all keys present
            label_probs.setdefault("entailment", 0.0)
            label_probs.setdefault("neutral", 0.0)
            label_probs.setdefault("contradiction", 0.0)
            results.append(label_probs)

        return results


def run(
    candidate: ItemCandidate,
    targets: list[Item],
    nli_model: NLIModel,
    candidate_vec: np.ndarray | None = None,
    target_vecs: dict[str, np.ndarray] | None = None,
    t_con: float = 0.70,
    t_ent: float = 0.80,
    t_low: float = 0.60,
    t_rev: float = 0.60,
) -> DiffResult | None:
    """Run L2 NLI comparison.

    Returns DiffResult if resolved, None to escalate.
    """
    if not targets:
        return DiffResult(
            diff_type=DiffType.ADDED,
            target_item_id=None,
            confidence=1.0,
            layer="L2",
        )

    best_result: DiffResult | None = None
    best_score: float = -1.0

    for target in targets:
        # Score both directions
        pairs = [
            (target.text, candidate.text),   # forward
            (candidate.text, target.text),    # reverse
        ]
        scores = nli_model.predict(pairs)
        fwd = scores[0]
        rev = scores[1]

        p_c_fwd = fwd.get("contradiction", 0.0)
        p_c_rev = rev.get("contradiction", 0.0)
        p_c = max(p_c_fwd, p_c_rev)

        p_e_fwd = fwd.get("entailment", 0.0)
        p_e_rev = rev.get("entailment", 0.0)

        # Rule: contradiction
        if p_c >= t_con:
            if p_c > best_score:
                best_score = p_c
                best_result = DiffResult(
                    diff_type=DiffType.CONTRADICTED,
                    target_item_id=target.item_id,
                    confidence=p_c,
                    layer="L2",
                )
            continue

        # Rule: mutual entailment → redundant
        if p_e_fwd >= t_ent and p_e_rev >= t_ent:
            conf = min(p_e_fwd, p_e_rev)
            if conf > best_score:
                best_score = conf
                best_result = DiffResult(
                    diff_type=DiffType.REDUNDANT,
                    target_item_id=target.item_id,
                    confidence=conf,
                    layer="L2",
                )
            continue

        # Check max class prob for escalation
        max_prob = max(
            max(fwd.get("entailment", 0), fwd.get("neutral", 0), fwd.get("contradiction", 0)),
            max(rev.get("entailment", 0), rev.get("neutral", 0), rev.get("contradiction", 0)),
        )

        if max_prob < t_low:
            # Low confidence → escalate to L3
            continue

        # Otherwise: check for revised using cosine similarity
        cos_sim = 0.0
        if candidate_vec is not None and target_vecs and target.item_id in target_vecs:
            cos_sim = cosine_similarity(candidate_vec, target_vecs[target.item_id])

        if cos_sim >= t_rev:
            if cos_sim > best_score:
                best_score = cos_sim
                best_result = DiffResult(
                    diff_type=DiffType.REVISED,
                    target_item_id=target.item_id,
                    confidence=cos_sim,
                    layer="L2",
                )
        else:
            # Low cosine → added (but keep looking for better matches)
            if best_result is None:
                best_result = DiffResult(
                    diff_type=DiffType.ADDED,
                    target_item_id=None,
                    confidence=0.5,
                    layer="L2",
                )

    return best_result
