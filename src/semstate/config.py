"""Pydantic configuration models for SemState.

Loads from YAML config files with validation. All tunable parameters
are centralized here for reproducibility.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class EmbedderConfig(BaseModel):
    """Embedding model configuration."""
    id: str = "BAAI/bge-small-en-v1.5"
    normalize: bool = True


class NLIConfig(BaseModel):
    """NLI cross-encoder configuration."""
    id: str = "cross-encoder/nli-deberta-v3-small"


class LLMModelConfig(BaseModel):
    """Configuration for a single LLM role."""
    model: str = "claude-3-haiku-20240307"
    temperature: float = 0.0


class LLMConfig(BaseModel):
    """LLM configurations for different roles."""
    agent: LLMModelConfig = Field(default_factory=LLMModelConfig)
    extractor: LLMModelConfig = Field(default_factory=LLMModelConfig)
    summarizer: LLMModelConfig = Field(default_factory=LLMModelConfig)
    judge_l3: LLMModelConfig = Field(default_factory=LLMModelConfig)


class ModelsConfig(BaseModel):
    """All model configurations."""
    embedder: EmbedderConfig = Field(default_factory=EmbedderConfig)
    nli: NLIConfig = Field(default_factory=NLIConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    cache_path: str = "results/llm_cache.sqlite"


class DiffThresholds(BaseModel):
    """Thresholds for the semantic diff cascade layers."""
    t_add: float = 0.35    # L1: below this cosine → added
    t_dup: float = 0.95    # L1: above this cosine → redundant
    t_con: float = 0.70    # L2: NLI contradiction threshold
    t_ent: float = 0.80    # L2: NLI entailment threshold
    t_low: float = 0.60    # L2: below this → escalate to L3
    t_rev: float = 0.60    # L2: cosine threshold for revised
    tau_conflict: float = 0.75  # conflict confidence threshold


class AssemblerWeights(BaseModel):
    """Weights for the context assembler scoring function."""
    sim: float = 0.5
    rec: float = 0.3
    imp: float = 0.2


class SemStateConfig(BaseModel):
    """Configuration for the SemState system."""
    k: int = 5                          # top-k candidates for diff
    recent_window: int = 8              # recent turns always included
    compact_trigger_frac: float = 0.60  # trigger compaction threshold
    cluster_cosine: float = 0.85        # agglomerative clustering threshold
    assembler_weights: AssemblerWeights = Field(default_factory=AssemblerWeights)
    recency_tau_turns: int = 30         # recency decay parameter
    diff: DiffThresholds = Field(default_factory=DiffThresholds)


class DataConfig(BaseModel):
    """Data paths and split configuration."""
    synthetic_dir: str = "data/synthetic"
    realistic_dir: str = "data/realistic"
    split: str = "test"


class B1Config(BaseModel):
    """B1 baseline (rolling summary) configuration."""
    every_k_user_turns: int = 10


class B3Config(BaseModel):
    """B3 baseline (vector RAG) configuration."""
    top_k_turns: int = 8
    always_recent: int = 3


class B4Config(BaseModel):
    """B4 baseline (hybrid) configuration."""
    split: list[float] = Field(default_factory=lambda: [0.4, 0.2, 0.4])


class BaselinesConfig(BaseModel):
    """All baseline configurations."""
    b1: B1Config = Field(default_factory=B1Config)
    b3: B3Config = Field(default_factory=B3Config)
    b4: B4Config = Field(default_factory=B4Config)


class TuningGridConfig(BaseModel):
    """Grid search configuration for dev tuning."""
    t_add: list[float] = Field(default_factory=lambda: [0.35])
    t_dup: list[float] = Field(default_factory=lambda: [0.95])
    t_con: list[float] = Field(default_factory=lambda: [0.70])
    t_ent: list[float] = Field(default_factory=lambda: [0.80])
    t_low: list[float] = Field(default_factory=lambda: [0.60])
    t_rev: list[float] = Field(default_factory=lambda: [0.60])
    tau_conflict: list[float] = Field(default_factory=lambda: [0.75])


class TuningConfig(BaseModel):
    """Threshold tuning configuration."""
    grid: TuningGridConfig = Field(default_factory=TuningGridConfig)
    objective: str = "macro_f1"
    tiebreak: str = "fewer_l3_calls"


class Config(BaseModel):
    """Top-level configuration for a SemState run."""
    run_id: str = "default"
    seed: int = 1234
    data: DataConfig = Field(default_factory=DataConfig)
    budget_tokens: list[int] = Field(default_factory=lambda: [500, 1000, 2000, 4000])
    default_budget: int = 2000
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    semstate: SemStateConfig = Field(default_factory=SemStateConfig)
    baselines: BaselinesConfig = Field(default_factory=BaselinesConfig)
    systems: list[str] = Field(default_factory=lambda: ["B0", "B1", "B2", "B3", "B4", "Ours"])
    ablations: list[str] = Field(default_factory=list)
    tuning: TuningConfig | None = None

    @classmethod
    def from_yaml(cls, path: str | Path) -> Config:
        """Load configuration from a YAML file."""
        with open(path) as f:
            data = yaml.safe_load(f)
        return cls.model_validate(data)

    def to_yaml(self, path: str | Path) -> None:
        """Save configuration to a YAML file."""
        with open(path, "w") as f:
            yaml.dump(
                self.model_dump(exclude_none=True),
                f,
                default_flow_style=False,
                sort_keys=False,
            )
