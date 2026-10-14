"""Shared test fixtures for SemState test suite."""

import pytest

from semstate.core.store import EventStore
from semstate.index.embedder import StubEmbedder
from semstate.llm import CachedLLM, StubLLMClient


@pytest.fixture
def store():
    """In-memory EventStore for testing."""
    s = EventStore(":memory:")
    s.create_session("test_session")
    return s


@pytest.fixture
def stub_llm():
    """Stub LLM client (returns empty JSON)."""
    return StubLLMClient()


@pytest.fixture
def cached_llm(stub_llm):
    """CachedLLM wrapping a stub client (no disk cache)."""
    return CachedLLM(stub_llm)


@pytest.fixture
def stub_embedder():
    """Stub embedder (deterministic pseudo-embeddings)."""
    return StubEmbedder()
