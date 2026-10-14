"""Tests for the session generator."""

from semstate.bench.generator import generate_session, generate_dataset, split_dataset


class TestGeneratorDeterminism:
    def test_same_seed_same_output(self):
        """Same seed must produce byte-identical sessions."""
        s1 = generate_session(seed=42, n_turns=20)
        s2 = generate_session(seed=42, n_turns=20)

        assert s1.session_id == s2.session_id
        assert len(s1.turns) == len(s2.turns)
        for t1, t2 in zip(s1.turns, s2.turns):
            assert t1["text"] == t2["text"]
            assert t1["role"] == t2["role"]

    def test_different_seed_different_output(self):
        s1 = generate_session(seed=42, n_turns=20)
        s2 = generate_session(seed=43, n_turns=20)
        assert s1.session_id != s2.session_id


class TestGeneratorContent:
    def test_has_turns(self):
        s = generate_session(seed=1, n_turns=20)
        assert len(s.turns) > 0

    def test_has_gold_items(self):
        s = generate_session(seed=1, n_turns=20, n_constraints=3)
        assert len(s.gold_items) > 0

    def test_has_probes(self):
        s = generate_session(seed=1, n_turns=20, n_constraints=2)
        assert len(s.probes) > 0

    def test_gold_timeline_consistent(self):
        """No active item should be superseded before creation."""
        s = generate_session(seed=1, n_turns=50, n_constraints=3)
        for gi in s.gold_items:
            if gi.superseded_at is not None:
                assert gi.superseded_at >= gi.active_from

    def test_has_tags(self):
        s = generate_session(seed=1, n_turns=50, n_constraints=3, near_dup_pairs=1)
        assert len(s.tags) > 0


class TestDataset:
    def test_generate_small_dataset(self):
        sessions = generate_dataset(base_seed=1, n_sessions=10)
        assert len(sessions) == 10

    def test_split(self):
        sessions = generate_dataset(base_seed=1, n_sessions=30)
        dev, test = split_dataset(sessions)
        assert len(dev) + len(test) == 30
        assert len(dev) > 0
        assert len(test) > 0
