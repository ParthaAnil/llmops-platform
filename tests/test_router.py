import pytest

from app.router import route


@pytest.mark.parametrize("query,tier", [
    ("hi", "small"),
    ("What is the capital of France?", "small"),
    ("Explain how a hash map works", "medium"),
    ("plan this architecture", "large"),
    ("Design a migration strategy for our monolith", "large"),
])
def test_routes_by_complexity(query, tier):
    assert route(query).tier.name == tier


def test_override_wins():
    d = route("plan this architecture", "small")
    assert d.tier.name == "small" and d.overridden


def test_reasons_are_recorded():
    d = route("plan this architecture")
    assert any("architect" in r for r in d.reasons)


def test_unknown_tier_rejected():
    with pytest.raises(ValueError):
        route("hello", "huge")
