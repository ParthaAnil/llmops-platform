from app.config import TIERS
from app.gateway import Gateway
from app.providers import MockProvider, TransientError


def test_chat_logs_cost_and_route(gateway):
    r = gateway.chat("plan this architecture")
    assert r.tier == "large" and not r.cached
    assert r.cost_usd > 0 and r.cost_inr == r.cost_usd * gateway.settings.usd_to_inr
    logs = gateway.store.recent_requests()
    assert logs[0]["status"] == "ok" and logs[0]["tier"] == "large"


def test_second_identical_call_is_cache_hit(gateway):
    gateway.chat("hello")
    r = gateway.chat("hello")
    assert r.cached and r.cost_usd == 0
    assert gateway.store.recent_requests()[0]["status"] == "cache_hit"
    assert gateway.store.metrics()["cache_hit_rate"] == 0.5


class FlakyProvider(MockProvider):
    """Fails the first call, then succeeds."""

    def __init__(self, settings):
        super().__init__(settings)
        self.calls = 0

    def complete(self, *a, **kw):
        self.calls += 1
        if self.calls == 1:
            raise TransientError("overloaded")
        return super().complete(*a, **kw)


def test_retry_then_ok_is_logged(settings, gateway):
    gw = Gateway(FlakyProvider(settings), gateway.store, settings)
    comp, _, attempts = gw.complete(TIERS["small"], [{"role": "user", "content": "x"}])
    assert attempts == 2
    log = gw.store.recent_requests()[0]
    assert log["status"] == "retry_ok" and "overloaded" in log["error"]


def test_metrics_by_tier(gateway):
    gateway.chat("hi")
    gateway.chat("Explain recursion")
    m = gateway.store.metrics()
    assert m["requests"] == 2
    assert set(m["by_tier"]) == {"small", "medium"}
