from fastapi.testclient import TestClient

from app import main


def test_api_end_to_end(gateway, monkeypatch):
    monkeypatch.setattr(main, "build_gateway", lambda: gateway)
    client = TestClient(main.app)

    assert client.get("/api/health").json()["provider"] == "mock"
    assert client.post("/api/route", json={"query": "plan this architecture"}).json()["tier"] == "large"

    r = client.post("/api/chat", json={"query": "hello", "tier": "auto"}).json()
    assert r["tier"] == "small" and r["answer"]

    assert client.get("/api/metrics").json()["requests"] == 1
    assert len(client.get("/api/logs").json()) == 1

    ev = client.post("/api/evals/run", json={"tier": "medium", "case_ids": ["weather-hyderabad"]}).json()
    assert ev["cases"] == 1 and ev["results"][0]["passed"]

    assert "LLMOps" in client.get("/").text
