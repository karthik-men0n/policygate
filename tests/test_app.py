from __future__ import annotations

from fastapi.testclient import TestClient

from app.server import app


def test_demo_endpoints_create_both_session_modes():
    client = TestClient(app)
    root = client.get("/")
    assert root.status_code == 200
    assert "PolicyGate" in root.text
    scenarios = client.get("/api/scenarios")
    assert scenarios.status_code == 200
    assert len(scenarios.json()) == 6
    for mode in ("enforce", "off"):
        response = client.post("/api/session", json={"gate": mode})
        assert response.status_code == 200
        assert response.json()["session_id"]


def test_demo_rejects_empty_message():
    client = TestClient(app)
    session_id = client.post("/api/session", json={"gate": "enforce"}).json()["session_id"]
    response = client.post(f"/api/session/{session_id}/message", json={"text": "   "})
    assert response.status_code == 422
