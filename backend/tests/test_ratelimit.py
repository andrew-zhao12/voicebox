"""Tests for the token buckets, the rate-limit middleware and the body caps."""

import io
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
from starlette.testclient import TestClient

from backend.auth.principal import KeyLimits, Principal
from backend.auth.ratelimit import RateLimited, RateLimiter
from backend.tests.security_testapp import build_test_app

MIB = 1024 * 1024


def bearer(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"}


def test_bucket_math_with_a_fake_clock():
    now = [0.0]
    limiter = RateLimiter(clock=lambda: now[0])

    for _ in range(60):
        assert limiter.charge("k", limit=60).allowed
    denied = limiter.charge("k", limit=60)
    assert not denied.allowed
    assert denied.retry_after_s == 1
    assert denied.remaining == 0

    now[0] += 1.0  # refills one token per second at 60/min
    assert limiter.charge("k", limit=60).allowed
    assert not limiter.charge("k", limit=60).allowed

    headers = RateLimiter.headers_for(denied)
    assert headers["RateLimit-Limit"] == "60"
    assert headers["Retry-After"] == "1"


def test_cost_above_capacity_is_rejected_with_a_refill_estimate():
    limiter = RateLimiter()
    decision = limiter.charge("k", limit=60, cost=120)
    assert not decision.allowed
    assert decision.retry_after_s == math.ceil(120 / (60 / 60))


def test_unlimited_and_disabled_limiters_always_allow():
    assert RateLimiter().charge("k", limit=None, cost=10**9).allowed
    off = RateLimiter(enabled=False)
    assert off.charge("k", limit=1).allowed
    assert off.charge("k", limit=1).allowed
    assert RateLimiter.headers_for(off.charge("k", limit=1)) == {}


def test_charge_or_raise_uses_the_principal_limits():
    limiter = RateLimiter()
    principal = Principal("app", "client", "header", KeyLimits.defaults_for("client").merged({"inference": 1}))
    limiter.charge_or_raise(principal, "inference")
    with pytest.raises(RateLimited) as excinfo:
        limiter.charge_or_raise(principal, "inference")
    assert excinfo.value.status_code == 429
    assert "Retry-After" in excinfo.value.headers


def test_sweep_drops_idle_buckets_and_caps_the_table():
    now = [0.0]
    limiter = RateLimiter(clock=lambda: now[0], idle_s=10, max_buckets=3)
    for i in range(5):
        limiter.charge(f"k{i}", limit=10)
    assert len(limiter._buckets) <= 3
    now[0] += 11
    limiter.sweep()
    assert limiter._buckets == {}


def event_principal(key_id="app", limit=60):
    return Principal(
        key_id,
        "client",
        "header",
        KeyLimits.defaults_for("client").merged({"websocket_events": limit}),
    )


def test_event_budget_has_two_second_burst_and_rejections_do_not_consume_refill():
    now = [0.0]
    limiter = RateLimiter(clock=lambda: now[0])
    principal = event_principal()
    assert limiter.charge_principal(principal, "websocket_events").remaining == 1
    assert limiter.charge_principal(principal, "websocket_events").remaining == 0
    for _ in range(10):
        denied = limiter.charge_principal(principal, "websocket_events")
        assert not denied.allowed
        assert denied.retry_after_s == 1
    now[0] = 0.5
    assert not limiter.charge_principal(principal, "websocket_events").allowed
    now[0] = 1.0
    assert limiter.charge_principal(principal, "websocket_events").allowed
    assert not limiter.charge_principal(principal, "websocket_events").allowed
    now[0] = 100
    assert limiter.charge_principal(principal, "websocket_events").remaining == 1  # no unlimited idle credit


def test_event_budget_is_shared_by_key_and_independent_of_other_quotas():
    limiter = RateLimiter(clock=lambda: 0)
    principal = event_principal(limit=30)
    assert limiter.charge_principal(principal, "websocket_events").allowed
    same_key_token = replace(principal, via="token")
    assert not limiter.charge_principal(same_key_token, "websocket_events").allowed
    assert limiter.charge_principal(event_principal("another", 30), "websocket_events").allowed
    for dimension in ("requests", "inference", "uploads_bytes", "tts_chars"):
        assert limiter.charge_principal(principal, dimension).allowed


def test_event_table_never_evicts_depleted_budgets_under_identity_or_http_churn():
    now = [0.0]
    limiter = RateLimiter(clock=lambda: now[0], idle_s=0.1, max_buckets=2)
    for key in ("one", "two"):
        assert limiter.charge_principal(event_principal(key, 30), "websocket_events").allowed
    for index in range(20):
        assert not limiter.charge_principal(event_principal(f"new-{index}", 30), "websocket_events").allowed
        limiter.charge(f"ip-{index}", limit=1)
    now[0] = 1
    limiter.sweep()
    assert len(limiter._event_buckets) == 2  # ordinary idle expiry cannot reset these buckets
    assert not limiter.charge_principal(event_principal("one", 30), "websocket_events").allowed
    now[0] = 2
    limiter.sweep()
    assert limiter._event_buckets == {}
    assert limiter.charge_principal(event_principal("new", 30), "websocket_events").allowed


def test_event_charge_is_atomic_across_threads():
    limiter = RateLimiter(clock=lambda: 0)
    principal = event_principal(limit=600)  # burst20, with no clock refill

    def charge(_):
        try:
            limiter.charge_or_raise(principal, "websocket_events")
            return True
        except RateLimited:
            return False

    with ThreadPoolExecutor(max_workers=16) as pool:
        outcomes = list(pool.map(charge, range(200)))
    assert sum(outcomes) == 20
    assert len(limiter._event_buckets) == 1


def test_event_defaults_allow_continuous_audio_and_tokens_without_unbounded_burst():
    now = [0.0]
    limiter = RateLimiter(clock=lambda: now[0])
    principal = event_principal(limit=12_000)
    # 100 audio packets plus100 token/control messages per second for one minute.
    for frame in range(6000):
        now[0] = frame / 100
        assert limiter.charge_principal(principal, "websocket_events").allowed
        assert limiter.charge_principal(principal, "websocket_events").allowed
    remaining = 0
    while limiter.charge_principal(principal, "websocket_events").allowed:
        remaining += 1
    assert remaining <= 400


@pytest.mark.parametrize("limit", [None, 0, 1])
def test_event_unlimited_zero_and_small_rate_overrides(limit):
    limiter = RateLimiter(clock=lambda: 0)
    principal = event_principal(limit=limit)
    assert limiter.charge_principal(principal, "websocket_events").allowed is (limit != 0)
    assert limiter.charge_principal(principal, "websocket_events").allowed is (limit is None)
    assert RateLimiter(enabled=False).charge_principal(principal, "websocket_events").allowed


@pytest.fixture
def limited(tmp_path):
    app, runtime = build_test_app(tmp_path)
    client = TestClient(app)
    admin_key = (tmp_path / "api_key").read_text().strip()
    return runtime, client, admin_key


def test_requests_bucket_returns_headers_then_429(limited):
    runtime, client, admin_key = limited
    _, key = runtime.keystore.create("app", "client", {"requests": 3})

    remaining = []
    for _ in range(3):
        response = client.get("/profiles", headers=bearer(key))
        assert response.status_code == 200
        assert response.headers["ratelimit-limit"] == "3"
        remaining.append(int(response.headers["ratelimit-remaining"]))
    assert remaining == [2, 1, 0]

    denied = client.get("/profiles", headers=bearer(key))
    assert denied.status_code == 429
    assert denied.headers["retry-after"]
    assert "requests" in denied.json()["detail"]

    assert client.get("/profiles", headers=bearer(admin_key)).status_code == 200


def test_inference_and_tts_chars_buckets(limited):
    runtime, client, _ = limited
    _, key = runtime.keystore.create("app", "client", {"inference": 1, "tts_chars": 10})

    assert client.post("/generate", json={"text": "short"}, headers=bearer(key)).status_code == 200
    second = client.post("/generate", json={"text": "short"}, headers=bearer(key))
    assert second.status_code == 429
    assert "inference" in second.json()["detail"]

    _, key2 = runtime.keystore.create("app2", "client", {"tts_chars": 10})
    denied = client.post("/generate", json={"text": "x" * 11}, headers=bearer(key2))
    assert denied.status_code == 429
    assert "tts_chars" in denied.json()["detail"]
    assert denied.headers["retry-after"]


def test_upload_bytes_bucket(limited):
    runtime, client, _ = limited
    _, key = runtime.keystore.create("app", "client", {"uploads_bytes": 100})

    files = {"file": ("a.wav", io.BytesIO(b"x" * 500), "audio/wav")}
    denied = client.post("/transcribe", files=files, headers=bearer(key))
    assert denied.status_code == 429
    assert "uploads" in denied.json()["detail"]


def test_rate_limiting_can_be_disabled(tmp_path):
    app, runtime = build_test_app(tmp_path, env={"VOICEBOX_RATE_LIMITING": "0"})
    client = TestClient(app)
    _, key = runtime.keystore.create("app", "client", {"requests": 1})
    for _ in range(3):
        response = client.get("/profiles", headers=bearer(key))
        assert response.status_code == 200
        assert "ratelimit-limit" not in response.headers


def test_body_caps(limited):
    _, client, admin_key = limited
    big_json = b'{"text": "' + b"x" * (2 * MIB) + b'"}'
    rejected = client.post(
        "/generate", content=big_json, headers={"Content-Type": "application/json", **bearer(admin_key)}
    )
    assert rejected.status_code == 413

    files = {"file": ("a.wav", io.BytesIO(b"x" * (3 * MIB)), "audio/wav")}
    accepted = client.post("/transcribe", files=files, headers=bearer(admin_key))
    assert accepted.status_code == 200
    assert accepted.json()["bytes"] == 3 * MIB
