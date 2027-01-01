from __future__ import annotations

import asyncio
import json
import time

from fastapi.testclient import TestClient

from leyline.app import create_app
from leyline.config import RotatorConfig, RouteConfig, _add_provider_local_aliases
from leyline.service import (
    AllRoutesFailedError,
    RotatorService,
    RouteFailure,
    UpstreamClient,
    UpstreamResult,
    _classify_http_error,
    classify_request,
)


class FakeUpstreamClient:
    def __init__(self, outcomes):
        self.outcomes = outcomes
        self.calls = []

    async def request(self, route, payload, request_id, caller="unknown"):
        self.calls.append(
            (route.route_id, payload["model"], payload.get("stream", False), request_id)
        )
        outcome = self.outcomes[route.route_id]
        if isinstance(outcome, Exception):
            raise outcome
        if callable(outcome):
            return outcome(route, payload, request_id)
        return outcome


def build_config() -> RotatorConfig:
    return RotatorConfig(
        listen_host="127.0.0.1",
        listen_port=8790,
        public_models={
            "leyline/auto": ["route_a", "route_b", "route_c"],
            "leyline/deep": ["route_d"],
        },
        routes={
            "route_a": RouteConfig(
                "route_a",
                "stub",
                "http://a.invalid/v1",
                "upstream-a",
                None,
                10,
                60,
                False,
                True,
                {},
            ),
            "route_b": RouteConfig(
                "route_b",
                "backup",
                "http://b.invalid/v1",
                "upstream-b",
                None,
                10,
                60,
                False,
                True,
                {},
            ),
            "route_c": RouteConfig(
                "route_c",
                "third",
                "http://c.invalid/v1",
                "upstream-c",
                None,
                10,
                60,
                True,
                False,
                {},
            ),
            "route_d": RouteConfig(
                "route_d",
                "stub",
                "http://d.invalid/v1",
                "upstream-d",
                None,
                10,
                60,
                False,
                True,
                {},
                capabilities={"tier": "frontier"},
            ),
        },
    )


def test_selection_skips_disabled_and_unhealthy_routes():
    config = build_config()
    fake = FakeUpstreamClient(
        {
            "route_a": UpstreamResult(
                route=config.routes["route_a"],
                status_code=200,
                payload={"choices": [{"message": {"content": "ok"}}]},
            ),
            "route_b": UpstreamResult(
                route=config.routes["route_b"],
                status_code=200,
                payload={"choices": [{"message": {"content": "fallback"}}]},
            ),
            "route_c": UpstreamResult(
                route=config.routes["route_c"],
                status_code=200,
                payload={"choices": [{"message": {"content": "disabled"}}]},
            ),
        }
    )
    service = RotatorService(config, upstream_client=fake)
    service.route_states["route_a"].unhealthy_until = time.time() + 30

    result = asyncio.run(
        service.complete({"model": "leyline/auto", "messages": []}, request_id="req-1")
    )

    assert result.payload["choices"][0]["message"]["content"] == "fallback"
    assert fake.calls == [("route_b", "upstream-b", False, "req-1")]


def test_429_marks_cooldown_and_retries_next_route():
    config = build_config()
    fake = FakeUpstreamClient(
        {
            "route_a": RouteFailure("route_a", "stub", "quota_or_rate_limit", status_code=429),
            "route_b": UpstreamResult(
                route=config.routes["route_b"],
                status_code=200,
                payload={"choices": [{"message": {"content": "ok"}}]},
            ),
            "route_c": UpstreamResult(
                route=config.routes["route_c"],
                status_code=200,
                payload={"choices": [{"message": {"content": "disabled"}}]},
            ),
        }
    )
    service = RotatorService(config, upstream_client=fake)

    result = asyncio.run(
        service.complete({"model": "leyline/auto", "messages": []}, request_id="req-2")
    )

    assert result.payload["choices"][0]["message"]["content"] == "ok"
    assert service.route_states["route_a"].unhealthy_until > time.time()
    assert fake.calls[:2] == [
        ("route_a", "upstream-a", False, "req-2"),
        ("route_b", "upstream-b", False, "req-2"),
    ]


def test_missing_env_marks_cooldown_and_retries_next_route(monkeypatch):
    config = build_config()
    config.routes["route_a"].api_key_env = "ROTATOR_TEST_MISSING_KEY"
    monkeypatch.delenv("ROTATOR_TEST_MISSING_KEY", raising=False)
    fake = FakeUpstreamClient(
        {
            "route_a": RouteFailure("route_a", "stub", "missing_env:ROTATOR_TEST_MISSING_KEY"),
            "route_b": UpstreamResult(
                route=config.routes["route_b"],
                status_code=200,
                payload={"choices": [{"message": {"content": "ok"}}]},
            ),
            "route_c": UpstreamResult(
                route=config.routes["route_c"],
                status_code=200,
                payload={"choices": [{"message": {"content": "disabled"}}]},
            ),
        }
    )
    service = RotatorService(config, upstream_client=fake)

    result = asyncio.run(
        service.complete({"model": "leyline/auto", "messages": []}, request_id="req-env")
    )

    assert result.payload["choices"][0]["message"]["content"] == "ok"
    assert service.route_states["route_a"].last_failure == "missing_env:ROTATOR_TEST_MISSING_KEY"
    assert service.route_states["route_a"].unhealthy_until > time.time()
    assert fake.calls == [
        ("route_a", "upstream-a", False, "req-env"),
        ("route_b", "upstream-b", False, "req-env"),
    ]


def test_all_routes_failed_returns_summaries():
    config = build_config()
    config.routes["route_c"].disabled = False
    fake = FakeUpstreamClient(
        {
            "route_a": RouteFailure("route_a", "stub", "quota_or_rate_limit", status_code=429),
            "route_b": RouteFailure("route_b", "backup", "auth_error", status_code=401),
            "route_c": RouteFailure("route_c", "third", "timeout", status_code=None),
        }
    )
    service = RotatorService(config, upstream_client=fake)

    import pytest

    with pytest.raises(AllRoutesFailedError) as exc:
        asyncio.run(service.complete({"model": "leyline/auto", "messages": []}, request_id="req-3"))

    failures = exc.value.failures
    assert [failure.route_id for failure in failures] == ["route_a", "route_b", "route_c"]
    assert failures[0].reason == "quota_or_rate_limit"
    assert failures[1].reason == "auth_error"
    assert failures[2].reason == "timeout"


def test_terminal_4xx_does_not_enter_cooldown():
    config = build_config()
    failure = _classify_http_error(config.routes["route_a"], 400, '{"error":"bad model"}')
    fake = FakeUpstreamClient(
        {
            "route_a": failure,
            "route_b": UpstreamResult(
                route=config.routes["route_b"],
                status_code=200,
                payload={"choices": [{"message": {"content": "ok"}}]},
            ),
            "route_c": UpstreamResult(
                route=config.routes["route_c"],
                status_code=200,
                payload={"choices": [{"message": {"content": "disabled"}}]},
            ),
        }
    )
    service = RotatorService(config, upstream_client=fake)

    result = asyncio.run(
        service.complete({"model": "leyline/auto", "messages": []}, request_id="req-4xx")
    )

    assert result.payload["choices"][0]["message"]["content"] == "ok"
    assert service.route_states["route_a"].last_failure == "http_400"
    assert service.route_states["route_a"].unhealthy_until == 0


def test_payload_too_large_retries_without_cooldown():
    config = build_config()
    failure = _classify_http_error(config.routes["route_a"], 413, '{"error":"too large"}')
    fake = FakeUpstreamClient(
        {
            "route_a": failure,
            "route_b": UpstreamResult(
                route=config.routes["route_b"],
                status_code=200,
                payload={"choices": [{"message": {"content": "ok"}}]},
            ),
            "route_c": UpstreamResult(
                route=config.routes["route_c"],
                status_code=200,
                payload={"choices": [{"message": {"content": "disabled"}}]},
            ),
        }
    )
    service = RotatorService(config, upstream_client=fake)

    result = asyncio.run(
        service.complete({"model": "leyline/auto", "messages": []}, request_id="req-413")
    )

    assert result.payload["choices"][0]["message"]["content"] == "ok"
    assert service.route_states["route_a"].last_failure == "payload_too_large"
    assert service.route_states["route_a"].unhealthy_until == 0
    assert fake.calls == [
        ("route_a", "upstream-a", False, "req-413"),
        ("route_b", "upstream-b", False, "req-413"),
    ]


def test_cooldown_rescue_recovers_recoverable_route_when_all_cooling():
    config = build_config()
    config.public_models["leyline/auto"] = ["route_a", "route_b"]
    fake = FakeUpstreamClient(
        {
            "route_a": UpstreamResult(
                route=config.routes["route_a"],
                status_code=200,
                payload={"choices": [{"message": {"content": "auth-bad"}}]},
            ),
            "route_b": UpstreamResult(
                route=config.routes["route_b"],
                status_code=200,
                payload={"choices": [{"message": {"content": "rescued"}}]},
            ),
        }
    )
    service = RotatorService(config, upstream_client=fake)
    # Both routes are cooling: route_a failed unrecoverably (auth), route_b is recoverable.
    service.route_states["route_a"].unhealthy_until = time.time() + 30
    service.route_states["route_a"].last_failure = "auth_error"
    service.route_states["route_b"].unhealthy_until = time.time() + 30
    service.route_states["route_b"].last_failure = "timeout"

    result = asyncio.run(
        service.complete({"model": "leyline/auto", "messages": []}, request_id="req-rescue-cool")
    )

    assert result.payload["choices"][0]["message"]["content"] == "rescued"
    assert fake.calls == [("route_b", "upstream-b", False, "req-rescue-cool")]


def test_cooldown_rescue_skips_auth_and_missing_env_routes():
    config = build_config()
    config.public_models["leyline/auto"] = ["route_a", "route_b"]
    fake = FakeUpstreamClient(
        {
            "route_a": UpstreamResult(
                route=config.routes["route_a"],
                status_code=200,
                payload={"choices": [{"message": {"content": "auth"}}]},
            ),
            "route_b": UpstreamResult(
                route=config.routes["route_b"],
                status_code=200,
                payload={"choices": [{"message": {"content": "missing"}}]},
            ),
        }
    )
    service = RotatorService(config, upstream_client=fake)
    service.route_states["route_a"].unhealthy_until = time.time() + 30
    service.route_states["route_a"].last_failure = "auth_error"
    service.route_states["route_b"].unhealthy_until = time.time() + 30
    service.route_states["route_b"].last_failure = "missing_env:TEST_KEY"

    import pytest

    # No recoverable route remains, so rescue yields nothing and we fail closed.
    with pytest.raises(AllRoutesFailedError):
        asyncio.run(
            service.complete(
                {"model": "leyline/auto", "messages": []}, request_id="req-rescue-none"
            )
        )
    assert fake.calls == []


def test_invalid_choices_result_rotates(monkeypatch):
    class StubResponse:
        status_code = 200
        text = '{"choices": null}'

        def json(self):
            return {"choices": None}

    class StubAsyncClient:
        def __init__(self, timeout=None, **kwargs):
            self.timeout = timeout

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, url, headers, json, timeout):
            return StubResponse()

    monkeypatch.setattr("leyline.service.httpx.AsyncClient", StubAsyncClient)
    config = build_config()
    client = UpstreamClient()

    import pytest

    with pytest.raises(RouteFailure) as exc:
        asyncio.run(
            client.request(config.routes["route_a"], {"model": "upstream-a"}, "req-invalid")
        )

    assert exc.value.reason == "invalid_choices"


def test_streaming_response_shape_is_valid_sse():
    class SingleRouteClient(FakeUpstreamClient):
        async def request(self, route, payload, request_id, caller="unknown"):
            return UpstreamResult(
                route=route,
                status_code=200,
                payload={
                    "id": "chatcmpl-1",
                    "created": 1,
                    "choices": [{"message": {"content": "Count one two three DONE"}}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
                },
            )

    config = RotatorConfig(
        listen_host="127.0.0.1",
        listen_port=8790,
        public_models={"leyline/auto": ["route_a"]},
        routes={
            "route_a": RouteConfig(
                "route_a",
                "stub",
                "http://a.invalid/v1",
                "upstream-a",
                None,
                10,
                60,
                False,
                False,
                {},
            ),
        },
    )
    service = RotatorService(config, upstream_client=SingleRouteClient({}))
    app = create_app(service=service)

    client = TestClient(app)
    response = client.post(
        "/v1/chat/completions", json={"model": "leyline/auto", "messages": [], "stream": True}
    )

    assert response.status_code == 200
    lines = [line for line in response.text.splitlines() if line.startswith("data: ")]
    payloads = [line[6:] for line in lines]
    assert payloads[-1] == "[DONE]"
    parsed = [json.loads(line[6:]) for line in lines[:-1]]
    assert parsed[0]["choices"][0]["delta"]["role"] == "assistant"
    assert parsed[-1]["choices"][0]["finish_reason"] == "stop"
    assert parsed[-1]["usage"]["total_tokens"] == 3


def test_non_streaming_route_gets_stream_disabled_upstream():
    config = build_config()
    config.routes["route_c"].disabled = False
    config.public_models = {"leyline/auto": ["route_c"]}
    fake = FakeUpstreamClient(
        {
            "route_a": UpstreamResult(
                route=config.routes["route_a"],
                status_code=200,
                payload={"choices": [{"message": {"content": "unused"}}]},
            ),
            "route_b": UpstreamResult(
                route=config.routes["route_b"],
                status_code=200,
                payload={"choices": [{"message": {"content": "unused"}}]},
            ),
            "route_c": UpstreamResult(
                route=config.routes["route_c"],
                status_code=200,
                payload={"choices": [{"message": {"content": "ok"}}]},
            ),
        }
    )
    service = RotatorService(config, upstream_client=fake)

    result = asyncio.run(
        service.complete(
            {"model": "leyline/auto", "messages": [], "stream": True}, request_id="req-nostream"
        )
    )

    assert result.payload["choices"][0]["message"]["content"] == "ok"
    assert fake.calls == [("route_c", "upstream-c", False, "req-nostream")]


def test_legacy_rotator_alias_still_routes():
    config = build_config()
    config.public_models["rotator/auto"] = config.public_models["leyline/auto"]
    fake = FakeUpstreamClient(
        {
            "route_a": UpstreamResult(
                route=config.routes["route_a"],
                status_code=200,
                payload={"choices": [{"message": {"content": "ok"}}]},
            ),
            "route_b": UpstreamResult(
                route=config.routes["route_b"],
                status_code=200,
                payload={"choices": [{"message": {"content": "fallback"}}]},
            ),
            "route_c": UpstreamResult(
                route=config.routes["route_c"],
                status_code=200,
                payload={"choices": [{"message": {"content": "disabled"}}]},
            ),
        }
    )
    service = RotatorService(config, upstream_client=fake)

    result = asyncio.run(
        service.complete({"model": "rotator/auto", "messages": []}, request_id="req-alias")
    )

    assert result.payload["choices"][0]["message"]["content"] == "ok"
    assert fake.calls == [("route_a", "upstream-a", False, "req-alias")]


def test_leyline_models_get_provider_local_aliases():
    public_models = {
        "leyline/auto": ["route_a", "route_b"],
        "leyline/cheap": ["route_b"],
        "rotator/auto": ["route_c"],
    }

    _add_provider_local_aliases(public_models)

    assert public_models["auto"] == ["route_a", "route_b"]
    assert public_models["cheap"] == ["route_b"]
    assert "rotator" not in public_models


def test_explicit_provider_local_alias_is_preserved():
    public_models = {
        "leyline/auto": ["route_a"],
        "auto": ["route_b"],
    }

    _add_provider_local_aliases(public_models)

    assert public_models["auto"] == ["route_b"]


def test_classifier_accepts_explicit_leyline_metadata():
    decision = classify_request(
        {
            "model": "leyline/auto",
            "messages": [],
            "leyline": {
                "intent": "reasoning",
                "confidence": 0.91,
                "effort": "low",
                "rescue": True,
            },
        }
    )

    assert decision.intent == "reasoning"
    assert decision.confidence == 0.91
    assert decision.effort == "low"
    assert decision.rescue is True
    assert decision.source == "explicit"


def test_classifier_infers_high_confidence_reasoning_from_prompt():
    decision = classify_request(
        {
            "model": "leyline/auto",
            "messages": [
                {
                    "role": "user",
                    "content": "Analyze the architecture tradeoff and reason through the root cause.",
                }
            ],
        }
    )

    assert decision.intent == "reasoning"
    assert decision.confidence >= 0.78


def test_auto_gates_frontier_route_for_general_requests():
    config = build_config()
    config.public_models["leyline/auto"] = ["route_d", "route_b"]
    fake = FakeUpstreamClient(_routing_outcomes(config))
    service = RotatorService(config, upstream_client=fake)

    result = asyncio.run(
        service.complete({"model": "leyline/auto", "messages": []}, request_id="req-gate")
    )

    assert result.payload["choices"][0]["message"]["content"] == "workhorse"
    assert fake.calls == [("route_b", "upstream-b", False, "req-gate")]
    routing = service.admin_routing()
    assert routing["summary"]["requests_total"] == 1
    assert routing["summary"]["success_total"] == 1
    assert routing["summary"]["frontier_eligible_total"] == 0
    assert routing["routes"]["skip_reasons"]["routing_policy"] == 1
    assert routing["routes"]["omitted"]["route_d"] == 1
    assert routing["recent"][0]["winner"]["route_id"] == "route_b"
    assert routing["recent"][0]["omitted_routes"] == [
        {"route_id": "route_d", "reason": "routing_policy"}
    ]


def test_auto_allows_frontier_for_high_effort_without_reordering():
    config = build_config()
    config.public_models["leyline/auto"] = ["route_b", "route_d"]
    fake = FakeUpstreamClient(_routing_outcomes(config))
    service = RotatorService(config, upstream_client=fake)

    result = asyncio.run(
        service.complete(
            {
                "model": "leyline/auto",
                "messages": [],
                "leyline": {"effort": "high"},
            },
            request_id="req-high",
        )
    )

    assert result.payload["choices"][0]["message"]["content"] == "workhorse"
    assert fake.calls == [("route_b", "upstream-b", False, "req-high")]


def test_auto_can_reach_frontier_when_high_effort_workhorse_fails():
    config = build_config()
    config.public_models["leyline/auto"] = ["route_b", "route_d"]
    outcomes = _routing_outcomes(config)
    outcomes["route_b"] = RouteFailure("route_b", "backup", "quota_or_rate_limit", status_code=429)
    fake = FakeUpstreamClient(outcomes)
    service = RotatorService(config, upstream_client=fake)

    result = asyncio.run(
        service.complete(
            {
                "model": "leyline/auto",
                "messages": [],
                "leyline": {"effort": "high"},
            },
            request_id="req-high-fallback",
        )
    )

    assert result.payload["choices"][0]["message"]["content"] == "frontier"
    assert fake.calls == [
        ("route_b", "upstream-b", False, "req-high-fallback"),
        ("route_d", "upstream-d", False, "req-high-fallback"),
    ]
    routing = service.admin_routing()
    assert routing["summary"]["frontier_eligible_total"] == 1
    assert routing["summary"]["frontier_used_total"] == 1
    assert routing["routes"]["failure"]["route_b"] == 1
    assert routing["routes"]["success"]["route_d"] == 1
    assert routing["recent"][0]["failures"][0]["reason"] == "quota_or_rate_limit"


def test_auto_allows_frontier_for_rescue_even_with_low_effort():
    config = build_config()
    config.public_models["leyline/auto"] = ["route_d"]
    fake = FakeUpstreamClient(_routing_outcomes(config))
    service = RotatorService(config, upstream_client=fake)

    result = asyncio.run(
        service.complete(
            {
                "model": "leyline/auto",
                "messages": [],
                "leyline": {"effort": "low", "rescue": True},
            },
            request_id="req-rescue",
        )
    )

    assert result.payload["choices"][0]["message"]["content"] == "frontier"
    assert fake.calls == [("route_d", "upstream-d", False, "req-rescue")]


def test_explicit_deep_model_bypasses_auto_frontier_gate():
    config = build_config()
    fake = FakeUpstreamClient(_routing_outcomes(config))
    service = RotatorService(config, upstream_client=fake)

    result = asyncio.run(
        service.complete({"model": "leyline/deep", "messages": []}, request_id="req-deep")
    )

    assert result.payload["choices"][0]["message"]["content"] == "frontier"
    assert fake.calls == [("route_d", "upstream-d", False, "req-deep")]


def test_admin_routing_endpoint_exposes_recent_decisions():
    config = build_config()
    config.public_models["leyline/auto"] = ["route_d", "route_b"]
    service = RotatorService(config, upstream_client=FakeUpstreamClient(_routing_outcomes(config)))
    app = create_app(service=service)
    client = TestClient(app)

    completion = client.post("/v1/chat/completions", json={"model": "leyline/auto", "messages": []})
    routing = client.get("/admin/routing")

    assert completion.status_code == 200
    assert routing.status_code == 200
    payload = routing.json()
    assert payload["summary"]["requests_total"] == 1
    assert payload["routes"]["skip_reasons"]["routing_policy"] == 1
    assert payload["recent"][0]["model"] == "leyline/auto"
    assert payload["recent"][0]["winner"]["route_id"] == "route_b"


def _routing_outcomes(config: RotatorConfig):
    return {
        "route_a": UpstreamResult(
            route=config.routes["route_a"],
            status_code=200,
            payload={"choices": [{"message": {"content": "unused"}}]},
        ),
        "route_b": UpstreamResult(
            route=config.routes["route_b"],
            status_code=200,
            payload={"choices": [{"message": {"content": "workhorse"}}]},
        ),
        "route_c": UpstreamResult(
            route=config.routes["route_c"],
            status_code=200,
            payload={"choices": [{"message": {"content": "disabled"}}]},
        ),
        "route_d": UpstreamResult(
            route=config.routes["route_d"],
            status_code=200,
            payload={"choices": [{"message": {"content": "frontier"}}]},
        ),
    }
