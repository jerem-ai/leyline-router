import asyncio
import time

import pytest
from fastapi.testclient import TestClient

from leyline.app import create_app
from leyline.config import RotatorConfig, RouteConfig
from leyline.constraints import RequestConstraintError, request_constraints
from leyline.service import (
    AllRoutesFailedError,
    RotatorService,
    RouteFailure,
    UpstreamResult,
)


class Upstream:
    def __init__(self, fail=()):
        self.fail = fail
        self.calls = []

    async def request(self, route, body, request_id, caller="unknown"):
        self.calls.append((route, body))
        if route.route_id in self.fail:
            raise RouteFailure(route.route_id, route.provider, "local_busy", retryable=False)
        return UpstreamResult(
            route, 200, payload={"choices": [{"message": {"content": "Résumé 雪 Ω"}}]}
        )


def service(fail=()):
    routes = {
        name: RouteConfig(
            name,
            "stub",
            "http://127.0.0.1:1/v1",
            model,
            None,
            10,
            60,
            False,
            True,
            {},
            capabilities={"tool_calls": True},
            cost_class=cost,
            reserve_cents=1 if cost == "paid" else 0,
        )
        for name, cost, model in [
            ("local_a", "local", "qualified:sha256-abc"),
            ("local_b", "local", "other:sha256-def"),
            ("subscription", "subscription", "included-model"),
            ("paid", "paid", "paid-model"),
            ("unknown", "unknown", "unknown-model"),
        ]
    }
    upstream = Upstream(fail)
    return RotatorService(
        RotatorConfig("127.0.0.1", 1, {"leyline/local": list(routes)}, routes, max_spend_cents=10),
        upstream_client=upstream,
    ), upstream


def body(constraints):
    return {
        "model": "leyline/local",
        "messages": [{"role": "user", "content": "x" * 120_000}],
        "metadata": {"leyline": {"constraints": constraints}},
    }


@pytest.mark.parametrize(
    "value",
    [
        None,
        [],
        {"local_only": "false"},
        {"allow_paid": 0},
        {"allow_subscription": None},
        {"typo": True},
        {"upstream_model": None},
        {"upstream_model": ""},
        {"upstream_model": "x\nheader:bad"},
    ],
)
def test_malformed_constraints_fail_before_any_upstream(value):
    svc, upstream = service()
    with TestClient(create_app(service=svc)) as client:
        response = client.post("/v1/chat/completions", json=body(value))
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_constraints"
    assert upstream.calls == []


def test_conflicting_alias_cannot_hide_local_only():
    request = body({"local_only": True})
    request["leyline"] = {"constraints": {"local_only": False}}
    with pytest.raises(RequestConstraintError):
        request_constraints(request)
    request["leyline"]["constraints"]["local_only"] = True
    assert request_constraints(request).local_only
    request["leyline"] = {"leyline": {"constraints": {"local_only": True}}}
    assert request_constraints(request).local_only
    request["leyline"]["constraints"] = {"local_only": False}
    with pytest.raises(RequestConstraintError):
        request_constraints(request)


def test_constraint_metadata_does_not_change_routing_classification():
    from leyline.service import classify_request

    assert classify_request(body({"local_only": True})).source == "heuristic"


@pytest.mark.parametrize("cooldown", [False, True])
def test_local_only_survives_fallback_and_cooldown_rescue(cooldown):
    svc, upstream = service(fail=("local_a", "local_b"))
    if cooldown:
        for state in svc.route_states.values():
            state.unhealthy_until = time.time() + 60
            state.last_failure = "upstream_5xx"
    with pytest.raises(AllRoutesFailedError):
        asyncio.run(svc.complete(body({"local_only": True}), request_id="private-case"))
    assert [route.route_id for route, _ in upstream.calls] == ["local_a", "local_b"]
    event = svc.admin_routing()["recent"][0]
    assert event["constraints"]["local_only"] is True
    assert event["frontier_used"] is False


@pytest.mark.parametrize(
    "constraints,expected",
    [
        ({"allow_paid": False}, ["local_a", "local_b", "subscription"]),
        ({"allow_subscription": False}, ["local_a", "local_b", "paid"]),
        ({"allow_paid": False, "allow_subscription": False}, ["local_a", "local_b"]),
    ],
)
def test_billing_ceiling_fails_closed_for_unknown_routes(constraints, expected):
    svc, upstream = service(fail=("local_a", "local_b", "subscription", "paid"))
    with pytest.raises(AllRoutesFailedError):
        asyncio.run(svc.complete(body(constraints)))
    assert [route.route_id for route, _ in upstream.calls] == expected


def test_exact_pin_never_falls_through_to_another_model():
    svc, upstream = service(fail=("local_a",))
    with pytest.raises(AllRoutesFailedError):
        asyncio.run(svc.complete(body({"upstream_model": "qualified:sha256-abc"})))
    assert [route.upstream_model for route, _ in upstream.calls] == ["qualified:sha256-abc"]


@pytest.mark.parametrize("stream", [False, True])
def test_unusual_valid_result_preserves_headers_and_strips_constraints(stream):
    svc, upstream = service()
    request = body({"local_only": True, "upstream_model": "qualified:sha256-abc"})
    request["stream"] = stream
    request["leyline"] = request["metadata"]["leyline"]
    request["extra_body"] = {"leyline": request["leyline"]}
    with TestClient(create_app(service=svc)) as client:
        response = client.post(
            "/v1/chat/completions", json=request, headers={"X-Request-Id": "unicode-case"}
        )
    assert response.status_code == 200
    assert response.headers["x-leyline-route"] == "local_a"
    assert response.headers["x-leyline-upstream-model"] == "qualified:sha256-abc"
    assert response.headers["x-leyline-cost-class"] == "local"
    assert response.headers["x-request-id"] == "unicode-case"
    forwarded = upstream.calls[0][1]
    assert not any(key in forwarded for key in ["leyline", "metadata", "extra_body"])
    assert len(forwarded["messages"][0]["content"]) == 120_000
    assert ("Résumé" in response.text) or ("R\\u00e9sum\\u00e9" in response.text)


def test_absent_constraints_preserves_existing_chain():
    svc, upstream = service(fail=("local_a", "local_b", "subscription", "paid"))
    asyncio.run(svc.complete({"model": "leyline/local", "messages": []}))
    assert upstream.calls[-1][0].route_id == "unknown"


@pytest.mark.parametrize(
    "providers", [None, "stub", ["stub", "stub"], ["api key"], [False], ["x"] * 33]
)
def test_invalid_provider_ceiling_fails_before_dispatch(providers):
    svc, upstream = service()
    with TestClient(create_app(service=svc)) as client:
        response = client.post("/v1/chat/completions", json=body({"allowed_providers": providers}))
    assert response.status_code == 400
    assert upstream.calls == []


@pytest.mark.parametrize("cooldown", [False, True])
def test_provider_ceiling_applies_through_recovery(cooldown):
    svc, upstream = service()
    if cooldown:
        for state in svc.route_states.values():
            state.unhealthy_until = time.time() + 60
            state.last_failure = "upstream_5xx"
    with pytest.raises(AllRoutesFailedError):
        asyncio.run(svc.complete(body({"allowed_providers": ["other-provider"]})))
    assert upstream.calls == []


def test_valid_provider_ceiling_and_selected_provider_header():
    svc, upstream = service()
    request = body({"allowed_providers": ["stub", "other-provider"], "local_only": True})
    request["leyline"] = {
        "constraints": {"allowed_providers": ["other-provider", "stub"], "local_only": True}
    }
    with TestClient(create_app(service=svc)) as client:
        response = client.post("/v1/chat/completions", json=request)
    assert response.status_code == 200
    assert response.headers["x-leyline-provider"] == "stub"
    assert len(upstream.calls) == 1
    assert svc.admin_routing()["recent"][0]["constraints"]["provider_restricted"] is True


@pytest.mark.parametrize("cooldown", [False, True])
def test_allowed_direct_fallback_skips_aggregator(cooldown):
    svc, upstream = service(fail=("local_a",))
    svc.config.routes["local_b"].provider = "aggregator"
    if cooldown:
        for state in svc.route_states.values():
            state.unhealthy_until = time.time() + 60
            state.last_failure = "upstream_5xx"
    result = asyncio.run(svc.complete(body({"allowed_providers": ["stub"], "allow_paid": False})))
    assert result.route.route_id == "subscription"
    assert [route.route_id for route, _ in upstream.calls] == ["local_a", "subscription"]


def test_empty_provider_ceiling_denies_all_routes():
    svc, upstream = service()
    with pytest.raises(AllRoutesFailedError):
        asyncio.run(svc.complete(body({"allowed_providers": []})))
    assert upstream.calls == []


@pytest.mark.parametrize("cooldown", [False, True])
@pytest.mark.parametrize(
    "message,capability",
    [
        ({"role": "tool", "content": "history"}, "tool_calls"),
        (
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,"}}]},
            "vision",
        ),
    ],
)
def test_protocol_checks_apply_on_recovery(message, capability, cooldown):
    svc, up = service()
    svc.config.routes["local_a"].capabilities[capability] = False
    svc.config.routes["local_b"].capabilities[capability] = True
    request = body({"local_only": True})
    request["messages"].append(message)
    if cooldown:
        for state in svc.route_states.values():
            state.unhealthy_until = time.time() + 60
    result = asyncio.run(svc.complete(request))
    assert result.route.route_id == "local_b"
    assert len(up.calls) == 1
