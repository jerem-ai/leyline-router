import asyncio
from dataclasses import replace
from pathlib import Path

import pytest

from leyline.config import load_config
from leyline.service import (
    AllRoutesFailedError,
    RotatorService,
    RouteFailure,
    UpstreamResult,
)

ROOT = Path(__file__).resolve().parents[1]
REQUEST = {"model": "deep", "messages": []}


class Provider:
    def __init__(self, fail=()):
        self.calls = []
        self.fail = fail

    async def request(self, route, payload, request_id):
        self.calls.append(route.route_id)
        await asyncio.sleep(0)
        if route.route_id in self.fail:
            raise RouteFailure(route.route_id, route.provider, "timeout")
        return UpstreamResult(route, 200, payload={"choices": [{"message": {"content": "ok"}}]})


def router(limit, fail=()):
    cfg = load_config(ROOT / "config.example.yaml")
    cfg.max_spend_cents = limit
    cfg.routes["hosted"].disabled = False
    return RotatorService(cfg, upstream_client=Provider(fail))


@pytest.mark.parametrize("limit", [0, 1, 9])
def test_insufficient_budget_blocks_dispatch(limit):
    svc = router(limit)
    with pytest.raises(AllRoutesFailedError) as err:
        asyncio.run(svc.complete(REQUEST))
    assert err.value.failures[0].reason == "budget_exhausted"
    assert svc.upstream_client.calls == []
    assert svc.remaining_cents == limit


def test_exact_budget_admits_one_concurrent_call():
    svc = router(10)

    async def race():
        return await asyncio.gather(
            *(svc.complete(REQUEST) for _ in range(8)), return_exceptions=True
        )

    results = asyncio.run(race())
    assert sum(isinstance(r, UpstreamResult) for r in results) == 1
    assert sum(isinstance(r, AllRoutesFailedError) for r in results) == 7
    assert svc.upstream_client.calls == ["hosted"]
    assert svc.remaining_cents == 0


@pytest.mark.parametrize("limit,expected", [(19, ["hosted"]), (20, ["hosted", "second"])])
def test_paid_fallback_reserves_each_attempt(limit, expected):
    svc = router(limit, fail=["hosted"])
    svc.config.routes["second"] = replace(svc.config.routes["hosted"], route_id="second")
    svc = RotatorService(svc.config, svc.upstream_client)
    svc.config.public_models["deep"].append("second")
    if limit == 19:
        with pytest.raises(AllRoutesFailedError):
            asyncio.run(svc.complete(REQUEST))
    else:
        assert asyncio.run(svc.complete(REQUEST)).route.route_id == "second"
    assert svc.upstream_client.calls == expected
    assert svc.remaining_cents == limit - 10 * len(expected)


def test_exhaustion_applies_to_cooldown_recovery():
    svc = router(10, fail=["hosted"])
    for _ in range(2):
        with pytest.raises(AllRoutesFailedError):
            asyncio.run(svc.complete(REQUEST))
    assert svc.upstream_client.calls == ["hosted"]
    assert svc.remaining_cents == 0


def test_exhausted_paid_budget_still_allows_local():
    svc = router(0)
    svc.config.public_models["deep"].append("laptop")
    assert asyncio.run(svc.complete(REQUEST)).route.route_id == "laptop"
    assert svc.upstream_client.calls == ["laptop"]
