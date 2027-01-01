import copy
import itertools
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from leyline.app import create_app
from leyline.config import load_config
from leyline.constraints import request_constraints
from leyline.service import RotatorService, RouteFailure, UpstreamResult
from leyline.task_policy import (
    FLAGS,
    TaskFlagError,
    declared_task_flags,
    mechanical_flags,
    select_task_policy,
    validate_task_policy,
)

ROOT = Path(__file__).resolve().parents[1]


def candidate(mode="enforce"):
    policy = yaml.safe_load((ROOT / "policy/leyline.policy.yaml").read_text())["routing"][
        "task_flags"
    ]
    policy["mode"] = mode
    return policy


def config(mode="enforce"):
    cfg = load_config(ROOT / "config.example.yaml")
    cfg.task_policy = candidate(mode)
    return cfg


def body(model="leyline/auto", **flags):
    result = {
        "model": model,
        "messages": [{"role": "user", "content": "Écrous雨λ " * 12_000}],
        "metadata": {"leyline": {"constraints": {"local_only": True, "allow_paid": False}}},
    }
    if flags:
        result["metadata"]["leyline"]["task_flags"] = {
            "coding": False,
            "reasoning": False,
            "difficult": False,
        } | flags
    return result


class Upstream:
    def __init__(self, fail=()):
        self.calls, self.fail = [], fail

    async def request(self, route, payload, request_id, caller="unknown"):
        self.calls.append((route.route_id, payload))
        if route.route_id in self.fail:
            raise RouteFailure(route.route_id, route.provider, "local_busy", retryable=False)
        return UpstreamResult(route, 200, payload={"choices": [{"message": {"content": "雪"}}]})


def test_all_flag_sets_have_a_reachable_priority_winner():
    cfg = config()
    p = cfg.task_policy
    validate_task_policy(p, cfg.routes)
    winners = set()
    for bits in itertools.product((False, True), repeat=len(FLAGS)):
        flags = dict(zip(FLAGS, bits))
        row = next(r for r in p["rows"] if all(flags[k] == v for k, v in r["when"].items()))
        winners.add(row["id"])
    assert winners == {r["id"] for r in p["rows"]}


@pytest.mark.parametrize(
    "bad",
    [
        None,
        [],
        {},
        {"coding": False},
        {"coding": False, "reasoning": 0, "difficult": False},
        {"coding": False, "reasoning": False, "difficult": False, "tools": False},
    ],
)
def test_invalid_flags_refused_before_any_upstream(bad):
    up = Upstream()
    svc = RotatorService(config(), upstream_client=up)
    b = body()
    b["metadata"]["leyline"]["task_flags"] = bad
    with TestClient(create_app(service=svc)) as client:
        r = client.post("/v1/chat/completions", json=b)
    assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_task_flags"
    assert not up.calls


def test_conflicting_declaration_cannot_hide_fuzzy_flags():
    b = body(coding=True)
    b["leyline"] = {"task_flags": {"coding": False, "reasoning": False, "difficult": False}}
    with pytest.raises(TaskFlagError):
        declared_task_flags(b)
    b["leyline"]["task_flags"]["coding"] = True
    assert declared_task_flags(b)["coding"] is True


@pytest.mark.parametrize("model", ["leyline/deep", "deep", "leyline/local"])
def test_explicit_model_overrides_bypass_table_and_bad_flags(model):
    b = body(model)
    b["metadata"]["leyline"]["task_flags"] = "unused"
    assert select_task_policy(b, candidate(), request_constraints(b)) is None


def test_full_unicode_history_and_tools_use_bytes_without_rewrite():
    b = body(coding=True)
    b["messages"] += [
        {
            "role": "assistant",
            "tool_calls": [{"id": "tail", "function": {"name": "read", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "tail", "content": "戻り🌱δ" * 2000},
    ]
    before = copy.deepcopy(b)
    flags, size = mechanical_flags(b, True, 57344)
    assert size > 120_000 and flags == {
        "tools": True,
        "images": False,
        "large_input": True,
        "local_only": True,
    }
    assert b == before


def test_boundaries_and_images():
    b = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
                ],
            }
        ]
    }
    _, size = mechanical_flags(b, False, 1)
    assert mechanical_flags(b, False, size)[0]["large_input"] is False
    assert mechanical_flags(b, False, size - 1)[0]["large_input"] is True
    assert mechanical_flags(b, False, size)[0]["images"] is True


@pytest.mark.parametrize(
    "mode,expected", [("shadow", ["laptop"]), ("enforce", ["laptop", "hosted"])]
)
def test_priority_table_replaces_gate_only_when_enforced(mode, expected):
    cfg = config(mode)
    cfg.max_spend_cents = 10
    cfg.routes["hosted"].disabled = False
    up = Upstream(fail=["laptop"])
    svc = RotatorService(cfg, up)
    request = body("auto", difficult=True)
    request["metadata"]["leyline"].pop("constraints")
    with TestClient(create_app(service=svc)) as client:
        response = client.post("/v1/chat/completions", json=request)
    assert response.status_code == (200 if mode == "enforce" else 502)
    assert [name for name, _ in up.calls] == expected
    assert svc.admin_routing()["recent"][0]["task_policy"]["row"] == "complex"
    assert all("metadata" not in payload for _, payload in up.calls)


def test_private_row_has_priority_over_difficulty():
    cfg = config()
    request = body("auto", difficult=True)
    selection = select_task_policy(request, cfg.task_policy, request_constraints(request))
    assert selection.row == "private"
    assert selection.candidates == ("laptop",)
