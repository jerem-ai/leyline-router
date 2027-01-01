import json
from pathlib import Path

import pytest
import yaml

from leyline.compiler import Policy, Registry, compile_policy, read_yaml
from leyline.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def test_example_is_local_by_default(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    cfg = load_config(ROOT / "config.example.yaml")
    assert cfg.public_models["auto"] == cfg.public_models["leyline/auto"] == ["laptop", "hosted"]
    assert cfg.public_models["local"] == ["laptop"]
    assert cfg.routes["laptop"].base_url == "http://127.0.0.1:11434/v1"
    assert cfg.routes["hosted"].disabled
    assert cfg.routes["hosted"].api_key_env == "PROVIDER_API_KEY"
    assert cfg.max_spend_cents == 0


@pytest.mark.parametrize("model,folder", [(Policy, "policy"), (Registry, "registry")])
def test_schema_matches_loader(model, folder):
    assert (
        json.loads((ROOT / folder / f"{folder}.schema.json").read_text())
        == model.model_json_schema()
    )


@pytest.mark.parametrize(
    "path,value",
    [
        ("registry.schema", "wrong"),
        ("registry.routes.hosted.api_key_env", "literal"),
        ("registry.routes.hosted.reserve_cents", 0),
        ("registry.routes.laptop.reserve_cents", 100),
        ("registry.routes.laptop.capabilities.tier", "unlisted"),
        ("registry.routes.laptop.cost_class", "free"),
        ("registry.routes.laptop.base_url", "file:///tmp"),
        ("registry.routes.laptop.timeout_seconds", 0),
        ("registry.routes.laptop.cooldown_seconds", -1),
        ("registry.routes.laptop.disabled", "false"),
        ("policy.schema", "wrong"),
        ("policy.listen_host", "0.0.0.0"),
        ("policy.max_spend_cents", True),
        ("policy.max_spend_cents", -1),
        ("policy.public_models.unknown", "missing"),
        ("policy.aliases.auto", "absent"),
        ("policy.aliases.leyline/auto", "leyline/local"),
        ("policy.lanes.standard.candidates", ["laptop", "laptop"]),
        ("policy.lanes.standard.candidates", ["absent"]),
        ("policy.lanes.standard.candidates", []),
        ("policy.routing.auto.frontier_gate.reasoning_confidence_threshold", 1.1),
        ("policy.routing.task_flags.mode", "unused"),
        (
            "policy.routing.task_flags.rows",
            [{"id": "partial", "when": {"tools": True}, "candidates": ["laptop"]}],
        ),
        (
            "policy.routing.task_flags.rows",
            [{"id": "wrong", "when": {}, "candidates": ["hosted", "laptop"]}],
        ),
        (
            "policy.routing.task_flags.rows",
            [
                {"id": "all", "when": {}, "candidates": ["laptop"]},
                {"id": "later", "when": {"tools": True}, "candidates": ["hosted"]},
            ],
        ),
    ],
)
def test_bad_inputs_rejected(tmp_path, path, value):
    docs = {
        "registry": read_yaml(ROOT / "registry/models.yaml"),
        "policy": read_yaml(ROOT / "policy/leyline.policy.yaml"),
    }
    parent = docs
    *keys, leaf = path.split(".")
    for key in keys:
        parent = parent[key]
    parent[leaf] = value
    for name, doc in docs.items():
        (tmp_path / name).write_text(yaml.safe_dump(doc))
    with pytest.raises(ValueError):
        compile_policy(tmp_path / "registry", tmp_path / "policy")


def test_duplicate_yaml_key_is_ambiguous(tmp_path):
    p = tmp_path / "example.yaml"
    p.write_text("max_spend_cents: 0\nmax_spend_cents: 10\n")
    with pytest.raises(ValueError, match="duplicate"):
        read_yaml(p)


def test_valid_boundary_values():
    registry = read_yaml(ROOT / "registry/models.yaml")
    registry["routes"]["laptop"].update(
        timeout_seconds=0.1,
        cooldown_seconds=0,
        non_thinking_defaults={"temperature": 0, "top_p": 1},
    )
    assert Registry.model_validate(registry).routes["laptop"].non_thinking_defaults.temperature == 0
