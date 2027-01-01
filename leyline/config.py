"""Runtime configuration for the router."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class RouteConfig:
    route_id: str
    provider: str
    base_url: str
    upstream_model: str
    api_key_env: str | None
    timeout_seconds: float
    cooldown_seconds: float
    disabled: bool
    supports_streaming: bool
    headers: dict[str, str]
    capabilities: dict[str, Any] = field(default_factory=dict)

    cost_class: str = "unknown"
    non_thinking_defaults: dict[str, float] = field(default_factory=dict)
    reserve_cents: int = 0


@dataclass(slots=True)
class AutoRoutingPolicy:
    enabled: bool = True
    gated_tiers: set[str] = field(default_factory=lambda: {"frontier"})
    high_effort: set[str] = field(default_factory=lambda: {"high", "xhigh"})
    reasoning_confidence_threshold: float = 0.78


@dataclass(slots=True)
class RotatorConfig:
    listen_host: str
    listen_port: int
    public_models: dict[str, list[str]]
    routes: dict[str, RouteConfig]
    auto_routing: AutoRoutingPolicy = field(default_factory=AutoRoutingPolicy)

    task_policy: dict[str, Any] | None = None
    max_spend_cents: int = 0
    aliases: dict[str, str] = field(default_factory=dict)


def _to_auto_routing_policy(payload: dict[str, Any]) -> AutoRoutingPolicy:
    auto = dict(payload.get("auto") or {})
    frontier = dict(auto.get("frontier_gate") or {})
    return AutoRoutingPolicy(
        enabled=bool(auto.get("enabled", True)),
        gated_tiers=set(frontier.get("gated_tiers") or ["frontier"]),
        high_effort=set(frontier.get("high_effort") or ["high", "xhigh"]),
        reasoning_confidence_threshold=float(frontier.get("reasoning_confidence_threshold", 0.78)),
    )


def _add_provider_local_aliases(public_models: dict[str, list[str]]) -> None:
    """Expose local model ids for clients that split provider/model names."""
    for model_id, route_ids in list(public_models.items()):
        if "/" not in model_id:
            continue
        provider, local_id = model_id.split("/", 1)
        if provider != "leyline" or not local_id:
            continue
        public_models.setdefault(local_id, list(route_ids))


def load_config(path: str | Path) -> RotatorConfig:
    from .compiler import compile_policy, read_yaml

    root = Path(path)
    data = read_yaml(root)
    if set(data) != {"schema", "policy", "registry"} or data["schema"] != "leyline.config.v1":
        raise ValueError("expected leyline.config.v1 with registry and policy paths")
    return compile_policy(root.parent / data["registry"], root.parent / data["policy"])
