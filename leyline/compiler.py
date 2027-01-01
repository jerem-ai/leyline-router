"""Validate the registry and resolve policy lanes into ordered route IDs."""

from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlsplit

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .config import (
    RotatorConfig,
    RouteConfig,
    _add_provider_local_aliases,
    _to_auto_routing_policy,
)
from .task_policy import validate_task_policy

Name = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9._-]{0,99}$")]
ModelID = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._:/+@-]{0,499}$")]
Tier = Literal["workhorse", "strong", "frontier"]


class Strict(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, allow_inf_nan=False, hide_input_in_errors=True
    )


class Capabilities(Strict):
    tier: Tier
    vision: bool = False
    tool_calls: bool = False


class Sampling(Strict):
    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, ge=0, le=1)


class Route(Strict):
    provider: Name
    base_url: str
    upstream_model: ModelID
    cost_class: Literal["local", "subscription", "paid"]
    capabilities: Capabilities
    api_key_env: str | None = Field(default=None, pattern=r"^\$\{[A-Z_][A-Z0-9_]*\}$")
    timeout_seconds: float = Field(default=180, ge=0.1, le=600)
    cooldown_seconds: float = Field(default=60, ge=0, le=86400)
    disabled: bool = False
    supports_streaming: bool = True
    non_thinking_defaults: Sampling = Field(default_factory=Sampling)
    reserve_cents: int = Field(default=0, ge=0)

    @field_validator("base_url")
    @classmethod
    def check_url(cls, value):
        url = urlsplit(value)
        if (
            not url.hostname
            or url.scheme not in ("http", "https")
            or url.username is not None
            or url.query
            or url.fragment
            or url.port == 0
            or any(c.isspace() for c in value)
        ):
            raise ValueError("expected an HTTP base URL without credentials, query or fragment")
        return value.rstrip("/")

    @model_validator(mode="after")
    def check_price(self):
        if (self.cost_class == "paid") != (self.reserve_cents > 0):
            raise ValueError("only paid routes require a positive reserve_cents")
        return self


class Registry(Strict):
    version: Literal["leyline.registry.v1"] = Field(alias="schema")
    routes: dict[Name, Route] = Field(min_length=1)


class Lane(Strict):
    candidates: list[Name] = Field(min_length=1)


class Row(Lane):
    id: Name
    when: dict[
        Literal[
            "tools",
            "images",
            "large_input",
            "local_only",
            "task_declared",
            "coding",
            "reasoning",
            "difficult",
        ],
        bool,
    ]


class Table(Strict):
    mode: Literal["off", "shadow", "enforce"]
    large_input_bytes: int = Field(ge=1, le=2_000_000)
    rows: list[Row] = Field(min_length=1, max_length=32)


class FrontierGate(Strict):
    gated_tiers: list[Tier] = Field(default=["frontier"], min_length=1)
    high_effort: list[Literal["low", "medium", "high", "xhigh"]] = Field(
        default=["high", "xhigh"], min_length=1
    )
    reasoning_confidence_threshold: float = Field(default=0.78, ge=0, le=1)


class Automatic(Strict):
    enabled: bool = True
    frontier_gate: FrontierGate = Field(default_factory=FrontierGate)


class Routing(Strict):
    auto: Automatic = Field(default_factory=Automatic)
    task_flags: Table | None = None


class Policy(Strict):
    version: Literal["leyline.policy.v1"] = Field(alias="schema")
    listen_host: Literal["127.0.0.1", "::1"] = "127.0.0.1"
    listen_port: int = Field(default=8790, ge=1, le=65535)
    max_spend_cents: int = Field(default=0, ge=0)
    public_models: dict[ModelID, Name] = Field(min_length=1)
    aliases: dict[ModelID, ModelID] = Field(default_factory=dict)
    lanes: dict[Name, Lane] = Field(min_length=1)
    routing: Routing = Field(default_factory=Routing)


class UniqueLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        result = super().construct_mapping(node, deep=deep)
        if len(node.value) != len(result):
            raise ValueError("duplicate YAML key")
        return result


def read_yaml(path: str | Path) -> dict:
    data = yaml.load(Path(path).read_text(encoding="utf-8"), Loader=UniqueLoader)
    if not isinstance(data, dict):
        raise TypeError("expected a YAML mapping")
    return data


def compile_policy(registry_path: str | Path, policy_path: str | Path) -> RotatorConfig:
    registry = Registry.model_validate(read_yaml(registry_path))
    policy = Policy.model_validate(read_yaml(policy_path))
    routes = {}
    for name, route in registry.routes.items():
        fields = route.model_dump(exclude_none=True)
        fields["api_key_env"] = route.api_key_env[2:-1] if route.api_key_env else None
        routes[name] = RouteConfig(route_id=name, headers={}, **fields)

    for name, lane in policy.lanes.items():
        ids = lane.candidates
        if len(set(ids)) != len(ids):
            raise ValueError(f"lane {name!r} has duplicate candidates")
        if set(ids) - routes.keys():
            raise ValueError(f"lane {name!r} references an unknown route")
    public_models = {}
    for model, lane in policy.public_models.items():
        if lane not in policy.lanes:
            raise ValueError(f"public model {model!r} references unknown lane {lane!r}")
        public_models[model] = list(policy.lanes[lane].candidates)
    for alias, target in policy.aliases.items():
        if alias in public_models or target not in policy.public_models:
            raise ValueError(f"invalid alias {alias!r}")
        public_models[alias] = list(public_models[target])
    _add_provider_local_aliases(public_models)
    aliases = dict(policy.aliases)
    for model in policy.public_models:
        short = model.removeprefix("leyline/")
        if short != model and short not in policy.public_models:
            aliases.setdefault(short, model)
    routing = policy.routing.model_dump()
    validate_task_policy(routing["task_flags"], routes)
    return RotatorConfig(
        policy.listen_host,
        policy.listen_port,
        public_models,
        routes,
        auto_routing=_to_auto_routing_policy(routing),
        task_policy=routing["task_flags"],
        aliases=aliases,
        max_spend_cents=policy.max_spend_cents,
    )
