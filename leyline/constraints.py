"""Caller ceilings apply to every route, including recovery attempts."""

import re
from dataclasses import dataclass

from .config import RouteConfig


class RequestConstraintError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class RequestConstraints:
    local_only: bool = False
    allow_paid: bool = True
    allow_subscription: bool = True
    upstream_model: str | None = None
    allowed_providers: tuple[str, ...] | None = None

    def permits(self, route: RouteConfig) -> bool:
        if self.allowed_providers is not None and route.provider not in self.allowed_providers:
            return False
        if self.local_only and route.cost_class != "local":
            return False
        # Unknown billing cannot satisfy a caller's restricted ceiling.
        if not self.allow_paid and route.cost_class not in {"local", "subscription"}:
            return False
        if not self.allow_subscription and route.cost_class not in {"local", "paid"}:
            return False
        return self.upstream_model is None or route.upstream_model == self.upstream_model

    def observation(self) -> dict[str, bool]:
        return {
            "local_only": self.local_only,
            "allow_paid": self.allow_paid,
            "allow_subscription": self.allow_subscription,
            "model_pinned": self.upstream_model is not None,
            "provider_restricted": self.allowed_providers is not None,
        }


def request_constraints(body: dict) -> RequestConstraints:
    declarations = []
    for key in ("leyline", "metadata", "extra_body"):
        outer = body.get(key)
        if not isinstance(outer, dict):
            continue
        sources = ([outer] if key == "leyline" else []) + [outer.get("leyline")]
        for metadata in sources:
            if not isinstance(metadata, dict) or "constraints" not in metadata:
                continue
            value = metadata["constraints"]
            if not isinstance(value, dict):
                raise RequestConstraintError("constraints must be an object")
            if set(value) - {
                "local_only",
                "allow_paid",
                "allow_subscription",
                "upstream_model",
                "allowed_providers",
            }:
                raise RequestConstraintError("unknown constraint field")
            for flag in ("local_only", "allow_paid", "allow_subscription"):
                if flag in value and type(value[flag]) is not bool:
                    raise RequestConstraintError("constraint flags must be boolean")
            pin = value.get("upstream_model")
            if "upstream_model" in value and (
                not isinstance(pin, str)
                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/+@-]{0,499}", pin)
            ):
                raise RequestConstraintError("upstream_model must be an exact model ID")
            normalized = dict(value)
            if "allowed_providers" in value:
                providers = value["allowed_providers"]
                if (
                    not isinstance(providers, list)
                    or len(providers) > 32
                    or any(
                        not isinstance(p, str) or not re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,99}", p)
                        for p in providers
                    )
                    or len(set(providers)) != len(providers)
                ):
                    raise RequestConstraintError(
                        "allowed_providers must be an array of unique provider IDs"
                    )
                normalized["allowed_providers"] = tuple(sorted(providers))
            declarations.append(RequestConstraints(**normalized))
    if declarations and any(item != declarations[0] for item in declarations[1:]):
        raise RequestConstraintError("conflicting constraint declarations")
    return declarations[0] if declarations else RequestConstraints()
