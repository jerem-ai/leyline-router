"""Provider transport, policy checks and ordered failover."""

from __future__ import annotations

import json
import os
import time
import uuid
from collections import Counter, deque
from collections.abc import AsyncIterator, Iterable
from dataclasses import dataclass
from typing import Any

import httpx

from .config import RotatorConfig, RouteConfig
from .constraints import request_constraints
from .task_policy import protocol_flags, select_task_policy


@dataclass(slots=True)
class RouteFailure(Exception):
    route_id: str
    provider: str
    reason: str
    status_code: int | None = None
    retryable: bool = True


class AllRoutesFailedError(Exception):
    def __init__(self, model_id: str, failures: list[RouteFailure]):
        self.model_id = model_id
        self.failures = failures
        super().__init__(f"all routes failed for {model_id}")


@dataclass(slots=True)
class RouteState:
    unhealthy_until: float = 0.0
    last_failure: str | None = None
    last_status_code: int | None = None

    def healthy(self, now: float) -> bool:
        return self.unhealthy_until <= now


@dataclass(slots=True)
class UpstreamResult:
    route: RouteConfig
    status_code: int
    payload: dict[str, Any] | None = None
    text: str | None = None
    content_type: str = "application/json"
    stream_chunks: AsyncIterator[bytes] | Iterable[bytes] | None = None


@dataclass(frozen=True, slots=True)
class RoutingDecision:
    intent: str = "general"
    confidence: float = 0.0
    effort: str = "medium"
    rescue: bool = False
    source: str = "heuristic"


class UpstreamClient:
    def __init__(self, *, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self._client = httpx.AsyncClient(trust_env=False, transport=transport)

    async def close(self) -> None:
        await self._client.aclose()

    async def request(
        self,
        route: RouteConfig,
        payload: dict[str, Any],
        request_id: str,
    ) -> UpstreamResult:
        headers = {"Content-Type": "application/json", "X-Request-Id": request_id, **route.headers}
        if route.api_key_env:
            api_key = os.environ.get(route.api_key_env, "")
            if not api_key:
                raise RouteFailure(
                    route.route_id, route.provider, f"missing_env:{route.api_key_env}"
                )
            headers["Authorization"] = f"Bearer {api_key}"

        try:
            if payload.get("stream") and route.supports_streaming:
                stream = self._client.stream(
                    "POST",
                    f"{route.base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=route.timeout_seconds,
                )
                response = await stream.__aenter__()
                if response.status_code >= 300:
                    try:
                        body = (await response.aread())[:65536]
                    finally:
                        await stream.__aexit__(None, None, None)
                    raise _classify_http_error(
                        route, response.status_code, body.decode("utf-8", "replace")
                    )

                if (
                    response.headers.get("content-type", "").split(";")[0].strip().lower()
                    != "text/event-stream"
                ):
                    await stream.__aexit__(None, None, None)
                    raise _retryable_failure(route, "invalid_stream")

                async def chunks() -> AsyncIterator[bytes]:
                    try:
                        async for chunk in response.aiter_bytes():
                            yield chunk
                    finally:
                        await stream.__aexit__(None, None, None)

                return UpstreamResult(
                    route=route,
                    status_code=response.status_code,
                    stream_chunks=chunks(),
                    content_type=response.headers.get("content-type", "text/event-stream"),
                )

            response = await self._client.post(
                f"{route.base_url}/chat/completions",
                headers=headers,
                json=payload,
                timeout=route.timeout_seconds,
            )
        except httpx.TimeoutException as exc:
            raise _retryable_failure(route, f"timeout: {exc.__class__.__name__}") from exc
        except httpx.ConnectError as exc:
            raise _retryable_failure(route, f"connect_error: {exc.__class__.__name__}") from exc
        except httpx.TransportError as exc:
            raise _retryable_failure(route, f"transport_error: {exc.__class__.__name__}") from exc

        body_text = response.text
        if response.status_code >= 300:
            raise _classify_http_error(route, response.status_code, body_text)
        try:
            payload_data = response.json()
        except ValueError as exc:
            raise _retryable_failure(route, "invalid_json") from exc
        if (
            not isinstance(payload_data, dict)
            or not isinstance(payload_data.get("choices"), list)
            or not payload_data["choices"]
            or not all(
                isinstance(c, dict) and isinstance(c.get("message"), dict)
                for c in payload_data["choices"]
            )
        ):
            raise _retryable_failure(route, "invalid_choices")
        return UpstreamResult(
            route=route,
            status_code=response.status_code,
            payload=payload_data,
            content_type=response.headers.get("content-type", "application/json"),
        )


def _retryable_failure(route: RouteConfig, reason: str) -> RouteFailure:
    return RouteFailure(route.route_id, route.provider, reason, retryable=True)


def _classify_http_error(route: RouteConfig, status_code: int, body_text: str) -> RouteFailure:
    lowered = body_text.lower()
    quota_terms = ("quota", "credit", "insufficient", "billing")
    auth_terms = ("unauthorized", "invalid api key", "authentication", "forbidden")
    if status_code == 413:
        return RouteFailure(
            route.route_id,
            route.provider,
            "payload_too_large",
            status_code=status_code,
            retryable=False,
        )
    if status_code == 429 or any(term in lowered for term in quota_terms):
        return RouteFailure(
            route.route_id, route.provider, "quota_or_rate_limit", status_code=status_code
        )
    if status_code in (401, 403) or any(term in lowered for term in auth_terms):
        return RouteFailure(route.route_id, route.provider, "auth_error", status_code=status_code)
    if status_code >= 500:
        return RouteFailure(route.route_id, route.provider, "upstream_5xx", status_code=status_code)
    return RouteFailure(
        route.route_id,
        route.provider,
        f"http_{status_code}",
        status_code=status_code,
        retryable=False,
    )


class RotatorService:
    def __init__(
        self,
        config: RotatorConfig,
        upstream_client: UpstreamClient | None = None,
    ):
        self.config = config
        self.upstream_client = upstream_client or UpstreamClient()
        self.remaining_cents = config.max_spend_cents
        self.route_states = {route_id: RouteState() for route_id in config.routes}
        self._routing_stats = {
            "requests_total": 0,
            "success_total": 0,
            "failed_total": 0,
            "frontier_eligible_total": 0,
            "frontier_used_total": 0,
            "models": Counter(),
            "intents": Counter(),
            "efforts": Counter(),
            "decision_sources": Counter(),
            "route_success": Counter(),
            "route_failure": Counter(),
            "route_omitted": Counter(),
            "skip_reasons": Counter(),
        }
        self._recent_routing = deque(maxlen=200)

    def list_models(self) -> list[dict[str, Any]]:
        return [
            {"id": model_id, "object": "model", "owned_by": "leyline"}
            for model_id in self.config.public_models
        ]

    def admin_routing(self) -> dict[str, Any]:
        return {
            "remaining_cents": self.remaining_cents,
            "summary": {
                "requests_total": self._routing_stats["requests_total"],
                "success_total": self._routing_stats["success_total"],
                "failed_total": self._routing_stats["failed_total"],
                "frontier_eligible_total": self._routing_stats["frontier_eligible_total"],
                "frontier_used_total": self._routing_stats["frontier_used_total"],
                "models": dict(self._routing_stats["models"]),
                "intents": dict(self._routing_stats["intents"]),
                "efforts": dict(self._routing_stats["efforts"]),
                "decision_sources": dict(self._routing_stats["decision_sources"]),
            },
            "routes": {
                "success": dict(self._routing_stats["route_success"]),
                "failure": dict(self._routing_stats["route_failure"]),
                "omitted": dict(self._routing_stats["route_omitted"]),
                "skip_reasons": dict(self._routing_stats["skip_reasons"]),
            },
            "recent": list(self._recent_routing),
        }

    def _route_skip_reason(
        self, model_id: str, route: RouteConfig, now: float, decision: RoutingDecision
    ) -> str | None:
        state = self.route_states[route.route_id]
        if route.disabled:
            return "disabled"
        if not self._route_allowed_for_request(model_id, route, decision):
            return "routing_policy"
        if not state.healthy(now):
            return "cooldown"
        return None

    def _route_allowed_for_request(
        self, model_id: str, route: RouteConfig, decision: RoutingDecision
    ) -> bool:
        if decision.source == "task_policy":
            return True
        if not self.config.auto_routing.enabled:
            return True
        if model_id not in {"leyline/auto", "auto", "rotator/auto"}:
            return True

        gated_tiers = self.config.auto_routing.gated_tiers or set()
        tier = str(route.capabilities.get("tier") or "")
        if tier not in gated_tiers:
            return True

        return self._frontier_gate_open(decision)

    def _frontier_gate_open(self, decision: RoutingDecision) -> bool:
        policy = self.config.auto_routing
        if decision.rescue:
            return True
        if decision.effort in (policy.high_effort or set()):
            return True
        return bool(
            decision.intent == "reasoning"
            and decision.confidence >= policy.reasoning_confidence_threshold
        )

    def _mark_failure(self, route: RouteConfig, failure: RouteFailure) -> None:
        state = self.route_states[route.route_id]
        state.last_failure = failure.reason
        state.last_status_code = failure.status_code
        if failure.retryable:
            state.unhealthy_until = time.time() + route.cooldown_seconds

    def _cooldown_rescue_routes(
        self,
        model_id: str,
        candidates: list[RouteConfig],
        now: float,
        decision: RoutingDecision,
    ) -> list[RouteConfig]:
        """Try recoverable cooled routes when cooldown filtering would fail closed."""
        rescue = []
        for route in candidates:
            state = self.route_states[route.route_id]
            if route.disabled or state.healthy(now):
                continue
            if not self._route_allowed_for_request(model_id, route, decision):
                continue
            if state.last_failure and (
                state.last_failure.startswith("missing_env:") or state.last_failure == "auth_error"
            ):
                continue
            rescue.append(route)
        if decision.source == "task_policy":
            return rescue
        return sorted(rescue, key=lambda route: self.route_states[route.route_id].unhealthy_until)

    def _reserve(self, route: RouteConfig) -> bool:
        """Charge before dispatch. No await splits the check and decrement."""
        if route.cost_class != "paid":
            return True
        cost = route.reserve_cents
        if cost <= 0 or cost > self.remaining_cents:
            return False
        self.remaining_cents -= cost
        return True

    async def complete(self, body: dict[str, Any], request_id: str | None = None) -> UpstreamResult:
        model = body.get("model")
        if not isinstance(model, str) or model not in self.config.public_models:
            raise KeyError("model")
        canonical = self.config.aliases.get(model, model)
        constraints = request_constraints(body)
        selection = select_task_policy(
            {**body, "model": canonical}, self.config.task_policy, constraints
        )
        enforced = selection and selection.mode == "enforce"
        if enforced:
            decision = RoutingDecision(source="task_policy")
            chain = selection.candidates
        else:
            decision = classify_request(body)
            chain = self.config.public_models[model]

        # Narrow the chain before considering recovery. A cooled route must
        # satisfy the same privacy and protocol checks as a healthy route.
        now = time.time()
        flags = selection.flags if selection and selection.flags else protocol_flags(body)
        eligible, cooled, omitted = [], [], []
        for name in chain:
            route = self.config.routes[name]
            if not constraints.permits(route):
                reason = "request_constraints"
            elif flags["tools"] and route.capabilities.get("tool_calls") is not True:
                reason = "tool_protocol_unsupported"
            elif flags["images"] and route.capabilities.get("vision") is not True:
                reason = "image_protocol_unsupported"
            else:
                reason = self._route_skip_reason(canonical, route, now, decision)
            if reason is None:
                eligible.append(route)
            else:
                omitted.append({"route_id": name, "reason": reason})
                if reason == "cooldown":
                    cooled.append(route)
        if not eligible:
            eligible = self._cooldown_rescue_routes(canonical, cooled, now, decision)
            rescued = {route.route_id for route in eligible}
            omitted = [s for s in omitted if s["route_id"] not in rescued]

        self._record_request_start(
            model, decision, omitted, any(_route_tier(r) == "frontier" for r in eligible)
        )
        failures = []
        event = {
            "model": model,
            "constraints": constraints.observation(),
            "omitted_routes": omitted,
            "frontier_used": False,
            "winner": None,
            "status": "failed",
        }
        if selection:
            event["task_policy"] = selection.observation()
        rid = request_id or uuid.uuid4().hex
        for route in eligible:
            payload = _upstream_body(body, route)
            payload["model"] = route.upstream_model
            if not route.supports_streaming:
                payload["stream"] = False
                payload.pop("stream_options", None)
            try:
                if not self._reserve(route):
                    raise RouteFailure(
                        route.route_id, route.provider, "budget_exhausted", retryable=False
                    )
                result = await self.upstream_client.request(route, payload, rid)
            except RouteFailure as failure:
                self._mark_failure(route, failure)
                failures.append(failure)
                self._record_failure(failure)
                continue
            self.route_states[route.route_id] = RouteState()
            self._record_success(route)
            event.update(
                status="success",
                winner={"route_id": route.route_id},
                frontier_used=_route_tier(route) == "frontier",
            )
            break
        else:
            result = None
        event["failures"] = [_failure_payload(f) for f in failures]
        self._record_request_end(event)
        if result is None:
            raise AllRoutesFailedError(model, failures)
        return result

    def _record_request_start(
        self,
        model_id: str,
        decision: RoutingDecision,
        omitted: list[dict[str, str]],
        frontier_eligible: bool,
    ) -> None:
        self._routing_stats["requests_total"] += 1
        self._routing_stats["models"][model_id] += 1
        self._routing_stats["intents"][decision.intent] += 1
        self._routing_stats["efforts"][decision.effort] += 1
        self._routing_stats["decision_sources"][decision.source] += 1
        if frontier_eligible:
            self._routing_stats["frontier_eligible_total"] += 1
        for item in omitted:
            self._routing_stats["route_omitted"][item["route_id"]] += 1
            self._routing_stats["skip_reasons"][item["reason"]] += 1

    def _record_success(self, route: RouteConfig) -> None:
        self._routing_stats["route_success"][route.route_id] += 1

    def _record_failure(self, failure: RouteFailure) -> None:
        self._routing_stats["route_failure"][failure.route_id] += 1

    def _record_request_end(self, event: dict[str, Any]) -> None:
        if event["status"] == "success":
            self._routing_stats["success_total"] += 1
        else:
            self._routing_stats["failed_total"] += 1
        if event.get("frontier_used"):
            self._routing_stats["frontier_used_total"] += 1
        self._recent_routing.appendleft(event)

    async def close(self) -> None:
        close = getattr(self.upstream_client, "close", None)
        if close:
            await close()


def classify_request(body: dict[str, Any]) -> RoutingDecision:
    metadata = _leyline_metadata(body)
    routing = metadata.get("routing")
    # A caller ID does not influence routing.
    explicit = (
        routing
        if isinstance(routing, dict)
        else {k: v for k, v in metadata.items() if k not in {"caller", "constraints", "task_flags"}}
    )

    intent = (
        _normalized_string(explicit.get("intent"))
        or _normalized_string(explicit.get("task"))
        or "general"
    )
    effort = (
        _normalized_string(explicit.get("effort"))
        or _normalized_string(body.get("reasoning_effort"))
        or "medium"
    )
    rescue = bool(
        explicit.get("rescue") or explicit.get("retry") or explicit.get("prior_attempt_failed")
    )
    source = "explicit" if explicit else "heuristic"
    confidence = _optional_float(explicit.get("confidence"))

    if intent == "general":
        inferred_intent, inferred_confidence = _infer_intent_from_messages(
            body.get("messages") or []
        )
        intent = inferred_intent
        confidence = max(confidence or 0.0, inferred_confidence)
    elif confidence is None:
        confidence = 1.0

    if confidence is None:
        confidence = 0.0

    if effort not in {"low", "medium", "high", "xhigh"}:
        effort = "medium"
    if intent not in {"general", "reasoning", "code", "summary", "tool"}:
        intent = "general"

    return RoutingDecision(
        intent=intent,
        confidence=round(max(0.0, min(1.0, confidence)), 3),
        effort=effort,
        rescue=rescue,
        source=source,
    )


def _leyline_metadata(body: dict[str, Any]) -> dict[str, Any]:
    for key in ("leyline", "metadata", "extra_body"):
        value = body.get(key)
        if isinstance(value, dict):
            nested = value.get("leyline")
            if isinstance(nested, dict):
                return nested
            if key == "leyline":
                return value
    return {}


def _upstream_body(body: dict[str, Any], route: RouteConfig | None = None) -> dict[str, Any]:
    """Strip routing hints before forwarding a request."""
    upstream = dict(body)
    upstream.pop("leyline", None)
    for key in ("metadata", "extra_body"):
        value = upstream.get(key)
        if isinstance(value, dict) and "leyline" in value:
            rest = {k: v for k, v in value.items() if k != "leyline"}
            if rest:
                upstream[key] = rest
            else:
                upstream.pop(key)
    # Ollama's OpenAI converter supplies temperature/top_p=1 when omitted.
    # Each attempt starts from the caller body so one route's defaults never
    # become explicit settings on a fallback route. Nested reasoning takes
    # precedence over reasoning_effort in that converter.
    reasoning = body.get("reasoning")
    effort = (
        reasoning.get("effort") if isinstance(reasoning, dict) else body.get("reasoning_effort")
    )
    if route is not None and effort == "none":
        for key, value in route.non_thinking_defaults.items():
            upstream.setdefault(key, value)
    return upstream


def _infer_intent_from_messages(messages: list[Any]) -> tuple[str, float]:
    text = " ".join(
        str(message.get("content", "")) for message in messages if isinstance(message, dict)
    ).lower()
    if not text:
        return "general", 0.0
    reasoning_terms = (
        "reason through",
        "think deeply",
        "analyze",
        "architecture",
        "tradeoff",
        "plan",
        "prove",
        "debug",
        "root cause",
    )
    hits = sum(1 for term in reasoning_terms if term in text)
    if hits >= 2:
        return "reasoning", 0.86
    if hits == 1:
        return "reasoning", 0.62
    return "general", 0.25


def _normalized_string(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    value = value.strip().lower()
    return value or None


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _failure_payload(failure: RouteFailure) -> dict[str, Any]:
    return {
        "route_id": failure.route_id,
        "provider": failure.provider,
        "reason": failure.reason,
        "status_code": failure.status_code,
        "retryable": failure.retryable,
    }


def _route_tier(route: RouteConfig) -> str:
    return str(route.capabilities.get("tier") or "")


async def buffered_stream(response: dict[str, Any], model_id: str) -> AsyncIterator[bytes]:
    """Turn a complete response into a delta and a finish event per choice."""
    base = {
        "id": response.get("id") or "chatcmpl-" + uuid.uuid4().hex,
        "object": "chat.completion.chunk",
        "created": response.get("created") or int(time.time()),
        "model": model_id,
    }
    deltas, finishes = [], []
    for i, choice in enumerate(response["choices"]):
        index = choice.get("index", i)
        message = {"role": "assistant", **choice["message"]}
        if isinstance(message.get("tool_calls"), list):
            message["tool_calls"] = [
                {"index": j, **call} for j, call in enumerate(message["tool_calls"])
            ]
        deltas.append({"index": index, "delta": message, "finish_reason": None})
        finishes.append(
            {"index": index, "delta": {}, "finish_reason": choice.get("finish_reason") or "stop"}
        )
    final = {**base, "choices": finishes}
    if "usage" in response:
        final["usage"] = response["usage"]
    for chunk in ({**base, "choices": deltas}, final):
        yield ("data: " + json.dumps(chunk) + "\n\n").encode()
    yield b"data: [DONE]\n\n"
