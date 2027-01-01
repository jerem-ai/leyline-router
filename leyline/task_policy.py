"""First-match routing by request features. No inference or prompt heuristics."""

import itertools
import json
import re
from dataclasses import dataclass

FLAGS = (
    "tools",
    "images",
    "large_input",
    "local_only",
    "task_declared",
    "coding",
    "reasoning",
    "difficult",
)
TASK_FLAGS = {"coding", "reasoning", "difficult"}


class TaskFlagError(ValueError):
    pass


def validate_task_policy(payload, routes):
    if payload is None:
        return
    if (
        not isinstance(payload, dict)
        or set(payload) != {"mode", "large_input_bytes", "rows"}
        or not isinstance(payload["mode"], str)
        or payload["mode"] not in {"off", "shadow", "enforce"}
    ):
        raise ValueError("task_flags must define mode, large_input_bytes and rows")
    if (
        type(payload["large_input_bytes"]) is not int
        or not 1 <= payload["large_input_bytes"] <= 2_000_000
    ):
        raise ValueError("task_flags.large_input_bytes must be a bounded integer")
    rows = payload["rows"]
    if not isinstance(rows, list) or not 1 <= len(rows) <= 32:
        raise ValueError("task_flags.rows must contain 1 to 32 rows")
    names = set()
    for row in rows:
        if (
            not isinstance(row, dict)
            or set(row) != {"id", "when", "candidates"}
            or not isinstance(row["id"], str)
            or not re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", row["id"])
            or row["id"] in names
        ):
            raise ValueError("invalid or duplicate task row id")
        names.add(row["id"])
        when, chain = row["when"], row["candidates"]
        if (
            not isinstance(when, dict)
            or set(when) - set(FLAGS)
            or any(type(v) is not bool for v in when.values())
        ):
            raise ValueError("task row conditions must be known boolean flags")
        if (
            not isinstance(chain, list)
            or not chain
            or any(not isinstance(r, str) or r not in routes for r in chain)
            or len(set(chain)) != len(chain)
        ):
            raise ValueError("task row must name unique known candidates")
        ranks = [
            {"local": 0, "subscription": 1, "paid": 2}.get(
                routes[r].cost_class
                if hasattr(routes[r], "cost_class")
                else routes[r].get("cost_class"),
                -1,
            )
            for r in chain
        ]
        if -1 in ranks or ranks != sorted(ranks):
            raise ValueError("task chains must order local, subscription, then paid")
    reachable = set()
    for bits in itertools.product((False, True), repeat=len(FLAGS)):
        flags = dict(zip(FLAGS, bits))
        matches = [r for r in rows if all(flags[k] == v for k, v in r["when"].items())]
        if not matches:
            raise ValueError("task table leaves a flag combination uncovered")
        reachable.add(matches[0]["id"])
    if reachable != names:
        raise ValueError("task table contains an unreachable priority row")


def declared_task_flags(body):
    declarations = []
    for key in ("leyline", "metadata", "extra_body"):
        outer = body.get(key)
        if not isinstance(outer, dict):
            continue
        for source in ([outer] if key == "leyline" else []) + [outer.get("leyline")]:
            if not isinstance(source, dict) or "task_flags" not in source:
                continue
            value = source["task_flags"]
            if (
                not isinstance(value, dict)
                or set(value) != TASK_FLAGS
                or any(type(v) is not bool for v in value.values())
            ):
                raise TaskFlagError(
                    "task_flags must contain boolean coding, reasoning and difficult"
                )
            declarations.append(value)
    if declarations and any(d != declarations[0] for d in declarations[1:]):
        raise TaskFlagError("conflicting task_flags declarations")
    return declarations[0] if declarations else None


def protocol_flags(body):
    messages = body.get("messages") or []
    tools = bool(body.get("tools") or body.get("functions")) or any(
        isinstance(m, dict)
        and (m.get("role") in {"tool", "function"} or m.get("tool_calls") or m.get("function_call"))
        for m in messages
    )
    images = any(
        isinstance(m, dict)
        and isinstance(m.get("content"), list)
        and any(
            isinstance(p, dict) and p.get("type") in {"image_url", "input_image"}
            for p in m["content"]
        )
        for m in messages
    )
    return {"tools": bool(tools), "images": images}


def mechanical_flags(body, local_only, ceiling):
    # This full-history byte flag is not a tokenizer or context-fit proof.
    content = {
        k: body[k] for k in ("messages", "tools", "functions", "response_format") if k in body
    }
    size = len(json.dumps(content, ensure_ascii=False, separators=(",", ":")).encode())
    return {
        **protocol_flags(body),
        "large_input": size > ceiling,
        "local_only": local_only,
    }, size


@dataclass(frozen=True)
class TaskSelection:
    mode: str
    row: str
    flags: dict
    input_bytes: int
    candidates: tuple
    unavailable_reason: str | None = None

    def observation(self):
        if self.unavailable_reason:
            return {
                "mode": self.mode,
                "unavailable_reason": self.unavailable_reason,
                "input_bytes": self.input_bytes,
            }
        return {
            "mode": self.mode,
            "row": self.row,
            "flags": self.flags,
            "input_bytes": self.input_bytes,
            "candidates": list(self.candidates),
        }


def select_task_policy(body, policy, constraints):
    if (
        not policy
        or policy["mode"] == "off"
        or body.get("model") not in {"leyline/auto", "auto", "rotator/auto"}
    ):
        return None
    flags, size = mechanical_flags(body, constraints.local_only, policy["large_input_bytes"])
    try:
        declared = declared_task_flags(body)
    except TaskFlagError:
        if policy["mode"] != "shadow":
            raise
        return TaskSelection("shadow", "", {}, size, (), "invalid_task_flags")
    # Missing fuzzy declarations select the default difficult flag, without
    # examining prompt words. The declared bit distinguishes this sentinel.
    flags.update(task_declared=declared is not None, coding=False, reasoning=False, difficult=True)
    if declared is not None:
        flags.update(declared)
    row = next(r for r in policy["rows"] if all(flags[k] == v for k, v in r["when"].items()))
    return TaskSelection(policy["mode"], row["id"], flags, size, tuple(row["candidates"]))
