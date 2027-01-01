from __future__ import annotations

import asyncio
import json
import re
import uuid
from contextlib import asynccontextmanager
from urllib.parse import quote

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from .config import RotatorConfig, load_config
from .constraints import RequestConstraintError
from .service import AllRoutesFailedError, RotatorService, buffered_stream
from .task_policy import TaskFlagError

MAX_REQUEST_BYTES = 1024 * 1024
MAX_IMAGE_REQUEST_BYTES = 6 * MAX_REQUEST_BYTES
REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")


class CompletionDisconnected(Exception):
    pass


def create_app(
    config_path: str | None = None,
    *,
    config: RotatorConfig | None = None,
    service: RotatorService | None = None,
) -> FastAPI:
    if service is None:
        if config is None and config_path is None:
            raise ValueError("supply a config or config_path")
        service = RotatorService(config or load_config(config_path))
    bound_service = service

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        try:
            yield
        finally:
            await bound_service.close()

    app = FastAPI(title="Leyline", version="0.1.0", lifespan=lifespan)
    app.state.rotator_service = bound_service

    @app.get("/health")
    async def health() -> dict[str, bool]:
        return {"ok": True}

    @app.get("/admin/routing")
    async def admin_routing() -> dict:
        return bound_service.admin_routing()

    @app.get("/v1/models")
    async def list_models() -> dict:
        return {"object": "list", "data": bound_service.list_models()}

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        client_request_id = request.headers.get("X-Request-Id")
        request_id = client_request_id or uuid.uuid4().hex
        if not REQUEST_ID_RE.fullmatch(request_id):
            return _error(
                400,
                "invalid_request_id",
                "X-Request-Id must be 1 to 128 safe ASCII characters",
                uuid.uuid4().hex,
            )
        content_length = request.headers.get("content-length")
        if (
            content_length
            and content_length.isdigit()
            and int(content_length) > MAX_IMAGE_REQUEST_BYTES
        ):
            return _error(
                413,
                "request_too_large",
                f"request body exceeds {MAX_IMAGE_REQUEST_BYTES} bytes",
                request_id,
            )
        raw = bytearray()
        async for chunk in request.stream():
            raw.extend(chunk)
            if len(raw) > MAX_IMAGE_REQUEST_BYTES:
                return _error(
                    413,
                    "request_too_large",
                    f"request body exceeds {MAX_IMAGE_REQUEST_BYTES} bytes",
                    request_id,
                )
        try:
            body = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError):
            return _error(400, "invalid_json", "request body must be valid JSON", request_id)
        if not isinstance(body, dict):
            return _error(400, "invalid_request", "request body must be a JSON object", request_id)
        if not isinstance(body.get("messages"), list):
            return _error(400, "invalid_messages", "messages must be an array", request_id)
        public_model = body.get("model")
        routes = (
            bound_service.config.public_models.get(public_model, [])
            if isinstance(public_model, str)
            else []
        )
        if len(raw) > MAX_REQUEST_BYTES and (
            not routes
            or not all(
                bound_service.config.routes[r].capabilities.get("vision") is True for r in routes
            )
        ):
            return _error(413, "request_too_large", "text request exceeds size limit", request_id)

        if not isinstance(public_model, str):
            return _error(400, "unknown_model", "model must be a string", request_id)
        if type(body.get("stream", False)) is not bool:
            return _error(400, "invalid_stream", "stream must be a boolean", request_id)
        try:
            completion = bound_service.complete(body, request_id=request_id)
            result = await _complete_connected(request, completion)
        except TaskFlagError as exc:
            return _error(400, "invalid_task_flags", str(exc), request_id)
        except RequestConstraintError as exc:
            return _error(400, "invalid_constraints", str(exc), request_id)
        except KeyError as exc:
            return _error(
                400, "unknown_model", f"unknown or missing model: {exc.args[0]}", request_id
            )
        except CompletionDisconnected:
            return _error(499, "caller_disconnected", "completion caller disconnected", request_id)
        except AllRoutesFailedError as exc:
            response = _error(
                502,
                "all_routes_failed",
                "all eligible routes failed",
                request_id,
                model=exc.model_id,
                failures=[
                    {
                        "route_id": failure.route_id,
                        "provider": failure.provider,
                        "reason": failure.reason,
                        "status_code": failure.status_code,
                    }
                    for failure in exc.failures
                ],
            )

            return response

        response_headers = {
            "X-Request-Id": request_id,
            "X-Leyline-Route": result.route.route_id,
            "X-Leyline-Provider": result.route.provider,
            "X-Leyline-Upstream-Model": quote(result.route.upstream_model, safe="/:._+-@"),
            "X-Leyline-Cost-Class": result.route.cost_class,
        }
        if body.get("stream"):
            chunks = result.stream_chunks
            if chunks is None and result.payload is not None:
                chunks = buffered_stream(result.payload, public_model)
            if chunks is None:
                return _error(
                    502,
                    "empty_upstream_stream",
                    "upstream returned no streamable result",
                    request_id,
                )
            return StreamingResponse(
                chunks,
                media_type="text/event-stream",
                headers=response_headers,
            )

        if result.payload is None:
            return _error(
                502, "empty_upstream_response", "upstream returned an empty payload", request_id
            )
        payload = dict(result.payload)
        payload["model"] = public_model
        return JSONResponse(status_code=200, content=payload, headers=response_headers)

    return app


async def _complete_connected(request: Request, completion):
    """Cancel pending upstream work when the client disconnects."""
    task = asyncio.create_task(completion)
    try:
        while not task.done():
            if await request.is_disconnected():
                raise CompletionDisconnected("completion caller disconnected")
            await asyncio.wait({task}, timeout=0.1)
        return await task
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


def _error(status_code: int, code: str, message: str, request_id: str, **details) -> JSONResponse:
    error = {
        "message": message,
        "type": "leyline_error",
        "code": code,
        "request_id": request_id,
        **details,
    }
    return JSONResponse(
        status_code=status_code,
        content={"error": error},
        headers={"X-Request-Id": request_id},
    )
