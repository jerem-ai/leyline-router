from __future__ import annotations

import asyncio
import json
import socket
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest
import uvicorn
from fastapi.testclient import TestClient

from leyline.app import MAX_REQUEST_BYTES, create_app
from leyline.config import RotatorConfig, RouteConfig
from leyline.service import RotatorService


class UpstreamHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def do_POST(self):
        length = int(self.headers.get("content-length", "0"))
        self.rfile.read(length)
        mode = self.path.split("/")[1]
        if mode == "delay":
            time.sleep(0.2)
            return self._json(200, {"choices": [{"message": {"content": "late"}}]})
        if mode == "invalid-json":
            return self._raw(200, b"not json", "application/json")
        if mode == "invalid-choices":
            return self._json(200, {"choices": None})
        if mode == "sse":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            self._chunk(b'data: {"choices":[{"delta":{"content":"one"}}]}\n\n')
            self.server.first_chunk.set()
            self.server.release_stream.wait(2)
            try:
                for _ in range(128):
                    self._chunk(b"data: " + (b"x" * 65536) + b"\n\n")
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                self.server.disconnected.set()
            return
        if mode.startswith("status-"):
            status = int(mode.removeprefix("status-"))
            return self._json(status, {"error": "quota" if status == 429 else "failure"})
        return self._json(
            200, {"id": "chatcmpl-local", "choices": [{"message": {"content": "ok"}}]}
        )

    def _json(self, status, payload):
        self._raw(status, json.dumps(payload).encode(), "application/json")

    def _raw(self, status, body, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            self.server.disconnected.set()

    def _chunk(self, body):
        self.wfile.write(f"{len(body):X}\r\n".encode() + body + b"\r\n")
        self.wfile.flush()


@contextmanager
def upstream_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), UpstreamHandler)
    server.first_chunk = threading.Event()
    server.release_stream = threading.Event()
    server.disconnected = threading.Event()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.release_stream.set()
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()


def route(route_id, base_url, *, timeout=1, streaming=True):
    return RouteConfig(
        route_id, "local", base_url, route_id, None, timeout, 60, False, streaming, {}
    )


def config_for(*routes):
    return RotatorConfig(
        listen_host="127.0.0.1",
        listen_port=8790,
        public_models={"leyline/auto": [item.route_id for item in routes]},
        routes={item.route_id: item for item in routes},
    )


async def complete_and_close(service, body, request_id):
    try:
        result = await service.complete(body, request_id=request_id)
        return result, service.admin_routing()
    finally:
        await service.close()


@pytest.mark.parametrize(
    ("mode", "reason"),
    [
        ("status-401", "auth_error"),
        ("status-403", "auth_error"),
        ("status-413", "payload_too_large"),
        ("status-429", "quota_or_rate_limit"),
        ("status-500", "upstream_5xx"),
        ("invalid-json", "invalid_json"),
        ("invalid-choices", "invalid_choices"),
        ("delay", "timeout"),
    ],
)
def test_real_http_failures_rotate_to_success(mode, reason):
    with upstream_server() as server:
        root = f"http://127.0.0.1:{server.server_port}"
        timeout = 0.05 if mode == "delay" else 1
        service = RotatorService(
            config_for(
                route("first", f"{root}/{mode}", timeout=timeout),
                route("second", f"{root}/success"),
            )
        )

        result, routing = asyncio.run(
            complete_and_close(service, {"model": "leyline/auto", "messages": []}, "real-http")
        )

    assert result.payload["choices"][0]["message"]["content"] == "ok"
    assert routing["recent"][0]["failures"][0]["reason"].startswith(reason)


def test_real_transport_failure_rotates_to_success():
    unused = socket.socket()
    unused.bind(("127.0.0.1", 0))
    dead_port = unused.getsockname()[1]
    unused.close()
    with upstream_server() as server:
        root = f"http://127.0.0.1:{server.server_port}"
        service = RotatorService(
            config_for(
                route("first", f"http://127.0.0.1:{dead_port}"), route("second", f"{root}/success")
            )
        )
        result, routing = asyncio.run(
            complete_and_close(service, {"model": "leyline/auto", "messages": []}, "transport")
        )
    assert result.payload is not None
    assert routing["recent"][0]["failures"][0]["reason"].startswith("connect_error")


def test_native_sse_arrives_before_upstream_closes_and_cancel_closes_upstream():
    with upstream_server() as upstream:
        root = f"http://127.0.0.1:{upstream.server_port}"
        service = RotatorService(config_for(route("sse", f"{root}/sse")))
        app = create_app(service=service)
        with running_app(app) as base_url:
            started = time.monotonic()
            with httpx.stream(
                "POST",
                f"{base_url}/v1/chat/completions",
                json={"model": "leyline/auto", "messages": [], "stream": True},
                timeout=2,
                trust_env=False,
            ) as response:
                first = next(response.iter_bytes())
                elapsed = time.monotonic() - started
                assert b"one" in first
                assert elapsed < 0.5
            upstream.release_stream.set()
            assert upstream.disconnected.wait(3)


def test_request_boundary_accepts_exact_limit_and_rejects_one_byte_over():
    class GoodClient:
        async def request(self, route, payload, request_id, caller="unknown"):
            from leyline.service import UpstreamResult

            return UpstreamResult(route, 200, payload={"choices": [{"message": {"content": "ok"}}]})

    selected = route("only", "http://unused.invalid")
    client = TestClient(
        create_app(service=RotatorService(config_for(selected), upstream_client=GoodClient()))
    )
    body = {"model": "leyline/auto", "messages": [], "padding": ""}
    empty = json.dumps(body, separators=(",", ":")).encode()
    body["padding"] = "x" * (MAX_REQUEST_BYTES - len(empty))
    exact = json.dumps(body, separators=(",", ":")).encode()

    accepted = client.post(
        "/v1/chat/completions",
        content=exact,
        headers={"Content-Type": "application/json", "X-Request-Id": "edge.case:1"},
    )
    rejected = client.post(
        "/v1/chat/completions", content=exact + b" ", headers={"Content-Type": "application/json"}
    )

    assert len(exact) == MAX_REQUEST_BYTES
    assert accepted.status_code == 200
    assert accepted.headers["X-Request-Id"] == "edge.case:1"
    assert rejected.status_code == 413
    assert rejected.json()["error"]["code"] == "request_too_large"


def test_large_image_envelope_requires_an_all_vision_chain():
    class GoodClient:
        async def request(self, route, payload, request_id, caller="unknown"):
            from leyline.service import UpstreamResult

            return UpstreamResult(route, 200, payload={"choices": [{"message": {"content": "ok"}}]})

    selected = route("vision", "http://unused.invalid")
    selected.capabilities["vision"] = True
    cfg = config_for(selected)
    body = {"model": "leyline/auto", "messages": [{"role": "user", "content": "李" * 400000}]}
    with TestClient(
        create_app(service=RotatorService(cfg, upstream_client=GoodClient()))
    ) as client:
        assert client.post("/v1/chat/completions", json=body).status_code == 200
        selected.capabilities["vision"] = False
        assert client.post("/v1/chat/completions", json=body).status_code == 413
        selected.capabilities["vision"] = True
        body["messages"][0]["content"] = "x" * (6 * MAX_REQUEST_BYTES)
        assert client.post("/v1/chat/completions", json=body).status_code == 413


def test_public_validation_errors_have_stable_shape_and_request_id():
    selected = route("only", "http://unused.invalid")
    client = TestClient(
        create_app(service=RotatorService(config_for(selected), upstream_client=object()))
    )

    malformed = client.post(
        "/v1/chat/completions", content=b"{", headers={"Content-Type": "application/json"}
    )
    unknown = client.post(
        "/v1/chat/completions",
        json={"model": "odd/model", "messages": []},
        headers={"X-Request-Id": "known-id"},
    )

    assert malformed.status_code == 400
    assert malformed.json()["error"]["code"] == "invalid_json"
    assert malformed.headers["X-Request-Id"] == malformed.json()["error"]["request_id"]
    assert unknown.status_code == 400
    assert unknown.json()["error"]["code"] == "unknown_model"
    assert unknown.headers["X-Request-Id"] == "known-id"


@contextmanager
def running_app(app):
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    sock.listen()
    port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, log_level="error", ws="none"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    deadline = time.time() + 3
    while not server.started and time.time() < deadline:
        time.sleep(0.01)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=3)


def test_provider_auth_and_fallback_payloads_are_isolated(monkeypatch):
    from leyline.service import UpstreamClient

    first = route("first", "http://first.invalid/v1")
    first.api_key_env = "TEST_PROVIDER_KEY"
    first.non_thinking_defaults = {"temperature": 0.15}
    second = route("second", "http://second.invalid/v1")
    seen = []
    value = "example"
    monkeypatch.setenv(first.api_key_env, value)

    def handle(request):
        seen.append((request.headers.get("authorization"), json.loads(request.content)))
        if len(seen) == 1:
            return httpx.Response(503, json={"error": "unavailable"})
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    transport = httpx.MockTransport(handle)
    upstream = UpstreamClient(transport=transport)
    service = RotatorService(config_for(first, second), upstream)
    with TestClient(create_app(service=service)) as client:
        result = client.post(
            "/v1/chat/completions",
            json={
                "model": "leyline/auto",
                "reasoning_effort": "none",
                "messages": [],
                "metadata": {"leyline": {"constraints": {"allowed_providers": ["local"]}}},
            },
        )
        assert result.status_code == 200
        assert result.json()["model"] == "leyline/auto"
        assert result.headers["X-Leyline-Route"] == "second"
        assert value not in client.get("/admin/routing").text
    assert [auth for auth, _ in seen] == ["Bearer " + value, None]
    assert seen[0][1]["temperature"] == 0.15
    assert "temperature" not in seen[1][1]
    assert all("metadata" not in payload for _, payload in seen)


@pytest.mark.parametrize("model,stream", [(None, True), ([], False), ("leyline/auto", "false")])
def test_malformed_options_return_bad_request(model, stream):
    cfg = config_for(route("only", "http://unused.invalid"))
    with TestClient(create_app(service=RotatorService(cfg, upstream_client=object()))) as client:
        response = client.post(
            "/v1/chat/completions", json={"model": model, "stream": stream, "messages": []}
        )
    assert response.status_code == 400
