import asyncio
import contextlib
import contextvars
import http.client
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

import pytest

import vcr.patch
from vcr import ContextCassette
from vcr.cassette import Cassette
from vcr.errors import CannotOverwriteExistingCassetteException
from vcr.patch import PATCHER_NAMES, CassettePatcherBuilder
from vcr.record_mode import RecordMode
from vcr.request import Request
from vcr.stubs import VCRHTTPResponse

httpx = pytest.importorskip("httpx")
requests = pytest.importorskip("requests")
urllib3 = pytest.importorskip("urllib3")

_RECORDED_SKIP_PATCHERS = tuple(name for name in PATCHER_NAMES if name not in {"requests", "httpx"})


class _StreamingServer:
    def __init__(self):
        self.release_response_chunk = threading.Event()
        self.received_paths = []
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), self._make_handler())
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def _make_handler(self):
        state = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def _write_chunk(self, chunk):
                self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
                self.wfile.flush()

            def do_GET(self):
                state.received_paths.append(self.path)
                if self.path == "/stream-response":
                    self.send_response(200)
                    self.send_header("Transfer-Encoding", "chunked")
                    self.send_header("Content-Type", "application/octet-stream")
                    self.end_headers()
                    self._write_chunk(b"chunk-1")
                    if state.release_response_chunk.wait(timeout=5.0):
                        self._write_chunk(b"chunk-2")
                    else:
                        self._write_chunk(b"timed-out")
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                    return

                payload = b"ok"
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, format, *args):
                return None

        return Handler

    def stop(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def streaming_server():
    server = _StreamingServer()
    yield server
    server.stop()


@contextlib.contextmanager
def _patched(cassette):
    with contextlib.ExitStack() as stack:
        for patcher in CassettePatcherBuilder(cassette).build():
            stack.enter_context(patcher)
        yield


@contextlib.contextmanager
def _installed(context_cassette):
    context_cassette.install()
    try:
        yield context_cassette
    finally:
        context_cassette.uninstall()


def test_context_cassette_api_and_external_context_var(streaming_server):
    external_var = contextvars.ContextVar("external_cassette", default=None)
    proxy = ContextCassette(context_var=external_var, skip_patchers=_RECORDED_SKIP_PATCHERS)

    assert proxy.context_var is external_var
    assert proxy.current() is None
    assert proxy.is_active is False
    assert proxy.is_installed is False
    assert len(proxy) == 0

    cassette = Cassette("external", record_mode=RecordMode.ALL)
    # Direct ContextVar manipulation works alongside proxy.use().
    token = external_var.set(cassette)
    try:
        assert proxy.current() is cassette
        assert proxy.is_active is True
        assert proxy.path == "external"
        # Pausing the target cassette deactivates the proxy as well.
        cassette.is_active = False
        assert proxy.is_active is False
        cassette.is_active = True
        assert proxy.is_active is True
    finally:
        external_var.reset(token)

    assert proxy.is_active is False

    # Passing both context_var and cassette_getter is rejected.
    with pytest.raises(ValueError, match="not both"):
        ContextCassette(context_var=external_var, cassette_getter=external_var.get)

    # Custom cassette_getter routes dynamically and disables set/reset/use.
    getter_proxy = ContextCassette(cassette_getter=external_var.get, skip_patchers=_RECORDED_SKIP_PATCHERS)
    assert getter_proxy.context_var is None
    with pytest.raises(RuntimeError, match="cassette_getter"):
        getter_proxy.set(cassette)
    with _installed(getter_proxy):
        assert getter_proxy.is_installed is True
        token = external_var.set(cassette)
        try:
            assert requests.get(f"{streaming_server.url}/via-getter").status_code == 200
        finally:
            external_var.reset(token)
    assert getter_proxy.is_installed is False
    assert [req.path for req in cassette.requests] == ["/via-getter"]


def test_context_cassette_unmatched_playback_error_delegates_metadata(streaming_server):
    proxy = ContextCassette(skip_patchers=_RECORDED_SKIP_PATCHERS)
    replay_cassette = Cassette("strict-replay.yaml", record_mode=RecordMode.NONE)

    with (
        _installed(proxy),
        proxy.use(replay_cassette),
        pytest.raises(CannotOverwriteExistingCassetteException) as exc_info,
    ):
        requests.get(f"{streaming_server.url}/missing")

    assert "strict-replay.yaml" in str(exc_info.value)


def test_context_cassette_concurrent_threads_isolation(streaming_server):
    proxy = ContextCassette(skip_patchers=_RECORDED_SKIP_PATCHERS)
    cassette_a = Cassette("thread-a", record_mode=RecordMode.ALL)
    cassette_b = Cassette("thread-b", record_mode=RecordMode.ALL)
    barrier = threading.Barrier(3)

    def record_worker(cassette, prefix):
        with proxy.use(cassette):
            barrier.wait(timeout=5.0)
            for i in range(3):
                resp = requests.get(f"{streaming_server.url}/{prefix}-{i}")
                assert resp.status_code == 200

    def inactive_streamer():
        barrier.wait(timeout=5.0)
        with requests.get(f"{streaming_server.url}/stream-response", stream=True) as resp:
            assert isinstance(resp.raw._fp, http.client.HTTPResponse)
            assert not isinstance(resp.raw._fp, VCRHTTPResponse)
            chunks = resp.iter_content(chunk_size=None)
            assert next(chunks) == b"chunk-1"
            streaming_server.release_response_chunk.set()
            assert list(chunks) == [b"chunk-2"]

    with (
        mock.patch.object(vcr.patch, "force_reset", side_effect=AssertionError("force_reset called")),
        _installed(proxy),
        ThreadPoolExecutor(max_workers=3) as pool,
    ):
        futures = [
            pool.submit(record_worker, cassette_a, "a"),
            pool.submit(record_worker, cassette_b, "b"),
            pool.submit(inactive_streamer),
        ]
        for fut in futures:
            fut.result(timeout=10.0)

    assert [req.path for req in cassette_a.requests] == ["/a-0", "/a-1", "/a-2"]
    assert [req.path for req in cassette_b.requests] == ["/b-0", "/b-1", "/b-2"]


def test_context_cassette_concurrent_async_tasks_isolation(streaming_server):
    proxy = ContextCassette(skip_patchers=_RECORDED_SKIP_PATCHERS)
    cassette_a = Cassette("task-a", record_mode=RecordMode.ALL)
    cassette_b = Cassette("task-b", record_mode=RecordMode.ALL)

    async def run():
        async with httpx.AsyncClient() as client:

            async def record_task(cassette, prefix):
                with proxy.use(cassette):
                    for i in range(3):
                        resp = await client.get(f"{streaming_server.url}/{prefix}-{i}")
                        assert resp.status_code == 200
                        await asyncio.sleep(0)

            async def inactive_task():
                async with client.stream("GET", f"{streaming_server.url}/stream-response") as resp:
                    assert not isinstance(resp.stream, httpx.ByteStream)
                    chunks = resp.aiter_bytes()
                    assert await anext(chunks) == b"chunk-1"
                    streaming_server.release_response_chunk.set()
                    assert [c async for c in chunks] == [b"chunk-2"]

            await asyncio.gather(
                record_task(cassette_a, "async-a"),
                record_task(cassette_b, "async-b"),
                inactive_task(),
            )

    with _installed(proxy):
        asyncio.run(run())

    assert [req.path for req in cassette_a.requests] == ["/async-a-0", "/async-a-1", "/async-a-2"]
    assert [req.path for req in cassette_b.requests] == ["/async-b-0", "/async-b-1", "/async-b-2"]


def test_context_cassette_nested_use_and_exception_cleanup(streaming_server):
    proxy = ContextCassette(skip_patchers=_RECORDED_SKIP_PATCHERS)
    outer = Cassette("outer", record_mode=RecordMode.ALL)
    inner = Cassette("inner", record_mode=RecordMode.ALL)

    with _installed(proxy):
        with proxy.use(outer):
            assert requests.get(f"{streaming_server.url}/outer-1").status_code == 200
            with proxy.use(inner):
                assert proxy.current() is inner
                assert requests.get(f"{streaming_server.url}/inner-1").status_code == 200
            assert proxy.current() is outer

            # Binding None temporarily pauses interception without leaving the outer block.
            with proxy.use(None):
                assert proxy.is_active is False
                assert requests.get(f"{streaming_server.url}/silenced").status_code == 200
            assert proxy.current() is outer
            assert requests.get(f"{streaming_server.url}/outer-2").status_code == 200

        # Exceptions inside use() still reset the ContextVar.
        with pytest.raises(RuntimeError, match="boom"), proxy.use(inner):
            raise RuntimeError("boom")
        assert proxy.current() is None
        assert proxy.is_active is False

    assert [req.path for req in outer.requests] == ["/outer-1", "/outer-2"]
    assert [req.path for req in inner.requests] == ["/inner-1"]


def test_context_cassette_install_uninstall_idempotent(streaming_server):
    proxy = ContextCassette(skip_patchers=_RECORDED_SKIP_PATCHERS)
    cassette = Cassette("reinstall", record_mode=RecordMode.ALL)

    # Uninstalling before install is a no-op.
    proxy.uninstall()
    assert proxy.is_installed is False

    try:
        proxy.install()
        proxy.install()
        assert proxy.is_installed is True
        with proxy.use(cassette):
            assert requests.get(f"{streaming_server.url}/first").status_code == 200

        proxy.uninstall()
        proxy.uninstall()
        assert proxy.is_installed is False
        with proxy.use(cassette):
            # Uninstalled: requests no longer hit the cassette.
            assert requests.get(f"{streaming_server.url}/while-uninstalled").status_code == 200

        # Re-installing works cleanly.
        proxy.install()
        assert proxy.is_installed is True
        with proxy.use(cassette):
            assert requests.get(f"{streaming_server.url}/second").status_code == 200
    finally:
        proxy.uninstall()

    assert [req.path for req in cassette.requests] == ["/first", "/second"]


def test_context_cassette_playback_through_use(streaming_server):
    proxy = ContextCassette(skip_patchers=_RECORDED_SKIP_PATCHERS)
    replay_cassette = Cassette("replay-via-use", record_mode=RecordMode.NONE)
    for path, body in (("/cached-requests", b"cached-req"), ("/cached-httpx", b"cached-httpx")):
        replay_cassette.append(
            Request("GET", f"{streaming_server.url}{path}", b"", {}),
            {"status": {"code": 200, "message": "OK"}, "headers": {}, "body": {"string": body}},
        )
    replay_cassette.rewound = True

    with _installed(proxy), proxy.use(replay_cassette):
        req_resp = requests.get(f"{streaming_server.url}/cached-requests")
        httpx_resp = httpx.get(f"{streaming_server.url}/cached-httpx")

    assert streaming_server.received_paths == []
    assert req_resp.content == b"cached-req"
    assert httpx_resp.content == b"cached-httpx"


def test_nested_active_cassette_still_intercepts_when_outer_context_cassette_is_inactive(streaming_server):
    outer_proxy = ContextCassette(skip_patchers=_RECORDED_SKIP_PATCHERS)

    replay_cassette = Cassette(
        "replay",
        record_mode=RecordMode.NONE,
        skip_patchers=outer_proxy.skip_patchers,
        patch_urllib3_globals=False,
    )
    for path, body in (("/replayed-requests", b"from-requests"), ("/replayed-httpx", b"from-httpx")):
        replay_cassette.append(
            Request("GET", f"{streaming_server.url}{path}", b"", {}),
            {"status": {"code": 200, "message": "OK"}, "headers": {}, "body": {"string": body}},
        )
    replay_cassette.rewound = True

    with _installed(outer_proxy):
        assert outer_proxy.is_active is False
        with _patched(replay_cassette):
            req_resp = requests.get(f"{streaming_server.url}/replayed-requests")
            httpx_resp = httpx.get(f"{streaming_server.url}/replayed-httpx")

    assert streaming_server.received_paths == []
    assert req_resp.content == b"from-requests"
    assert httpx_resp.content == b"from-httpx"


def test_context_cassette_inactive_fallback_methods():
    proxy = ContextCassette(skip_patchers=_RECORDED_SKIP_PATCHERS)
    req = Request("GET", "https://example.com/test", b"", {})

    assert proxy.is_active is False
    assert proxy.write_protected is False
    assert proxy.can_play_response_for(req) is False
    assert proxy.filter_request(req) is req
    assert proxy.find_requests_with_most_matches(req) == []
    assert len(proxy) == 0
    # append() is a no-op when inactive.
    proxy.append(req, {"status": {"code": 200, "message": "OK"}, "headers": {}, "body": {"string": b""}})

    with pytest.raises(RuntimeError, match="no active cassette"):
        proxy.play_response(req)
    with pytest.raises(AttributeError, match="no active cassette"):
        _ = proxy.nonexistent_attribute


def test_context_cassette_subclass_with_getter_and_append_override(streaming_server):
    # The shape an application uses: a getter reading its own session state, and an
    # append override that adds bookkeeping and keeps recording errors from failing
    # the real request.
    session_var = contextvars.ContextVar("app_session", default=None)
    appended = []

    class AppContextCassette(ContextCassette):
        def append(self, request, response):
            try:
                super().append(request, response)
            except Exception:
                appended.append("failed")
                return
            appended.append(request.path)

    proxy = AppContextCassette(cassette_getter=session_var.get, skip_patchers=_RECORDED_SKIP_PATCHERS)

    def broken_hook(response):
        raise ValueError("hook failed")

    good = Cassette("good", record_mode=RecordMode.ALL)
    broken = Cassette("broken", record_mode=RecordMode.ALL, before_record_response=broken_hook)

    token = session_var.set(good)
    try:
        # Installing inside a bound session still names the stub classes after the proxy.
        proxy.install()
        pool_cls = urllib3.connectionpool.HTTPConnectionPool.ConnectionCls
        assert pool_cls.__name__.endswith("ContextCassette")
        assert requests.get(f"{streaming_server.url}/kept").status_code == 200
    finally:
        session_var.reset(token)

    with _installed(proxy):
        token = session_var.set(broken)
        try:
            assert requests.get(f"{streaming_server.url}/hook-error").status_code == 200
        finally:
            session_var.reset(token)

        assert requests.get(f"{streaming_server.url}/unbound").status_code == 200

    assert [req.path for req in good.requests] == ["/kept"]
    assert len(broken) == 0
    assert appended == ["/kept", "failed"]
