import asyncio
import contextlib
import contextvars
import http.client
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

import pytest
import yaml

import vcr.patch
from vcr.cassette import Cassette
from vcr.config import VCR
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
        self.first_request_chunk_received = threading.Event()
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

            def do_POST(self):
                state.received_paths.append(self.path)
                chunks = []
                while True:
                    line = self.rfile.readline()
                    size = int(line.strip().split(b";", 1)[0], 16)
                    if size == 0:
                        self.rfile.readline()
                        break
                    chunk = self.rfile.read(size)
                    self.rfile.readline()
                    chunks.append(chunk)
                    if len(chunks) == 1:
                        state.first_request_chunk_received.set()

                payload = b"".join(chunks)
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, format, *args):
                return None

        return Handler

    def reset_events(self):
        self.release_response_chunk.clear()
        self.first_request_chunk_received.clear()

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


def test_cassette_is_active_defaults_to_true():
    cassette = Cassette("memory")
    assert cassette.is_active is True
    assert cassette.patch_urllib3_globals is True


def test_cassette_is_active_accepts_bool_and_callable():
    cassette = Cassette("memory", is_active=False)
    assert cassette.is_active is False

    cassette.is_active = True
    assert cassette.is_active is True

    active_var = contextvars.ContextVar("active_var", default=False)
    cassette.is_active = active_var.get
    assert cassette.is_active is False

    token = active_var.set(True)
    try:
        assert cassette.is_active is True
    finally:
        active_var.reset(token)
    assert cassette.is_active is False


def test_vcr_use_cassette_is_active_predicate_passthrough(tmp_path, streaming_server):
    active_var = contextvars.ContextVar("vcr_active_var", default=False)
    myvcr = VCR(
        record_mode=RecordMode.ALL,
        skip_patchers=_RECORDED_SKIP_PATCHERS,
        patch_urllib3_globals=False,
        is_active=active_var.get,
    )

    with myvcr.use_cassette(str(tmp_path / "cassette.yaml")) as cassette:
        assert cassette.is_active is False
        with requests.get(f"{streaming_server.url}/stream-response", stream=True) as resp:
            assert isinstance(resp.raw._fp, http.client.HTTPResponse)
            assert not isinstance(resp.raw._fp, VCRHTTPResponse)
            chunks = resp.iter_content(chunk_size=None)
            assert next(chunks) == b"chunk-1"
            streaming_server.release_response_chunk.set()
            assert list(chunks) == [b"chunk-2"]

        token = active_var.set(True)
        try:
            assert cassette.is_active is True
            assert requests.get(f"{streaming_server.url}/recorded").status_code == 200
        finally:
            active_var.reset(token)

        assert [req.path for req in cassette.requests] == ["/recorded"]


def test_cassette_serialize_runs_save_hooks_without_persisting(tmp_path):
    def redact(request, response):
        request.headers["Authorization"] = "<redacted>"
        return request, response

    cassette = Cassette(
        str(tmp_path / "unused.yaml"),
        record_mode=RecordMode.ALL,
        before_save_interaction=redact,
    )
    req = Request("GET", "https://example.com/items", b"", {"Authorization": "Bearer secret"})
    resp = {"status": {"code": 200, "message": "OK"}, "headers": {}, "body": {"string": b"hi"}}
    cassette.append(req, resp)

    serialized = cassette.serialize()
    parsed = yaml.safe_load(serialized)

    assert not (tmp_path / "unused.yaml").exists()
    assert parsed["interactions"][0]["request"]["headers"]["Authorization"] == ["<redacted>"]
    # Original in-memory request is untouched by the save hook.
    assert cassette.requests[0].headers["Authorization"] == "Bearer secret"


def test_patch_urllib3_globals_false_leaves_globals_and_skips_force_reset(streaming_server):
    orig_http = urllib3.connection.HTTPConnection
    orig_https = urllib3.connection.HTTPSConnection
    orig_verified = urllib3.connection.VerifiedHTTPSConnection

    cassette = Cassette(
        "memory",
        record_mode=RecordMode.ALL,
        skip_patchers=tuple(name for name in PATCHER_NAMES if name != "requests"),
        patch_urllib3_globals=False,
    )

    with (
        mock.patch.object(vcr.patch, "force_reset", side_effect=AssertionError("force_reset called")),
        _patched(cassette),
    ):
        assert urllib3.connection.HTTPConnection is orig_http
        assert urllib3.connection.HTTPSConnection is orig_https
        assert urllib3.connection.VerifiedHTTPSConnection is orig_verified
        resp = requests.get(f"{streaming_server.url}/ok")
        assert resp.status_code == 200

    assert len(cassette) == 1


def test_inactive_cassette_with_patched_urllib3_globals_passes_through(streaming_server):
    # With the default patch_urllib3_globals=True, urllib3's super() calls need
    # force_reset around the real send, or they resolve vcrpy's stub classes.
    with VCR().use_cassette("memory", is_active=False) as cassette:
        resp = requests.get(f"{streaming_server.url}/ok")
        assert resp.status_code == 200
    assert len(cassette) == 0


def test_requests_inactive_cassette_streams_without_buffering(streaming_server):
    cassette = Cassette(
        "memory",
        record_mode=RecordMode.ALL,
        skip_patchers=_RECORDED_SKIP_PATCHERS,
        patch_urllib3_globals=False,
        is_active=False,
    )

    with _patched(cassette), requests.Session() as session:
        # Inactive: streaming response is not buffered.
        with session.get(f"{streaming_server.url}/stream-response", stream=True) as resp:
            assert isinstance(resp.raw._fp, http.client.HTTPResponse)
            assert not isinstance(resp.raw._fp, VCRHTTPResponse)
            chunks = resp.iter_content(chunk_size=None)
            assert next(chunks) == b"chunk-1"
            streaming_server.release_response_chunk.set()
            assert list(chunks) == [b"chunk-2"]

        # Inactive: chunked request body is not buffered before sending.
        def body():
            yield b"req-1"
            assert streaming_server.first_request_chunk_received.wait(timeout=5.0)
            yield b"req-2"

        post_resp = session.post(f"{streaming_server.url}/stream-request", data=body())
        assert post_resp.status_code == 200
        assert post_resp.content == b"req-1req-2"

        # Active: pooled session records normally.
        cassette.is_active = True
        rec_resp = session.get(f"{streaming_server.url}/recorded")
        assert rec_resp.status_code == 200

        # Inactive again on the same pooled connection: still unbuffered.
        cassette.is_active = False
        streaming_server.reset_events()
        with session.get(f"{streaming_server.url}/stream-response", stream=True) as resp2:
            assert isinstance(resp2.raw._fp, http.client.HTTPResponse)
            assert not isinstance(resp2.raw._fp, VCRHTTPResponse)
            chunks = resp2.iter_content(chunk_size=None)
            assert next(chunks) == b"chunk-1"
            streaming_server.release_response_chunk.set()
            assert list(chunks) == [b"chunk-2"]

    assert [req.path for req in cassette.requests] == ["/recorded"]


def test_httpx_sync_inactive_cassette_streams_without_buffering(streaming_server):
    cassette = Cassette(
        "memory",
        record_mode=RecordMode.ALL,
        skip_patchers=_RECORDED_SKIP_PATCHERS,
        patch_urllib3_globals=False,
        is_active=False,
    )

    with _patched(cassette), httpx.Client() as client:
        with client.stream("GET", f"{streaming_server.url}/stream-response") as resp:
            assert not isinstance(resp.stream, httpx.ByteStream)
            chunks = resp.iter_bytes()
            assert next(chunks) == b"chunk-1"
            streaming_server.release_response_chunk.set()
            assert list(chunks) == [b"chunk-2"]

        def body():
            yield b"req-1"
            assert streaming_server.first_request_chunk_received.wait(timeout=5.0)
            yield b"req-2"

        post_resp = client.post(f"{streaming_server.url}/stream-request", content=body())
        assert post_resp.status_code == 200
        assert post_resp.content == b"req-1req-2"

        cassette.is_active = True
        assert client.get(f"{streaming_server.url}/recorded").status_code == 200

    assert [req.path for req in cassette.requests] == ["/recorded"]


def test_httpx_async_inactive_cassette_streams_without_buffering(streaming_server):
    cassette = Cassette(
        "memory",
        record_mode=RecordMode.ALL,
        skip_patchers=_RECORDED_SKIP_PATCHERS,
        patch_urllib3_globals=False,
        is_active=False,
    )

    async def run():
        async with httpx.AsyncClient() as client:
            async with client.stream("GET", f"{streaming_server.url}/stream-response") as resp:
                assert not isinstance(resp.stream, httpx.ByteStream)
                chunks = resp.aiter_bytes()
                assert await anext(chunks) == b"chunk-1"
                streaming_server.release_response_chunk.set()
                assert [c async for c in chunks] == [b"chunk-2"]

            async def body():
                yield b"req-1"
                assert await asyncio.to_thread(streaming_server.first_request_chunk_received.wait, 5.0)
                yield b"req-2"

            post_resp = await client.post(f"{streaming_server.url}/stream-request", content=body())
            assert post_resp.status_code == 200
            assert post_resp.content == b"req-1req-2"

            cassette.is_active = True
            assert (await client.get(f"{streaming_server.url}/recorded")).status_code == 200

    with _patched(cassette):
        asyncio.run(run())

    assert [req.path for req in cassette.requests] == ["/recorded"]


def test_nested_active_cassette_still_intercepts_when_outer_cassette_is_inactive(streaming_server):
    outer = Cassette(
        "outer",
        record_mode=RecordMode.ALL,
        skip_patchers=_RECORDED_SKIP_PATCHERS,
        patch_urllib3_globals=False,
        is_active=False,
    )

    replay_cassette = Cassette(
        "replay",
        record_mode=RecordMode.NONE,
        skip_patchers=outer.skip_patchers,
        patch_urllib3_globals=False,
    )
    for path, body in (("/replayed-requests", b"from-requests"), ("/replayed-httpx", b"from-httpx")):
        replay_cassette.append(
            Request("GET", f"{streaming_server.url}{path}", b"", {}),
            {"status": {"code": 200, "message": "OK"}, "headers": {}, "body": {"string": body}},
        )
    replay_cassette.rewound = True

    with _patched(outer):
        assert outer.is_active is False
        with _patched(replay_cassette):
            req_resp = requests.get(f"{streaming_server.url}/replayed-requests")
            httpx_resp = httpx.get(f"{streaming_server.url}/replayed-httpx")

    assert streaming_server.received_paths == []
    assert req_resp.content == b"from-requests"
    assert httpx_resp.content == b"from-httpx"


def test_aiohttp_inactive_cassette_streams_without_buffering(streaming_server):
    aiohttp = pytest.importorskip("aiohttp")
    cassette = Cassette(
        "aiohttp-mem",
        record_mode=RecordMode.ALL,
        skip_patchers=tuple(name for name in PATCHER_NAMES if name != "aiohttp"),
        is_active=False,
    )

    async def run():
        async with aiohttp.ClientSession() as session:
            async with session.get(f"{streaming_server.url}/stream-response") as resp:
                chunk1 = await resp.content.readany()
                assert chunk1 == b"chunk-1"
                streaming_server.release_response_chunk.set()
                chunk2 = await resp.content.read()
                assert chunk2 == b"chunk-2"

            async def body():
                yield b"req-1"
                assert await asyncio.to_thread(streaming_server.first_request_chunk_received.wait, 5.0)
                yield b"req-2"

            async with session.post(f"{streaming_server.url}/stream-request", data=body()) as post_resp:
                assert post_resp.status == 200
                assert await post_resp.read() == b"req-1req-2"

            cassette.is_active = True
            async with session.get(f"{streaming_server.url}/recorded") as rec_resp:
                assert rec_resp.status == 200
                assert await rec_resp.read() == b"ok"

    with _patched(cassette):
        asyncio.run(run())

    assert [req.path for req in cassette.requests] == ["/recorded"]


def test_tornado_inactive_cassette_streams_without_buffering(streaming_server):
    tornado_httpclient = pytest.importorskip("tornado.httpclient")
    cassette = Cassette(
        "tornado-mem",
        record_mode=RecordMode.ALL,
        skip_patchers=tuple(name for name in PATCHER_NAMES if name != "tornado"),
        is_active=False,
    )

    async def run():
        client = tornado_httpclient.AsyncHTTPClient(force_instance=True)
        try:
            chunks = []

            def on_chunk(chunk):
                chunks.append(chunk)
                if len(chunks) == 1:
                    streaming_server.release_response_chunk.set()

            resp = await client.fetch(
                f"{streaming_server.url}/stream-response",
                streaming_callback=on_chunk,
            )
            assert resp.code == 200
            assert chunks == [b"chunk-1", b"chunk-2"]

            cassette.is_active = True
            rec_resp = await client.fetch(f"{streaming_server.url}/recorded")
            assert rec_resp.code == 200
            assert rec_resp.body == b"ok"
        finally:
            client.close()

    with _patched(cassette):
        asyncio.run(run())

    assert [req.path for req in cassette.requests] == ["/recorded"]


def test_boto3_inactive_cassette_streams_without_buffering(streaming_server):
    botocore_awsrequest = pytest.importorskip("botocore.awsrequest")
    cassette = Cassette(
        "boto3-mem",
        record_mode=RecordMode.ALL,
        skip_patchers=tuple(name for name in PATCHER_NAMES if name != "boto3"),
        patch_urllib3_globals=False,
        is_active=False,
    )
    host, port = streaming_server.server.server_address

    with (
        mock.patch.object(vcr.patch, "force_reset", side_effect=AssertionError("force_reset called")),
        _patched(cassette),
    ):
        pool = botocore_awsrequest.AWSHTTPConnectionPool(host, port)
        try:
            resp = pool.urlopen("GET", "/stream-response", preload_content=False)
            assert isinstance(resp._fp, http.client.HTTPResponse)
            assert not isinstance(resp._fp, VCRHTTPResponse)
            chunks = resp.stream()
            assert next(chunks) == b"chunk-1"
            streaming_server.release_response_chunk.set()
            assert list(chunks) == [b"chunk-2"]
            resp.release_conn()

            cassette.is_active = True
            rec_resp = pool.urlopen("GET", "/recorded")
            assert rec_resp.status == 200
            assert rec_resp.data == b"ok"
        finally:
            pool.close()

    assert [req.path for req in cassette.requests] == ["/recorded"]


def test_httplib_inactive_cassette_streams_without_buffering(streaming_server):
    cassette = Cassette(
        "httplib-mem",
        record_mode=RecordMode.ALL,
        skip_patchers=tuple(name for name in PATCHER_NAMES if name != "httplib"),
        is_active=False,
    )
    host, port = streaming_server.server.server_address

    with _patched(cassette):
        conn = http.client.HTTPConnection(host, port)
        try:
            conn.request("GET", "/stream-response")
            resp = conn.getresponse()
            assert isinstance(resp, http.client.HTTPResponse)
            assert not isinstance(resp, VCRHTTPResponse)
            chunk1 = resp.read(len(b"chunk-1"))
            assert chunk1 == b"chunk-1"
            streaming_server.release_response_chunk.set()
            assert resp.read() == b"chunk-2"

            cassette.is_active = True
            conn.request("GET", "/recorded")
            rec_resp = conn.getresponse()
            assert rec_resp.status == 200
            assert rec_resp.read() == b"ok"
        finally:
            conn.close()

    assert [req.path for req in cassette.requests] == ["/recorded"]


def test_httplib2_inactive_cassette_passes_through_and_records_when_active(streaming_server):
    httplib2 = pytest.importorskip("httplib2")
    cassette = Cassette(
        "httplib2-mem",
        record_mode=RecordMode.ALL,
        skip_patchers=tuple(name for name in PATCHER_NAMES if name != "httplib2"),
        is_active=False,
    )

    with _patched(cassette):
        client = httplib2.Http()
        resp, body = client.request(f"{streaming_server.url}/unrecorded")
        assert resp.status == 200
        assert body == b"ok"

        cassette.is_active = True
        rec_resp, rec_body = client.request(f"{streaming_server.url}/recorded")
        assert rec_resp.status == 200
        assert rec_body == b"ok"

    assert [req.path for req in cassette.requests] == ["/recorded"]


def _drop_stream_paths(request):
    return None if request.path.startswith("/stream-") else request


def _dropping_cassette(record_mode=RecordMode.ALL):
    return Cassette("dropping", record_mode=record_mode, before_record_request=_drop_stream_paths)


def test_requests_dropped_request_streams_without_buffering(streaming_server):
    cassette = _dropping_cassette()

    with _patched(cassette), requests.Session() as session:
        with session.get(f"{streaming_server.url}/stream-response", stream=True) as resp:
            assert not isinstance(resp.raw._fp, VCRHTTPResponse)
            chunks = resp.iter_content(chunk_size=None)
            assert next(chunks) == b"chunk-1"
            streaming_server.release_response_chunk.set()
            assert list(chunks) == [b"chunk-2"]

        # The same pooled connection still records requests the filter keeps.
        assert session.get(f"{streaming_server.url}/recorded").status_code == 200

    assert [req.path for req in cassette.requests] == ["/recorded"]


def test_http_client_dropped_request_streams_without_buffering(streaming_server):
    cassette = Cassette(
        "dropping",
        record_mode=RecordMode.ALL,
        before_record_request=_drop_stream_paths,
        skip_patchers=tuple(name for name in PATCHER_NAMES if name != "httplib"),
    )
    host, port = streaming_server.url.removeprefix("http://").split(":")

    with _patched(cassette):
        conn = http.client.HTTPConnection(host, int(port))
        try:
            conn.request("GET", "/stream-response")
            resp = conn.getresponse()
            assert not isinstance(resp, VCRHTTPResponse)
            assert resp.read1() == b"chunk-1"
            streaming_server.release_response_chunk.set()
            assert resp.read() == b"chunk-2"
        finally:
            conn.close()

    assert len(cassette) == 0


def test_httpx_sync_dropped_request_streams_without_buffering(streaming_server):
    cassette = _dropping_cassette()

    with _patched(cassette), httpx.Client() as client:
        with client.stream("GET", f"{streaming_server.url}/stream-response") as resp:
            assert not isinstance(resp.stream, httpx.ByteStream)
            chunks = resp.iter_bytes()
            assert next(chunks) == b"chunk-1"
            streaming_server.release_response_chunk.set()
            assert list(chunks) == [b"chunk-2"]

        assert client.get(f"{streaming_server.url}/recorded").status_code == 200

    assert [req.path for req in cassette.requests] == ["/recorded"]


def test_httpx_async_dropped_request_streams_without_buffering(streaming_server):
    cassette = _dropping_cassette()

    async def run():
        async with httpx.AsyncClient() as client:
            async with client.stream("GET", f"{streaming_server.url}/stream-response") as resp:
                assert not isinstance(resp.stream, httpx.ByteStream)
                chunks = resp.aiter_bytes()
                assert await anext(chunks) == b"chunk-1"
                streaming_server.release_response_chunk.set()
                assert [c async for c in chunks] == [b"chunk-2"]

            assert (await client.get(f"{streaming_server.url}/recorded")).status_code == 200

    with _patched(cassette):
        asyncio.run(run())

    assert [req.path for req in cassette.requests] == ["/recorded"]


def test_dropped_request_streams_from_real_server_during_playback(streaming_server):
    # A write-protected cassette sends dropped requests to the real server; that
    # response isn't recorded either, so it streams too.
    cassette = _dropping_cassette(record_mode=RecordMode.NONE)

    with _patched(cassette):
        with requests.get(f"{streaming_server.url}/stream-response", stream=True) as resp:
            chunks = resp.iter_content(chunk_size=None)
            assert next(chunks) == b"chunk-1"
            streaming_server.release_response_chunk.set()
            assert list(chunks) == [b"chunk-2"]
        with pytest.raises(CannotOverwriteExistingCassetteException):
            requests.get(f"{streaming_server.url}/kept")

    assert streaming_server.received_paths == ["/stream-response"]
