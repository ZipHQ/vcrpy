"""Test advocate's interaction with vcr"""

import http.client
import ipaddress
from urllib.parse import urlparse

import pytest

import vcr
from vcr.stubs import VCRHTTPResponse

advocate = pytest.importorskip("advocate")
UnacceptableAddressException = advocate.exceptions.UnacceptableAddressException


def loopback(server):
    """advocate blocks loopback addresses and unusual ports; httpbin uses both."""
    return advocate.AddrValidator(
        ip_whitelist={ipaddress.ip_network("127.0.0.1/32")},
        port_whitelist={urlparse(server.url).port},
    )


def test_records_and_plays_back(httpbin_both, tmpdir):
    url = httpbin_both.url + "/get"
    path = str(tmpdir.join("advocate.yaml"))

    with vcr.use_cassette(path) as cass:
        recorded = advocate.get(url, validator=loopback(httpbin_both))
    assert len(cass) == 1

    with vcr.use_cassette(path, record_mode=vcr.mode.NONE) as cass:
        played = advocate.get(url, validator=loopback(httpbin_both))
    assert cass.play_count == 1
    assert played.content == recorded.content


def test_session_records_through_advocate_pools(httpbin, tmpdir):
    with (
        vcr.use_cassette(str(tmpdir.join("session.yaml"))) as cass,
        advocate.Session(validator=loopback(httpbin)) as s,
    ):
        s.get(httpbin.url + "/get")
        s.get(httpbin.url + "/headers")
    assert [r.path for r in cass.requests] == ["/get", "/headers"]


def test_ssrf_validation_still_applies_while_recording(httpbin, tmpdir):
    with (
        vcr.use_cassette(str(tmpdir.join("blocked.yaml"))) as cass,
        pytest.raises(UnacceptableAddressException),
    ):
        advocate.get(httpbin.url + "/get")
    assert len(cass) == 0


def test_inactive_cassette_passes_advocate_through(httpbin, tmpdir):
    with vcr.use_cassette(str(tmpdir.join("inactive.yaml")), is_active=False) as cass:
        with advocate.get(httpbin.url + "/get", validator=loopback(httpbin), stream=True) as resp:
            assert isinstance(resp.raw._fp, http.client.HTTPResponse)
            assert not isinstance(resp.raw._fp, VCRHTTPResponse)
            assert resp.status_code == 200
        with pytest.raises(UnacceptableAddressException):
            advocate.get(httpbin.url + "/get")
    assert len(cass) == 0


def test_skipping_requests_patcher_leaves_advocate_unpatched(httpbin, tmpdir):
    skip = ("requests", "urllib3")
    with vcr.use_cassette(str(tmpdir.join("skipped.yaml")), skip_patchers=skip) as cass:
        advocate.get(httpbin.url + "/get", validator=loopback(httpbin))
    assert len(cass) == 0
