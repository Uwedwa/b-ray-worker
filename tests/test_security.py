import socket
from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException

from worker.security import (
    _pin_url_to_ip,
    _read_limited,
    is_safe_image_url,
    resolve_safe_image_ips,
    safe_pid,
    verify_token,
)


class _FakeUpload:
    def __init__(self, data: bytes):
        self._data = data

    async def read(self, n: int = -1) -> bytes:
        return self._data[:n] if n >= 0 else self._data


def _fake_addrinfo(ip: str):
    family = socket.AF_INET6 if ":" in ip else socket.AF_INET
    return [(family, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", (ip, 0))]


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "ftp://example.com/a.jpg",
        "http://",
        "http://localhost/img.jpg",
        "http://sub.localhost/img.jpg",
        "http://printer.local/img.jpg",
    ],
)
def test_is_safe_image_url_rejects_bad_schemes_and_local_names(url):
    assert is_safe_image_url(url) is False


@pytest.mark.parametrize(
    "ip",
    [
        "127.0.0.1",
        "10.0.0.5",
        "192.168.1.1",
        "172.16.0.10",
        "169.254.169.254",
        "0.0.0.0",
        "::1",
        "fc00::1",
        "::ffff:127.0.0.1",
        "2001:0000:4136:e378:8000:63bf:3fff:fdd2",  # Teredo
        "64:ff9b::10.0.0.1",
    ],
)
def test_is_safe_image_url_blocks_private_and_special_ips(ip):
    with patch("worker.security.socket.getaddrinfo", return_value=_fake_addrinfo(ip)):
        assert is_safe_image_url("https://evil.example.com/x.jpg") is False


def test_is_safe_image_url_allows_public_ip():
    with patch("worker.security.socket.getaddrinfo", return_value=_fake_addrinfo("93.184.216.34")):
        assert is_safe_image_url("https://image.tmdb.org/t/p/w342/abc.jpg") is True


def test_is_safe_image_url_allows_configured_internal_host():
    assert is_safe_image_url("http://10.0.3.3:8096/Items/1/Images/Primary") is True


def test_verify_token_cases():
    with pytest.raises(HTTPException) as exc:
        verify_token("Bearer abc", expected_token="")
    assert exc.value.status_code == 500

    with pytest.raises(HTTPException) as exc:
        verify_token(None, expected_token="secret")
    assert exc.value.status_code == 401

    with pytest.raises(HTTPException) as exc:
        verify_token("Bearer wrong", expected_token="secret")
    assert exc.value.status_code == 401

    verify_token("Bearer secret", expected_token="secret")


def test_safe_pid_preserves_safe_and_hashes_unsafe():
    assert safe_pid("anilist-12345") == "anilist-12345"
    traversing = safe_pid("../../etc/passwd")
    assert "/" not in traversing
    assert "\\" not in traversing
    assert traversing != "../../etc/passwd"
    assert len(traversing) <= 120
    assert safe_pid("x" * 200) != "x" * 200
    assert len(safe_pid("x" * 200)) <= 120


def test_resolve_safe_image_ips_and_pinning():
    with patch("worker.security.socket.getaddrinfo", return_value=_fake_addrinfo("93.184.216.34")):
        resolved = resolve_safe_image_ips("https://image.tmdb.org/t/p/w342/abc.jpg")
        assert resolved == ("image.tmdb.org", ["93.184.216.34"])
        pinned_url, host_header, orig_host = _pin_url_to_ip(
            "https://image.tmdb.org/t/p/w342/abc.jpg", resolved[1][0]
        )
        assert pinned_url == "https://93.184.216.34/t/p/w342/abc.jpg"
        assert host_header == "image.tmdb.org"
        assert orig_host == "image.tmdb.org"

    # IPv6 + non-default port
    pinned_v6, host_v6, orig_v6 = _pin_url_to_ip("http://example.com:8080/a.png?v=1", "2606:2800:220:1:248:1893:25c8:1946")
    assert pinned_v6 == "http://[2606:2800:220:1:248:1893:25c8:1946]:8080/a.png?v=1"
    assert host_v6 == "example.com:8080"
    assert orig_v6 == "example.com"


def test_internal_host_blocked_on_redirect_hops():
    # Allowed on initial request (hop 0)
    assert resolve_safe_image_ips("http://10.0.3.3:8096/Items/1/Images/Primary", allow_internal=True) is not None
    # Blocked on redirect hops (allow_internal=False)
    assert resolve_safe_image_ips("http://10.0.3.3:8096/Items/1/Images/Primary", allow_internal=False) is None


@pytest.mark.asyncio
async def test_read_limited_allows_and_rejects():
    assert await _read_limited(None, 10, "frame") is None
    assert await _read_limited(_FakeUpload(b"12345"), 5, "frame") == b"12345"
    with pytest.raises(HTTPException) as exc:
        await _read_limited(_FakeUpload(b"123456"), 5, "frame")
    assert exc.value.status_code == 413
