import asyncio
import hashlib
import hmac
import ipaddress
import os
import re
import socket
import time
from typing import List, Optional, Tuple
from urllib.parse import urljoin, urlparse, urlunparse

import httpx
from fastapi import HTTPException, UploadFile

WORKER_TOKEN = os.getenv("XRAY_WORKER_TOKEN", "").strip()
MAX_IMAGE_BYTES = int(os.getenv("MAX_IMAGE_BYTES", str(10 * 1024 * 1024)))
ALLOWED_INTERNAL_IMAGE_HOSTS = {
    h.strip().lower()
    for h in os.getenv("ALLOWED_INTERNAL_IMAGE_HOSTS", "10.0.3.3").split(",")
    if h.strip()
}

_BLOCKED_V6_NETS = (
    ipaddress.ip_network("64:ff9b::/96"),
    ipaddress.ip_network("64:ff9b:1::/48"),
    ipaddress.ip_network("2002::/16"),
    ipaddress.ip_network("2001::/32"),
)


def verify_token(authorization: Optional[str], expected_token: Optional[str] = None) -> None:
    token = (WORKER_TOKEN if expected_token is None else expected_token).strip()
    if not token:
        raise HTTPException(status_code=500, detail="Worker token not configured")
    expected = f"Bearer {token}"
    if not authorization or not hmac.compare_digest(authorization.encode("utf-8"), expected.encode("utf-8")):
        raise HTTPException(status_code=401, detail="Invalid worker token")


def resolve_safe_image_ips(url: str, allow_internal: bool = True) -> Optional[Tuple[str, List[str]]]:
    """Validate URL scheme/host and resolve all TCP IPs, rejecting non-global targets.

    Returns (original_hostname, validated_ip_list) on success, or None if blocked/invalid.
    """
    try:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            return None
        port = parsed.port
        if port is not None and not (1 <= port <= 65535):
            return None
        host = parsed.hostname.lower()
        if allow_internal and host in ALLOWED_INTERNAL_IMAGE_HOSTS:
            return host, [host]
        if host == "localhost" or host.endswith(".localhost") or host.endswith(".local"):
            return None
        infos = socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)
        if not infos:
            return None
        resolved_ips: List[str] = []
        for info in infos:
            raw_ip = info[4][0].split("%")[0]
            ip = ipaddress.ip_address(raw_ip)
            check_ip = ip
            if getattr(check_ip, "ipv4_mapped", None) is not None:
                check_ip = check_ip.ipv4_mapped
            elif getattr(check_ip, "sixtofour", None) is not None:
                check_ip = check_ip.sixtofour
            elif getattr(check_ip, "teredo", None) is not None:
                return None
            if check_ip.version == 6 and any(check_ip in net for net in _BLOCKED_V6_NETS):
                return None
            if (
                not check_ip.is_global
                or check_ip.is_private
                or check_ip.is_loopback
                or check_ip.is_link_local
                or check_ip.is_multicast
                or check_ip.is_reserved
                or check_ip.is_unspecified
            ):
                return None
            if raw_ip not in resolved_ips:
                resolved_ips.append(raw_ip)
        return (host, resolved_ips) if resolved_ips else None
    except (OSError, ValueError):
        return None


def is_safe_image_url(url: str) -> bool:
    return resolve_safe_image_ips(url) is not None


async def resolve_safe_image_ips_async(url: str, allow_internal: bool = True) -> Optional[Tuple[str, List[str]]]:
    return await asyncio.to_thread(resolve_safe_image_ips, url, allow_internal)


async def is_safe_image_url_async(url: str) -> bool:
    return await asyncio.to_thread(is_safe_image_url, url)


def _pin_url_to_ip(url: str, pinned_ip: str) -> Tuple[str, str, str]:
    """Rewrite URL netloc to a validated IP literal to prevent DNS rebinding (TOCTOU).

    Returns (pinned_url, host_header_value, original_hostname).
    """
    parsed = urlparse(url)
    orig_host = parsed.hostname or ""
    port = parsed.port
    default_port = 443 if parsed.scheme == "https" else 80
    host_header = f"[{orig_host}]" if ":" in orig_host else orig_host
    if port is not None and port != default_port:
        host_header = f"{host_header}:{port}"
    ip_host = f"[{pinned_ip}]" if ":" in pinned_ip else pinned_ip
    new_netloc = f"{ip_host}:{port}" if port is not None else ip_host
    pinned_url = urlunparse((parsed.scheme, new_netloc, parsed.path, parsed.params, parsed.query, ""))
    return pinned_url, host_header, orig_host


async def _read_limited(upload: Optional[UploadFile], max_bytes: int, field_name: str) -> Optional[bytes]:
    if upload is None:
        return None
    data = await upload.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(status_code=413, detail=f"{field_name} exceeds max size ({max_bytes} bytes)")
    return data


def safe_pid(pid: str) -> str:
    raw = pid.strip()
    cleaned = re.sub(r"[^A-Za-z0-9_.-]", "_", raw).strip(".")
    if cleaned and cleaned == raw and len(cleaned) <= 120:
        return cleaned
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:10]
    prefix = cleaned[:100].strip(".")
    return f"{prefix}_{digest}" if prefix else digest


async def _safe_fetch_image(client: httpx.AsyncClient, url: str, timeout_sec: float = 8.0) -> Optional[bytes]:
    cur_url = url
    deadline = time.monotonic() + max(0.5, float(timeout_sec))
    for hop in range(4):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        resolved = await resolve_safe_image_ips_async(cur_url, allow_internal=(hop == 0))
        if not resolved:
            return None
        _host, ips = resolved
        last_conn_err = None
        for ip in ips:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            pinned_url, host_header, orig_host = _pin_url_to_ip(cur_url, ip)
            req_headers = {"Host": host_header}
            extensions = {"sni_hostname": orig_host} if urlparse(cur_url).scheme == "https" else None
            try:
                async with client.stream(
                    "GET",
                    pinned_url,
                    headers=req_headers,
                    extensions=extensions,
                    timeout=remaining,
                    follow_redirects=False,
                ) as resp:
                    if resp.status_code in (301, 302, 303, 307, 308):
                        loc = resp.headers.get("location")
                        if not loc:
                            return None
                        cur_url = urljoin(cur_url, loc)
                        last_conn_err = None
                        break
                    if resp.status_code != 200:
                        return None
                    ctype = (resp.headers.get("content-type") or "").lower()
                    if ctype and not ctype.startswith("image/"):
                        return None
                    cl = resp.headers.get("content-length")
                    if cl and cl.isdigit() and int(cl) > MAX_IMAGE_BYTES:
                        return None
                    chunks: List[bytes] = []
                    total = 0
                    async for chunk in resp.aiter_bytes():
                        if time.monotonic() > deadline:
                            return None
                        total += len(chunk)
                        if total > MAX_IMAGE_BYTES:
                            return None
                        chunks.append(chunk)
                    return b"".join(chunks)
            except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                last_conn_err = exc
                continue
        if last_conn_err is not None:
            return None
    return None
