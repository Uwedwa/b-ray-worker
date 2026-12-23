import asyncio
import hashlib
import hmac
import ipaddress
import os
import re
import socket
from typing import List, Optional
from urllib.parse import urljoin, urlparse

import httpx
from fastapi import HTTPException, UploadFile

WORKER_TOKEN = os.getenv("XRAY_WORKER_TOKEN", "")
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
    token = WORKER_TOKEN if expected_token is None else expected_token
    if not token:
        raise HTTPException(status_code=500, detail="Worker token not configured")
    expected = f"Bearer {token}"
    if not authorization or not hmac.compare_digest(authorization.encode("utf-8"), expected.encode("utf-8")):
        raise HTTPException(status_code=401, detail="Invalid worker token")


def is_safe_image_url(url: str) -> bool:
    try:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            return False
        host = parsed.hostname.lower()
        if host in ALLOWED_INTERNAL_IMAGE_HOSTS:
            return True
        if host == "localhost" or host.endswith(".localhost") or host.endswith(".local"):
            return False
        infos = socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)
        if not infos:
            return False
        for info in infos:
            ip = ipaddress.ip_address(info[4][0].split("%")[0])
            if getattr(ip, "ipv4_mapped", None) is not None:
                ip = ip.ipv4_mapped
            elif getattr(ip, "sixtofour", None) is not None:
                ip = ip.sixtofour
            elif getattr(ip, "teredo", None) is not None:
                return False
            if ip.version == 6 and any(ip in net for net in _BLOCKED_V6_NETS):
                return False
            if (
                not ip.is_global
                or ip.is_private
                or ip.is_loopback
                or ip.is_link_local
                or ip.is_multicast
                or ip.is_reserved
                or ip.is_unspecified
            ):
                return False
        return True
    except (OSError, ValueError):
        return False


async def is_safe_image_url_async(url: str) -> bool:
    return await asyncio.to_thread(is_safe_image_url, url)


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
    for _ in range(4):
        if not await is_safe_image_url_async(cur_url):
            return None
        async with client.stream("GET", cur_url, timeout=timeout_sec, follow_redirects=False) as resp:
            if resp.status_code in (301, 302, 303, 307, 308):
                loc = resp.headers.get("location")
                if not loc:
                    return None
                cur_url = urljoin(cur_url, loc)
                continue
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
                total += len(chunk)
                if total > MAX_IMAGE_BYTES:
                    return None
                chunks.append(chunk)
            return b"".join(chunks)
    return None
