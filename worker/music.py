import asyncio
import base64
import hashlib
import hmac
import logging
import os
import re
import tempfile
import time
from typing import Any, Dict, Optional, Tuple

import httpx

from .state import WorkerState

logger = logging.getLogger("b-ray-worker.music")

MUSIC_PROVIDER = os.getenv("MUSIC_PROVIDER", "shazamio").strip().lower()
AUDD_API_TOKEN = os.getenv("AUDD_API_TOKEN", "").strip()
ACRCLOUD_HOST = os.getenv("ACRCLOUD_HOST", "").strip()
ACRCLOUD_ACCESS_KEY = os.getenv("ACRCLOUD_ACCESS_KEY", "").strip()
ACRCLOUD_ACCESS_SECRET = os.getenv("ACRCLOUD_ACCESS_SECRET", "").strip()


def _write_temp_audio_sync(audio_bytes: bytes) -> str:
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
            tmp_path = tmp.name
            tmp.write(audio_bytes)
            return tmp_path
    except Exception:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


async def _recognize_music_shazamio(state: WorkerState, audio_bytes: bytes) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    if state.shazam is None:
        return None, "ShazamUnavailable"
    tmp_path = None
    try:
        async with state.get_shazam_sem():
            tmp_path = await asyncio.to_thread(_write_temp_audio_sync, audio_bytes)
            res = await asyncio.wait_for(state.shazam.recognize(tmp_path), timeout=12.0)
        track = res.get("track") if isinstance(res, dict) else getattr(res, "track", None)
        title = track.get("title") if isinstance(track, dict) else getattr(track, "title", None) if track else None
        logger.info("music[shazamio] audio=%dB found=%s title=%s", len(audio_bytes), bool(track), title)
        if not track:
            return None, None
        if isinstance(track, dict):
            images = track.get("images")
            if not isinstance(images, dict):
                images = {}
            return {
                "title": track.get("title"),
                "artist": track.get("subtitle"),
                "cover_url": images.get("coverart") or images.get("background"),
                "shazam_url": track.get("url"),
            }, None
        images = getattr(track, "images", None) or {}
        return {
            "title": getattr(track, "title", None),
            "artist": getattr(track, "subtitle", None),
            "cover_url": images.get("coverart") or images.get("background") if isinstance(images, dict) else None,
            "shazam_url": getattr(track, "url", None),
        }, None
    finally:
        if tmp_path:
            try:
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)
            except OSError:
                pass


async def _recognize_music_audd(audio_bytes: bytes) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    if not AUDD_API_TOKEN:
        return None, "MissingAuddToken"
    async with httpx.AsyncClient(timeout=12.0) as client:
        resp = await client.post(
            "https://api.audd.io/",
            data={"api_token": AUDD_API_TOKEN, "return": "apple_music,spotify"},
            files={"file": ("audio.mp3", audio_bytes, "audio/mpeg")},
        )
        resp.raise_for_status()
        payload = resp.json()
    if not isinstance(payload, dict):
        return None, "InvalidAuddResponse"
    if payload.get("status") != "success":
        err = payload.get("error")
        return None, str(err.get("error_message") if isinstance(err, dict) else (err or "AuddError"))
    result = payload.get("result")
    if not isinstance(result, dict):
        return None, None
    cover_url = None
    spotify = result.get("spotify")
    if isinstance(spotify, dict):
        album = spotify.get("album") or {}
        imgs = album.get("images") or []
        if imgs and isinstance(imgs[0], dict):
            cover_url = imgs[0].get("url")
    if not cover_url and isinstance(result.get("apple_music"), dict):
        artwork = result["apple_music"].get("artwork") or {}
        raw_url = artwork.get("url")
        if isinstance(raw_url, str):
            cover_url = raw_url.replace("{w}", "400").replace("{h}", "400")
    return {
        "title": result.get("title"),
        "artist": result.get("artist"),
        "cover_url": cover_url,
        "shazam_url": result.get("song_link"),
    }, None


async def _recognize_music_acrcloud(audio_bytes: bytes) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    if not (ACRCLOUD_HOST and ACRCLOUD_ACCESS_KEY and ACRCLOUD_ACCESS_SECRET):
        return None, "MissingAcrCloudCredentials"
    timestamp = str(int(time.time()))
    string_to_sign = f"POST\n/v1/identify\n{ACRCLOUD_ACCESS_KEY}\naudio\n1\n{timestamp}"
    signature = base64.b64encode(
        hmac.new(
            ACRCLOUD_ACCESS_SECRET.encode("utf-8"),
            string_to_sign.encode("utf-8"),
            digestmod=hashlib.sha1,
        ).digest()
    ).decode("ascii")
    clean_host = ACRCLOUD_HOST.strip().rstrip("/")
    for prefix in ("https://", "http://"):
        if clean_host.lower().startswith(prefix):
            clean_host = clean_host[len(prefix):]
    if not re.match(r"^[A-Za-z0-9][A-Za-z0-9.\-]*(:[0-9]{1,5})?$", clean_host):
        return None, "InvalidAcrCloudHost"
    url = f"https://{clean_host}/v1/identify"
    async with httpx.AsyncClient(timeout=12.0) as client:
        resp = await client.post(
            url,
            data={
                "access_key": ACRCLOUD_ACCESS_KEY,
                "sample_bytes": str(len(audio_bytes)),
                "timestamp": timestamp,
                "signature": signature,
                "data_type": "audio",
                "signature_version": "1",
            },
            files={"sample": ("audio.mp3", audio_bytes, "audio/mpeg")},
        )
        resp.raise_for_status()
        payload = resp.json()
    if not isinstance(payload, dict):
        return None, "InvalidAcrCloudResponse"
    status = payload.get("status")
    if not isinstance(status, dict):
        return None, "InvalidAcrCloudStatus"
    code = status.get("code")
    if code == 1001:  # no result
        return None, None
    if code != 0:
        return None, str(status.get("msg") or f"AcrCloudCode{code}")
    metadata = payload.get("metadata")
    music_list = metadata.get("music") if isinstance(metadata, dict) else None
    if not isinstance(music_list, list) or not music_list or not isinstance(music_list[0], dict):
        return None, None
    top = music_list[0]
    artists = top.get("artists")
    artist_name = artists[0].get("name") if isinstance(artists, list) and artists and isinstance(artists[0], dict) else None
    return {
        "title": top.get("title"),
        "artist": artist_name,
        "cover_url": None,
        "shazam_url": None,
    }, None


async def recognize_music(state: WorkerState, audio_bytes: Optional[bytes]) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    if not audio_bytes or MUSIC_PROVIDER == "none":
        return None, None
    if state.music_breaker.is_open():
        return None, "MusicCircuitOpen"
    try:
        if MUSIC_PROVIDER == "audd":
            track, err = await _recognize_music_audd(audio_bytes)
        elif MUSIC_PROVIDER == "acrcloud":
            track, err = await _recognize_music_acrcloud(audio_bytes)
        elif MUSIC_PROVIDER == "shazamio":
            track, err = await _recognize_music_shazamio(state, audio_bytes)
        else:
            return None, f"UnsupportedMusicProvider:{MUSIC_PROVIDER}"

        if err in ("MissingAuddToken", "MissingAcrCloudCredentials"):
            return track, err
        if err:
            opened = state.music_breaker.record_failure()
            if opened:
                logger.warning("music[%s] circuit opened for %ds after %s", MUSIC_PROVIDER, state.music_breaker.cooldown_seconds, err)
        else:
            state.music_breaker.record_success()
        return track, err
    except Exception as e:
        opened = state.music_breaker.record_failure()
        logger.warning(
            "music_err[%s] audio=%dB err=%s: %s circuit_open=%s",
            MUSIC_PROVIDER,
            len(audio_bytes) if audio_bytes else 0,
            type(e).__name__,
            e,
            opened,
        )
        return None, type(e).__name__
