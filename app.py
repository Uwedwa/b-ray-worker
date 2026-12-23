import asyncio
import base64
import hashlib
import hmac
import inspect
import ipaddress
import json
import os
import re
import socket
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urljoin, urlparse

os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", str(4096 * 4096))

import cv2
import httpx
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from insightface.app import FaceAnalysis
from shazamio import Shazam

CACHE_DIR = Path("/app/cache/cast")
ANIME_CACHE_DIR = Path("/app/cache/anime_cast")
CACHE_DIR.mkdir(parents=True, exist_ok=True)
ANIME_CACHE_DIR.mkdir(parents=True, exist_ok=True)

ANIME_CASCADE_PATH = Path("/app/models/lbpcascade_animeface.xml")
ANIME_DET_PATH = Path("/app/models/anime_face_detect_v1.4_n.onnx")
CCIP_FEAT_PATH = Path("/app/models/ccip_feat.onnx")
CCIP_METRICS_PATH = Path("/app/models/ccip_metrics.onnx")

WORKER_TOKEN = os.getenv("XRAY_WORKER_TOKEN", "")
MODEL_NAME = (os.getenv("FACE_MODEL") or os.getenv("INSIGHTFACE_MODEL") or "buffalo_l").strip()
ALLOWED_FACE_MODELS = {"buffalo_l", "buffalo_s", "buffalo_sc", "antelopev2"}
FACE_THRESHOLD = float(os.getenv("FACE_THRESHOLD", "0.32"))
CCIP_THRESHOLD = float(os.getenv("CCIP_THRESHOLD", "0.21"))
MAX_REFS = int(os.getenv("MAX_FACE_REFS", "5"))
SELF_LEARN_MIN = float(os.getenv("SELF_LEARN_MIN", "0.58"))
NO_FACE_TTL_SECONDS = 3600
MAX_FRAME_BYTES = int(os.getenv("MAX_FRAME_BYTES", str(10 * 1024 * 1024)))
MAX_AUDIO_BYTES = int(os.getenv("MAX_AUDIO_BYTES", str(15 * 1024 * 1024)))
MAX_IMAGE_BYTES = int(os.getenv("MAX_IMAGE_BYTES", str(10 * 1024 * 1024)))
MAX_IMAGE_PIXELS = int(os.getenv("MAX_IMAGE_PIXELS", str(4096 * 4096)))
MAX_CAST_ITEMS = int(os.getenv("MAX_CAST_ITEMS", "250"))
ALLOWED_INTERNAL_IMAGE_HOSTS = {
    h.strip().lower()
    for h in os.getenv("ALLOWED_INTERNAL_IMAGE_HOSTS", "10.0.3.3").split(",")
    if h.strip()
}
shazam_sem = asyncio.Semaphore(2)
MUSIC_PROVIDER = os.getenv("MUSIC_PROVIDER", "shazamio").strip().lower()
AUDD_API_TOKEN = os.getenv("AUDD_API_TOKEN", "").strip()
ACRCLOUD_HOST = os.getenv("ACRCLOUD_HOST", "").strip()
ACRCLOUD_ACCESS_KEY = os.getenv("ACRCLOUD_ACCESS_KEY", "").strip()
ACRCLOUD_ACCESS_SECRET = os.getenv("ACRCLOUD_ACCESS_SECRET", "").strip()
MUSIC_CIRCUIT_FAIL_THRESHOLD = max(1, int(os.getenv("MUSIC_CIRCUIT_FAIL_THRESHOLD", "3")))
MUSIC_CIRCUIT_COOLDOWN_SECONDS = max(10, int(os.getenv("MUSIC_CIRCUIT_COOLDOWN_SECONDS", "120")))

_music_fail_count = 0
_music_circuit_open_until = 0.0
_music_cb_lock = threading.Lock()


def _music_circuit_is_open(now: Optional[float] = None) -> bool:
    ts = time.monotonic() if now is None else now
    with _music_cb_lock:
        return ts < _music_circuit_open_until


def _music_circuit_record_success() -> None:
    global _music_fail_count, _music_circuit_open_until
    with _music_cb_lock:
        _music_fail_count = 0
        _music_circuit_open_until = 0.0


def _music_circuit_record_failure(now: Optional[float] = None) -> bool:
    global _music_fail_count, _music_circuit_open_until
    ts = time.monotonic() if now is None else now
    with _music_cb_lock:
        _music_fail_count += 1
        if _music_fail_count >= MUSIC_CIRCUIT_FAIL_THRESHOLD:
            _music_circuit_open_until = ts + MUSIC_CIRCUIT_COOLDOWN_SECONDS
            return True
        return False

CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)

app = FastAPI(title="Jellyfin X-Ray Worker", version="0.5.0")
face_app: Optional[FaceAnalysis] = None
anime_cascade: Optional[Any] = None
anime_det_session: Optional[ort.InferenceSession] = None
ccip_feat_session: Optional[ort.InferenceSession] = None
ccip_metrics_session: Optional[ort.InferenceSession] = None
shazam = Shazam()
_face_lock = threading.Lock()
_anime_lock = threading.Lock()
_ref_write_lock = threading.Lock()
_no_face_cache: Dict[str, float] = {}
_tmdb_checked_cache: Dict[str, float] = {}


@app.on_event("startup")
def load_models() -> None:
    global face_app, anime_cascade, anime_det_session, ccip_feat_session, ccip_metrics_session
    insightface_root = os.path.expanduser(os.getenv("INSIGHTFACE_HOME", "~/.insightface"))
    if MODEL_NAME not in ALLOWED_FACE_MODELS:
        raise RuntimeError(f"Unsupported FACE_MODEL '{MODEL_NAME}'. Allowed: {sorted(ALLOWED_FACE_MODELS)}")
    if MUSIC_PROVIDER not in ("shazamio", "audd", "acrcloud", "none"):
        print(f"[xray] WARNING: Unsupported MUSIC_PROVIDER '{MUSIC_PROVIDER}'. Music recognition will be skipped until fixed.", flush=True)
    print(
        f"[xray] Loading face model '{MODEL_NAME}' into '{insightface_root}'. "
        "Note: pretrained InsightFace model weights are downloaded from upstream on first run "
        "and are subject to their upstream license (non-commercial research only).",
        flush=True,
    )
    face_app = FaceAnalysis(name=MODEL_NAME, root=insightface_root, providers=["CPUExecutionProvider"])
    face_app.prepare(ctx_id=0, det_size=(640, 640))
    if ANIME_CASCADE_PATH.exists():
        clf = cv2.CascadeClassifier(str(ANIME_CASCADE_PATH))
        if not clf.empty():
            anime_cascade = clf
    if ANIME_DET_PATH.exists():
        anime_det_session = ort.InferenceSession(str(ANIME_DET_PATH), providers=["CPUExecutionProvider"])
    if CCIP_FEAT_PATH.exists() and CCIP_METRICS_PATH.exists():
        ccip_feat_session = ort.InferenceSession(str(CCIP_FEAT_PATH), providers=["CPUExecutionProvider"])
        ccip_metrics_session = ort.InferenceSession(str(CCIP_METRICS_PATH), providers=["CPUExecutionProvider"])


@app.on_event("shutdown")
async def shutdown_resources() -> None:
    close_fn = getattr(shazam, "close", None)
    if callable(close_fn):
        try:
            res = close_fn()
            if inspect.isawaitable(res):
                await res
        except Exception:
            pass


def verify_token(authorization: Optional[str]) -> None:
    if not WORKER_TOKEN:
        raise HTTPException(status_code=500, detail="Worker token not configured")
    expected = f"Bearer {WORKER_TOKEN}"
    if not authorization or not hmac.compare_digest(authorization.encode("utf-8"), expected.encode("utf-8")):
        raise HTTPException(status_code=401, detail="Invalid worker token")


_BLOCKED_V6_NETS = (
    ipaddress.ip_network("64:ff9b::/96"),
    ipaddress.ip_network("64:ff9b:1::/48"),
    ipaddress.ip_network("2002::/16"),
    ipaddress.ip_network("2001::/32"),
)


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


def _safe_imdecode(img_bytes: bytes) -> Optional[np.ndarray]:
    if not img_bytes:
        return None
    try:
        arr = np.frombuffer(img_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return None
        h, w = img.shape[:2]
        if h <= 0 or w <= 0 or h * w > MAX_IMAGE_PIXELS:
            return None
        return img
    except cv2.error:
        return None


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0


def _detect_faces_sync(img_bytes: bytes) -> List[Any]:
    if face_app is None or not img_bytes:
        return []
    img = _safe_imdecode(img_bytes)
    if img is None:
        return []
    with _face_lock:
        return face_app.get(img)


def _extract_single_embedding_sync(img_bytes: bytes) -> Optional[np.ndarray]:
    faces = _detect_faces_sync(img_bytes)
    if not faces:
        return None
    best = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    return best.embedding.astype(np.float32)


def _neutralize_lighting(bgr_img: np.ndarray) -> np.ndarray:
    if bgr_img is None or bgr_img.size == 0 or bgr_img.ndim != 3 or bgr_img.shape[2] != 3:
        return bgr_img
    # Gray-world white balance (50% strength with clamped gains so natural hair/skin color stays intact)
    f = bgr_img.astype(np.float32)
    means = f.mean(axis=(0, 1)) + 1e-6
    gray_mean = float(means.mean())
    scales = np.clip(gray_mean / means, 0.5, 2.5)
    balanced = np.clip(f * scales, 0, 255)
    blended = np.clip(0.5 * f + 0.5 * balanced, 0, 255).astype(np.uint8)
    if blended.shape[0] < 12 or blended.shape[1] < 12:
        return blended
    lab = cv2.cvtColor(blended, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_eq = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(4, 4)).apply(l_ch)
    return cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)


def _extract_ccip_feat_sync(bgr_img: np.ndarray) -> Optional[np.ndarray]:
    if ccip_feat_session is None or bgr_img is None or bgr_img.size == 0:
        return None
    norm_bgr = _neutralize_lighting(bgr_img)
    rgb = cv2.cvtColor(norm_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (384, 384), interpolation=cv2.INTER_CUBIC)
    arr = (resized.astype(np.float32) / 255.0 - CLIP_MEAN) / CLIP_STD
    chw = np.transpose(arr, (2, 0, 1))[None, ...].astype(np.float32)
    with _anime_lock:
        out = ccip_feat_session.run(["output"], {"input": chw})[0][0]
    return out.astype(np.float32)


def _ccip_distances_sync(query_feat: np.ndarray, ref_feats: np.ndarray) -> np.ndarray:
    refs = np.atleast_2d(ref_feats).astype(np.float32)
    if ccip_metrics_session is None or refs.shape[0] == 0 or refs.ndim != 2 or refs.shape[1] != query_feat.shape[0]:
        return np.ones((refs.shape[0],), dtype=np.float32)
    batch = np.vstack([query_feat[None, :], refs]).astype(np.float32)
    with _anime_lock:
        mat = ccip_metrics_session.run(["output"], {"input": batch})[0]
    return mat[0, 1:]


def _detect_anime_faces_yolov8(img: np.ndarray) -> List[Tuple[int, int, int, int]]:
    if anime_det_session is None:
        return []
    ih, iw = img.shape[:2]
    in_meta = anime_det_session.get_inputs()[0]
    in_shape = in_meta.shape
    target_h = in_shape[2] if len(in_shape) == 4 and isinstance(in_shape[2], int) and in_shape[2] > 0 else 640
    target_w = in_shape[3] if len(in_shape) == 4 and isinstance(in_shape[3], int) and in_shape[3] > 0 else 640
    scale = min(target_w / iw, target_h / ih)
    nw, nh = max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))
    sx, sy = nw / iw, nh / ih
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((target_h, target_w, 3), 114, dtype=np.uint8)
    canvas[:nh, :nw] = resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    inp = np.transpose(rgb, (2, 0, 1))[None, ...]
    with _anime_lock:
        out = anime_det_session.run(None, {in_meta.name: inp})
    pred = out[0]
    if pred.ndim == 3:
        pred = pred[0]
    if pred.ndim != 2 or pred.size == 0:
        return []
    if pred.shape[0] in (5, 6) and pred.shape[1] not in (5, 6):
        pred = np.transpose(pred, (1, 0))
    if pred.shape[0] == 0 or pred.shape[1] < 5:
        return []
    confs = pred[:, 4] if pred.shape[1] == 5 else np.max(pred[:, 4:], axis=1)
    mask = confs >= 0.35
    if not np.any(mask):
        return []
    filtered = pred[mask]
    filtered_confs = confs[mask]
    boxes_xywh: List[List[int]] = []
    scores: List[float] = []
    for row, conf_val in zip(filtered, filtered_confs):
        if not np.isfinite(row[:4]).all() or not np.isfinite(conf_val):
            continue
        cx, cy, bw, bh, conf = float(row[0]), float(row[1]), float(row[2]), float(row[3]), float(conf_val)
        x1 = max(0, int(round((cx - bw / 2.0) / sx)))
        y1 = max(0, int(round((cy - bh / 2.0) / sy)))
        x2 = min(iw, int(round((cx + bw / 2.0) / sx)))
        y2 = min(ih, int(round((cy + bh / 2.0) / sy)))
        if (x2 - x1) >= 16 and (y2 - y1) >= 16:
            boxes_xywh.append([x1, y1, x2 - x1, y2 - y1])
            scores.append(conf)
    if not boxes_xywh:
        return []
    indices = cv2.dnn.NMSBoxes(boxes_xywh, scores, 0.35, 0.45)
    if indices is None or len(indices) == 0:
        return []
    result: List[Tuple[int, int, int, int]] = []
    for idx in np.array(indices).flatten():
        x1, y1, bw, bh = boxes_xywh[int(idx)]
        result.append((x1, y1, bw, bh))
    return result


def _detect_anime_faces_sync(img_bytes: bytes) -> List[Tuple[List[float], np.ndarray]]:
    if (anime_det_session is None and anime_cascade is None) or ccip_feat_session is None or not img_bytes:
        return []
    img = _safe_imdecode(img_bytes)
    if img is None:
        return []
    ih, iw = img.shape[:2]

    boxes: List[Tuple[int, int, int, int]] = []
    det_stage = "yolov8n_anime"
    if anime_det_session is not None:
        boxes = _detect_anime_faces_yolov8(img)
    elif anime_cascade is not None:
        scale = 1.0
        det_img = img
        if iw > 640:
            scale = iw / 640.0
            det_img = cv2.resize(img, (640, max(1, int(ih / scale))), interpolation=cv2.INTER_AREA)

        gray = cv2.cvtColor(det_img, cv2.COLOR_BGR2GRAY)
        eq_gray = cv2.equalizeHist(gray)
        with _anime_lock:
            det_stage = "eq_1.05_2"
            faces = anime_cascade.detectMultiScale(eq_gray, scaleFactor=1.05, minNeighbors=2, minSize=(20, 20))
            if len(faces) == 0:
                det_stage = "gray_1.05_2"
                faces = anime_cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=2, minSize=(20, 20))
            if len(faces) == 0:
                det_stage = "eq_1.03_1"
                faces = anime_cascade.detectMultiScale(eq_gray, scaleFactor=1.03, minNeighbors=1, minSize=(24, 24))
            if len(faces) == 0:
                det_stage = "gray_1.03_1"
                faces = anime_cascade.detectMultiScale(gray, scaleFactor=1.03, minNeighbors=1, minSize=(24, 24))

        for (x, y, w, h) in faces:
            boxes.append((int(x * scale), int(y * scale), int(w * scale), int(h * scale)))

    if not boxes and anime_det_session is None and face_app is not None:
        det_stage = "insightface_fallback"
        with _face_lock:
            real_faces = face_app.get(img)
        for rf in real_faces:
            bx1 = max(0, min(iw, int(rf.bbox[0])))
            by1 = max(0, min(ih, int(rf.bbox[1])))
            bx2 = max(0, min(iw, int(rf.bbox[2])))
            by2 = max(0, min(ih, int(rf.bbox[3])))
            bw = bx2 - bx1
            bh = by2 - by1
            if bw >= 16 and bh >= 16:
                boxes.append((bx1, by1, bw, bh))

    results: List[Tuple[List[float], np.ndarray]] = []
    crop_info: List[str] = []
    for (x, y, w, h) in boxes:
        # Include hair + jaw + collar context while avoiding neighboring characters in crowded scenes
        pad_x = int(w * 0.35)
        pad_top = int(h * 0.50)
        pad_bot = int(h * 0.35)
        x1 = max(0, int(x) - pad_x)
        y1 = max(0, int(y) - pad_top)
        x2 = min(iw, int(x + w) + pad_x)
        y2 = min(ih, int(y + h) + pad_bot)
        if (x2 - x1) < 16 or (y2 - y1) < 16:
            continue
        crop = img[y1:y2, x1:x2]
        crop_info.append(f"{x2 - x1}x{y2 - y1}@({x1},{y1})")
        emb = _extract_ccip_feat_sync(crop)
        if emb is not None:
            results.append(([float(x), float(y), float(x + w), float(y + h)], emb))
    print(f"[xray-anime-det] img={iw}x{ih} stage={det_stage} raw_boxes={len(boxes)} cropped={len(results)} crops={crop_info}", flush=True)
    return results


def _extract_anime_portrait_embedding_sync(img_bytes: bytes) -> Optional[np.ndarray]:
    if ccip_feat_session is None or not img_bytes:
        return None
    img = _safe_imdecode(img_bytes)
    if img is None:
        return None
    # AniList character portraits are already centered character busts; use full portrait for CCIP
    return _extract_ccip_feat_sync(img)


def load_cached_refs(pid: str, cache_dir: Path = CACHE_DIR, expected_dim: Optional[int] = None) -> Optional[np.ndarray]:
    cache_file = cache_dir / f"{safe_pid(pid)}.npy"
    if not cache_file.exists():
        return None
    try:
        arr = np.load(cache_file, allow_pickle=False)
        arr = np.atleast_2d(arr.astype(np.float32))
        if arr.ndim != 2 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
            return None
        if not np.isfinite(arr).all():
            return None
        if expected_dim is not None and arr.shape[1] != expected_dim:
            return None
        return arr
    except Exception:
        return None


def _save_refs_locked_sync(pid: str, refs: np.ndarray, cache_dir: Path = CACHE_DIR) -> None:
    with _ref_write_lock:
        save_cached_refs(pid, refs, cache_dir)


def _merge_and_save_refs_locked_sync(pid: str, fallback: np.ndarray, extra: List[np.ndarray], cache_dir: Path = CACHE_DIR) -> np.ndarray:
    with _ref_write_lock:
        disk_cur = load_cached_refs(pid, cache_dir, expected_dim=fallback.shape[1])
        cur = disk_cur if disk_cur is not None else fallback
        valid_extra = [e for e in extra if isinstance(e, np.ndarray) and e.ndim == 1 and e.shape[0] == cur.shape[1] and np.isfinite(e).all()]
        if not valid_extra:
            return cur
        merged = np.vstack([cur, *valid_extra])[:MAX_REFS]
        save_cached_refs(pid, merged, cache_dir)
        return merged


def save_cached_refs(pid: str, refs: np.ndarray, cache_dir: Path = CACHE_DIR) -> None:
    try:
        spid = safe_pid(pid)
        target = cache_dir / f"{spid}.npy"
        fd, tmp_name = tempfile.mkstemp(prefix=f".{spid}_", suffix=".npy", dir=str(cache_dir))
        os.close(fd)
        try:
            with open(tmp_name, "wb") as f:
                np.save(f, np.atleast_2d(refs.astype(np.float32)))
            os.replace(tmp_name, target)
        finally:
            if os.path.exists(tmp_name):
                os.remove(tmp_name)
    except Exception:
        pass


def _append_cached_ref_safe(pid: str, new_emb: np.ndarray, cache_dir: Path, dedup_sim: Optional[float] = None) -> Optional[np.ndarray]:
    with _ref_write_lock:
        current = load_cached_refs(pid, cache_dir)
        if current is None:
            return None
        if current.shape[0] >= MAX_REFS:
            return current
        if current.shape[1] != new_emb.shape[-1]:
            return current
        if dedup_sim is not None and any(cosine_sim(new_emb, ref) >= dedup_sim for ref in current):
            return current
        updated = np.vstack([current, new_emb])[:MAX_REFS]
        save_cached_refs(pid, updated, cache_dir)
        return updated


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


def _is_no_face_cached(pid: str) -> bool:
    exp = _no_face_cache.get(pid)
    if exp is None:
        return False
    if time.monotonic() > exp:
        _no_face_cache.pop(pid, None)
        return False
    return True


def _mark_no_face(pid: str, ttl_seconds: int = NO_FACE_TTL_SECONDS) -> None:
    if len(_no_face_cache) > 5000:
        _no_face_cache.clear()
    _no_face_cache[pid] = time.monotonic() + ttl_seconds


def _is_tmdb_checked(key: str) -> bool:
    exp = _tmdb_checked_cache.get(key)
    if exp is None:
        return False
    if time.monotonic() > exp:
        _tmdb_checked_cache.pop(key, None)
        return False
    return True


def _mark_tmdb_checked(key: str, ttl_seconds: int = 86400) -> None:
    if len(_tmdb_checked_cache) > 5000:
        _tmdb_checked_cache.clear()
    _tmdb_checked_cache[key] = time.monotonic() + ttl_seconds


async def fetch_tmdb_refs(
    client: httpx.AsyncClient,
    tmdb_id: str,
    tmdb_api_key: str,
    base_emb: np.ndarray,
) -> Tuple[List[np.ndarray], bool]:
    added: List[np.ndarray] = []
    if not tmdb_id.isdigit():
        return added, True
    try:
        r = await client.get(
            f"https://api.themoviedb.org/3/person/{tmdb_id}/images",
            params={"api_key": tmdb_api_key},
            timeout=6.0,
            follow_redirects=False,
        )
        if r.status_code == 429 or r.status_code >= 500:
            return added, False
        if r.status_code != 200:
            return added, True
        profiles = r.json().get("profiles") or []
        for prof in profiles[1:6]:
            if len(added) >= 3:
                break
            fp = prof.get("file_path")
            if not isinstance(fp, str) or not fp.startswith("/") or ".." in fp or "@" in fp or "?" in fp or "#" in fp:
                continue
            try:
                img_bytes = await _safe_fetch_image(client, f"https://image.tmdb.org/t/p/w342{fp}", timeout_sec=6.0)
            except httpx.HTTPError:
                continue
            if not img_bytes:
                continue
            emb = await asyncio.to_thread(_extract_single_embedding_sync, img_bytes)
            if emb is None:
                continue
            sim = cosine_sim(base_emb, emb)
            if 0.45 <= sim < 0.92:
                added.append(emb)
        return added, True
    except Exception:
        return added, False


async def get_cast_embeddings(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    person: Dict[str, Any],
    tmdb_api_key: Optional[str],
) -> Optional[np.ndarray]:
    raw_id = person.get("id")
    pid = str(raw_id).strip() if raw_id is not None else ""
    img_url = person.get("image_url")
    raw_tmdb = person.get("tmdb_id")
    tmdb_id = str(raw_tmdb).strip() if raw_tmdb is not None else ""
    if not pid or not isinstance(img_url, str) or not img_url or face_app is None:
        return None

    cached = await asyncio.to_thread(load_cached_refs, pid)
    if cached is not None:
        tmdb_key = f"{pid}:{tmdb_id}"
        if tmdb_api_key and tmdb_id and cached.shape[0] == 1 and not _is_tmdb_checked(tmdb_key):
            async with sem:
                extra, ok = await fetch_tmdb_refs(client, tmdb_id, tmdb_api_key, cached[0])
            _mark_tmdb_checked(tmdb_key, 86400 if ok else 120)
            if extra:
                return await asyncio.to_thread(_merge_and_save_refs_locked_sync, pid, cached, extra)
        return cached

    if _is_no_face_cached(pid):
        return None

    try:
        async with sem:
            img_bytes = await _safe_fetch_image(client, img_url, timeout_sec=8.0)
        if not img_bytes:
            _mark_no_face(pid, 600)
            return None
        base_emb = await asyncio.to_thread(_extract_single_embedding_sync, img_bytes)
        if base_emb is None:
            _mark_no_face(pid)
            return None
        refs = [base_emb]
        if tmdb_api_key and tmdb_id:
            async with sem:
                extra, ok = await fetch_tmdb_refs(client, tmdb_id, tmdb_api_key, base_emb)
            _mark_tmdb_checked(f"{pid}:{tmdb_id}", 86400 if ok else 120)
            refs.extend(extra)
        merged = np.vstack(refs[:MAX_REFS])
        await asyncio.to_thread(_save_refs_locked_sync, pid, merged)
        return merged
    except Exception:
        _mark_no_face(pid, 300)
        return None


async def get_anime_cast_embeddings(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    person: Dict[str, Any],
) -> Optional[np.ndarray]:
    raw_id = person.get("id")
    pid = str(raw_id).strip() if raw_id is not None else ""
    img_url = person.get("image_url")
    if not pid or not isinstance(img_url, str) or not img_url or ccip_feat_session is None:
        return None

    cached = await asyncio.to_thread(load_cached_refs, pid, ANIME_CACHE_DIR)
    if cached is not None:
        return cached

    cache_key = f"anime:{pid}"
    if _is_no_face_cached(cache_key):
        return None

    try:
        async with sem:
            img_bytes = await _safe_fetch_image(client, img_url, timeout_sec=8.0)
        if not img_bytes:
            _mark_no_face(cache_key, 600)
            return None
        base_emb = await asyncio.to_thread(_extract_anime_portrait_embedding_sync, img_bytes)
        if base_emb is None:
            _mark_no_face(cache_key)
            return None
        merged = np.vstack([base_emb])
        await asyncio.to_thread(_save_refs_locked_sync, pid, merged, ANIME_CACHE_DIR)
        return merged
    except Exception:
        _mark_no_face(cache_key, 300)
        return None


def _matches_speaker_hint(person: Dict[str, Any], hints_lower: List[str]) -> bool:
    if not hints_lower:
        return False
    char_name = str(person.get("character") or "").strip().lower()
    actor_name = str(person.get("name") or "").strip().lower()
    for h in hints_lower:
        if len(h) < 2:
            continue
        if char_name and re.search(rf"(?<!\w){re.escape(h)}(?!\w)", char_name):
            return True
        if actor_name and h == actor_name:
            return True
    return False


def _score_anime_faces_sync(
    detected: List[Tuple[List[float], np.ndarray]],
    cast_embs: List[Tuple[Dict[str, Any], np.ndarray]],
    hints_lower: List[str],
) -> Dict[str, Dict[str, Any]]:
    matches: Dict[str, Dict[str, Any]] = {}
    for face_idx, (bbox, f_emb) in enumerate(detected):
        scored: List[Tuple[float, float, int, np.ndarray]] = []
        for idx, (p, p_refs) in enumerate(cast_embs):
            dists = _ccip_distances_sync(f_emb, p_refs)
            raw_dist = float(np.min(dists))
            adj_dist = max(0.0, raw_dist - 0.03) if _matches_speaker_hint(p, hints_lower) else raw_dist
            scored.append((adj_dist, raw_dist, idx, dists))

        if not scored:
            continue

        scored.sort(key=lambda item: (item[0], item[1]))
        best_adj, best_raw, best_idx, best_dists = scored[0]
        best_person, best_refs = cast_embs[best_idx]

        # Compute ambiguity margin strictly from raw CCIP distances so speaker_hints don't fabricate margins
        raw_sorted = sorted(item[1] for item in scored)
        raw_second = raw_sorted[1] if len(raw_sorted) > 1 else 999.0
        raw_margin = raw_second - best_raw
        adj_second = scored[1][0] if len(scored) > 1 else 999.0
        adj_margin = adj_second - best_adj

        top5 = ", ".join(
            f"{str(cast_embs[i][0].get('character') or cast_embs[i][0].get('name') or cast_embs[i][0].get('id'))}:{ad:.3f}(raw={rd:.3f})"
            for ad, rd, i, _ in scored[:5]
        )
        print(f"[xray-anime] face#{face_idx} top5=[{top5}]", flush=True)

        if best_adj <= CCIP_THRESHOLD and (best_raw <= 0.10 or raw_margin >= 0.025):
            raw_id = best_person.get("id")
            pid = str(raw_id).strip() if raw_id is not None else ""
            if not pid:
                continue
            conf = round(max(0.0, min(1.0, 1.0 - best_raw)), 3)
            if (
                len(cast_embs) >= 2
                and best_refs is not None
                and best_refs.shape[0] < MAX_REFS
                and 0.06 <= best_raw <= 0.16
                and raw_margin >= 0.05
            ):
                base_dist = float(best_dists[0])
                nearest_dist = best_raw
                if base_dist <= 0.16 and nearest_dist > 0.06:
                    updated = _append_cached_ref_safe(pid, f_emb, ANIME_CACHE_DIR)
                    if updated is not None:
                        cast_embs[best_idx] = (best_person, updated)
                        print(f"[xray-anime] self-learned {pid} refs={updated.shape[0]} dist={best_raw:.3f} margin={raw_margin:.3f}", flush=True)

            if pid not in matches or conf > matches[pid]["confidence"]:
                matches[pid] = {
                    "id": pid,
                    "name": best_person.get("name"),
                    "character": best_person.get("character"),
                    "image_url": best_person.get("image_url"),
                    "confidence": conf,
                    "bbox": [round(x, 1) for x in bbox],
                }
    return matches


async def recognize_anime_faces(
    frame_bytes: Optional[bytes],
    cast: List[Dict[str, Any]],
    speaker_hints: List[str],
) -> List[Dict[str, Any]]:
    if not cast:
        return []

    hints_lower = [h.strip().lower() for h in speaker_hints if isinstance(h, str) and h.strip()]
    matches: Dict[str, Dict[str, Any]] = {}
    detected: List[Tuple[List[float], np.ndarray]] = []

    if frame_bytes and ccip_feat_session is not None and ccip_metrics_session is not None and (anime_det_session is not None or anime_cascade is not None):
        detected = await asyncio.to_thread(_detect_anime_faces_sync, frame_bytes)
        if detected:
            sem = asyncio.Semaphore(6)
            async with httpx.AsyncClient() as client:
                tasks = [asyncio.create_task(get_anime_cast_embeddings(client, sem, p)) for p in cast]
                done: set = set()
                try:
                    done, _ = await asyncio.wait(tasks, timeout=45.0)
                finally:
                    remaining = [t for t in tasks if not t.done()]
                    for t in remaining:
                        t.cancel()
                    if remaining:
                        await asyncio.gather(*remaining, return_exceptions=True)
                embs = [t.result() if (t in done and not t.cancelled() and t.exception() is None) else None for t in tasks]
            cast_embs = [(p, e) for p, e in zip(cast, embs) if e is not None]
            print(f"[xray-anime] cast_embs={len(cast_embs)}/{len(cast)} threshold={CCIP_THRESHOLD}", flush=True)
            if cast_embs:
                matches = await asyncio.to_thread(_score_anime_faces_sync, detected, cast_embs, hints_lower)

    if hints_lower:
        for p in cast:
            raw_id = p.get("id")
            if raw_id is None:
                continue
            pid = str(raw_id).strip()
            if pid and pid not in matches and _matches_speaker_hint(p, hints_lower):
                matches[pid] = {
                    "id": pid,
                    "name": p.get("name"),
                    "character": p.get("character"),
                    "image_url": p.get("image_url"),
                    "confidence": 0.75,
                }

    print(f"[xray-anime] frame={len(frame_bytes) if frame_bytes else 0}B detected={len(detected)} cast={len(cast)} matches={len(matches)}", flush=True)
    return sorted(matches.values(), key=lambda x: x["confidence"], reverse=True)


async def recognize_faces(
    frame_bytes: Optional[bytes],
    cast: List[Dict[str, Any]],
    tmdb_api_key: Optional[str],
) -> List[Dict[str, Any]]:
    if face_app is None or not frame_bytes or not cast:
        return []

    detected = await asyncio.to_thread(_detect_faces_sync, frame_bytes)
    if not detected:
        return []

    sem = asyncio.Semaphore(6)
    async with httpx.AsyncClient() as client:
        tasks = [asyncio.create_task(get_cast_embeddings(client, sem, p, tmdb_api_key)) for p in cast]
        done_live: set = set()
        try:
            done_live, _ = await asyncio.wait(tasks, timeout=45.0)
        finally:
            remaining = [t for t in tasks if not t.done()]
            for t in remaining:
                t.cancel()
            if remaining:
                await asyncio.gather(*remaining, return_exceptions=True)
        embs = [t.result() if (t in done_live and not t.cancelled() and t.exception() is None) else None for t in tasks]

    cast_embs = [(p, e) for p, e in zip(cast, embs) if e is not None]
    if not cast_embs:
        return []

    matches: Dict[str, Dict[str, Any]] = {}
    for f in detected:
        f_emb = f.embedding.astype(np.float32)
        best_idx = -1
        best_person = None
        best_refs = None
        best_score = float("-inf")
        second_score = float("-inf")
        for idx, (p, p_refs) in enumerate(cast_embs):
            matching_refs = [ref for ref in p_refs if ref.shape == f_emb.shape]
            if not matching_refs:
                continue
            score = max(cosine_sim(f_emb, ref) for ref in matching_refs)
            if score > best_score:
                second_score = best_score
                best_score = score
                best_idx = idx
                best_person = p
                best_refs = p_refs
            elif score > second_score:
                second_score = score

        print(f"[xray] face_candidate={best_person.get('name') if best_person else None} score={best_score:.3f}", flush=True)
        if best_person and best_score >= FACE_THRESHOLD:
            raw_id = best_person.get("id")
            if raw_id is None:
                continue
            pid = str(raw_id).strip()
            margin = (best_score - second_score) if len(cast_embs) >= 2 and second_score > float("-inf") else 0.0
            if (
                best_refs is not None
                and best_refs.shape[0] < MAX_REFS
                and SELF_LEARN_MIN <= best_score < 0.90
                and margin >= 0.05
                and cosine_sim(f_emb, best_refs[0]) >= 0.45
            ):
                updated = await asyncio.to_thread(_append_cached_ref_safe, pid, f_emb, CACHE_DIR, 0.90)
                if updated is not None:
                    cast_embs[best_idx] = (best_person, updated)
                    print(f"[xray] learned new angle for {best_person.get('name')} ({updated.shape[0]}/{MAX_REFS})", flush=True)

            conf = round(best_score, 3)
            if pid not in matches or conf > matches[pid]["confidence"]:
                matches[pid] = {
                    "id": pid,
                    "name": best_person.get("name"),
                    "character": best_person.get("character"),
                    "image_url": best_person.get("image_url"),
                    "confidence": conf,
                    "bbox": [round(float(x), 1) for x in f.bbox],
                }

    print(f"[xray] frame={len(frame_bytes)}B detected={len(detected)} cast={len(cast)} cast_embs={len(cast_embs)} matches={len(matches)}", flush=True)
    return sorted(matches.values(), key=lambda x: x["confidence"], reverse=True)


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


async def _recognize_music_shazamio(audio_bytes: bytes) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    tmp_path = None
    try:
        async with shazam_sem:
            tmp_path = await asyncio.to_thread(_write_temp_audio_sync, audio_bytes)
            res = await asyncio.wait_for(shazam.recognize(tmp_path), timeout=12.0)
        track = res.get("track") if isinstance(res, dict) else getattr(res, "track", None)
        print(f"[xray] music[shazamio] audio={len(audio_bytes)}B found={bool(track)} title={track.get('title') if isinstance(track, dict) else getattr(track, 'title', None) if track else None}", flush=True)
        if not track:
            return None, None
        if isinstance(track, dict):
            images = track.get("images") or {}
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
    if payload.get("status") != "success":
        err = payload.get("error") or {}
        return None, str(err.get("error_message") or "AuddError")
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
    status = payload.get("status") or {}
    code = status.get("code")
    if code == 1001:  # no result
        return None, None
    if code != 0:
        return None, str(status.get("msg") or f"AcrCloudCode{code}")
    music_list = (payload.get("metadata") or {}).get("music") or []
    if not music_list:
        return None, None
    top = music_list[0]
    artists = top.get("artists") or []
    artist_name = artists[0].get("name") if artists and isinstance(artists[0], dict) else None
    return {
        "title": top.get("title"),
        "artist": artist_name,
        "cover_url": None,
        "shazam_url": None,
    }, None


async def recognize_music(audio_bytes: Optional[bytes]) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    if not audio_bytes or MUSIC_PROVIDER == "none":
        return None, None
    if _music_circuit_is_open():
        return None, "MusicCircuitOpen"
    try:
        if MUSIC_PROVIDER == "audd":
            track, err = await _recognize_music_audd(audio_bytes)
        elif MUSIC_PROVIDER == "acrcloud":
            track, err = await _recognize_music_acrcloud(audio_bytes)
        elif MUSIC_PROVIDER == "shazamio":
            track, err = await _recognize_music_shazamio(audio_bytes)
        else:
            return None, f"UnsupportedMusicProvider:{MUSIC_PROVIDER}"

        if err in ("MissingAuddToken", "MissingAcrCloudCredentials"):
            return track, err
        if err:
            opened = _music_circuit_record_failure()
            if opened:
                print(f"[xray] music[{MUSIC_PROVIDER}] circuit opened for {MUSIC_CIRCUIT_COOLDOWN_SECONDS}s after {err}", flush=True)
        else:
            _music_circuit_record_success()
        return track, err
    except Exception as e:
        opened = _music_circuit_record_failure()
        print(f"[xray] music_err[{MUSIC_PROVIDER}] audio={len(audio_bytes) if audio_bytes else 0}B err={type(e).__name__}: {e} circuit_open={opened}", flush=True)
        return None, type(e).__name__


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "music_provider": MUSIC_PROVIDER,
        "ready": face_app is not None,
        "anime_ready": ccip_feat_session is not None and ccip_metrics_session is not None and (anime_det_session is not None or anime_cascade is not None),
    }


@app.post("/analyze")
async def analyze(
    frame: Optional[UploadFile] = File(None),
    audio: Optional[UploadFile] = File(None),
    cast_json: str = Form("[]"),
    tmdb_api_key: Optional[str] = Form(None),
    mode: str = Form("live"),
    speaker_hints_json: str = Form("[]"),
    authorization: Optional[str] = Header(None),
) -> Dict[str, Any]:
    verify_token(authorization)
    try:
        cast = json.loads(cast_json)
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="Invalid cast_json")
    if not isinstance(cast, list) or not all(isinstance(p, dict) for p in cast):
        raise HTTPException(status_code=400, detail="cast_json must be a JSON array of objects")
    if len(cast) > MAX_CAST_ITEMS:
        raise HTTPException(status_code=400, detail=f"cast_json exceeds max items ({MAX_CAST_ITEMS})")

    mode_norm = mode.strip().lower()
    if mode_norm not in ("live", "anime"):
        raise HTTPException(status_code=400, detail="mode must be 'live' or 'anime'")

    try:
        speaker_hints = json.loads(speaker_hints_json)
        if not isinstance(speaker_hints, list):
            speaker_hints = []
        speaker_hints = [h.strip()[:80] for h in speaker_hints if isinstance(h, str) and h.strip()][:20]
    except json.JSONDecodeError:
        speaker_hints = []

    frame_bytes = await _read_limited(frame, MAX_FRAME_BYTES, "frame")
    audio_bytes = await _read_limited(audio, MAX_AUDIO_BYTES, "audio")

    if frame_bytes and mode_norm == "live" and face_app is None:
        raise HTTPException(status_code=503, detail="Face model is still loading; please retry shortly.")

    if mode_norm == "anime":
        face_task = asyncio.create_task(recognize_anime_faces(frame_bytes, cast, speaker_hints))
    else:
        face_task = asyncio.create_task(recognize_faces(frame_bytes, cast, tmdb_api_key))
    music_task = asyncio.create_task(recognize_music(audio_bytes))
    try:
        actors, (music, music_error) = await asyncio.gather(face_task, music_task)
    finally:
        for t in (face_task, music_task):
            if not t.done():
                t.cancel()
        await asyncio.gather(face_task, music_task, return_exceptions=True)
    return {
        "actors": actors,
        "music": music,
        "music_error": music_error,
    }
