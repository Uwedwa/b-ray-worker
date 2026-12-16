import asyncio
import json
import os
import re
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import httpx
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from insightface.app import FaceAnalysis
from shazamio import Shazam

CACHE_DIR = Path("/app/cache/cast")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

WORKER_TOKEN = os.getenv("XRAY_WORKER_TOKEN", "changeme-xray-token")
MODEL_NAME = os.getenv("INSIGHTFACE_MODEL", "buffalo_l")
FACE_THRESHOLD = float(os.getenv("FACE_THRESHOLD", "0.32"))
MAX_REFS = int(os.getenv("MAX_FACE_REFS", "5"))
SELF_LEARN_MIN = float(os.getenv("SELF_LEARN_MIN", "0.58"))
NO_FACE_TTL_SECONDS = 3600

app = FastAPI(title="Jellyfin X-Ray Worker", version="0.3.0")
face_app: Optional[FaceAnalysis] = None
active_providers: List[str] = ["CPUExecutionProvider"]
shazam = Shazam()
_face_lock = threading.Lock()
_no_face_cache: Dict[str, float] = {}


@app.on_event("startup")
def load_models() -> None:
    global face_app, active_providers
    avail = ort.get_available_providers()
    use_gpu = os.getenv("XRAY_USE_GPU", "1").strip().lower() not in ("0", "false", "no")
    if use_gpu and "CUDAExecutionProvider" in avail:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        ctx_id = 0
    else:
        providers = ["CPUExecutionProvider"]
        ctx_id = -1

    try:
        fa = FaceAnalysis(name=MODEL_NAME, providers=providers)
        fa.prepare(ctx_id=ctx_id, det_size=(640, 640))
        face_app = fa
        active_providers = providers
    except Exception as ex:
        print(f"[xray] GPU init failed ({ex}), falling back to CPUExecutionProvider", flush=True)
        fa = FaceAnalysis(name=MODEL_NAME, providers=["CPUExecutionProvider"])
        fa.prepare(ctx_id=-1, det_size=(640, 640))
        face_app = fa
        active_providers = ["CPUExecutionProvider"]
    print(f"[xray] Loaded model={MODEL_NAME} providers={active_providers}", flush=True)


def verify_token(authorization: Optional[str]) -> None:
    if not WORKER_TOKEN:
        return
    if not authorization or authorization != f"Bearer {WORKER_TOKEN}":
        raise HTTPException(status_code=401, detail="Invalid worker token")


def safe_pid(pid: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]", "_", pid.strip())
    return cleaned or "unknown"


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0


def _detect_faces_sync(img_bytes: bytes) -> List[Any]:
    if face_app is None or not img_bytes:
        return []
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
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


def load_cached_refs(pid: str) -> Optional[np.ndarray]:
    cache_file = CACHE_DIR / f"{safe_pid(pid)}.npy"
    if not cache_file.exists():
        return None
    try:
        arr = np.load(cache_file)
        arr = np.atleast_2d(arr.astype(np.float32))
        return arr if arr.shape[0] > 0 else None
    except Exception:
        return None


def save_cached_refs(pid: str, refs: np.ndarray) -> None:
    try:
        spid = safe_pid(pid)
        target = CACHE_DIR / f"{spid}.npy"
        fd, tmp_name = tempfile.mkstemp(prefix=f".{spid}_", suffix=".npy", dir=str(CACHE_DIR))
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


def _is_no_face_cached(pid: str) -> bool:
    exp = _no_face_cache.get(pid)
    if exp is None:
        return False
    if time.monotonic() > exp:
        _no_face_cache.pop(pid, None)
        return False
    return True


def _mark_no_face(pid: str) -> None:
    if len(_no_face_cache) > 5000:
        _no_face_cache.clear()
    _no_face_cache[pid] = time.monotonic() + NO_FACE_TTL_SECONDS


async def fetch_tmdb_refs(
    client: httpx.AsyncClient,
    tmdb_id: str,
    tmdb_api_key: str,
    base_emb: np.ndarray,
) -> List[np.ndarray]:
    added: List[np.ndarray] = []
    try:
        r = await client.get(
            f"https://api.themoviedb.org/3/person/{tmdb_id}/images",
            params={"api_key": tmdb_api_key},
            timeout=6.0,
        )
        if r.status_code != 200:
            return added
        profiles = r.json().get("profiles") or []
        for prof in profiles[1:6]:
            if len(added) >= 3:
                break
            fp = prof.get("file_path")
            if not fp:
                continue
            ir = await client.get(f"https://image.tmdb.org/t/p/w342{fp}", timeout=6.0)
            if ir.status_code != 200:
                continue
            emb = await asyncio.to_thread(_extract_single_embedding_sync, ir.content)
            if emb is None:
                continue
            sim = cosine_sim(base_emb, emb)
            if 0.45 <= sim < 0.92:
                added.append(emb)
    except Exception:
        pass
    return added


async def get_cast_embeddings(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    person: Dict[str, Any],
    tmdb_api_key: Optional[str],
) -> Optional[np.ndarray]:
    pid = str(person.get("id", "")).strip()
    img_url = person.get("image_url")
    tmdb_id = str(person.get("tmdb_id") or "").strip()
    if not pid or not img_url or face_app is None:
        return None

    cached = load_cached_refs(pid)
    if cached is not None:
        if tmdb_api_key and tmdb_id and cached.shape[0] == 1:
            async with sem:
                extra = await fetch_tmdb_refs(client, tmdb_id, tmdb_api_key, cached[0])
            if extra:
                merged = np.vstack([cached, *extra])[:MAX_REFS]
                save_cached_refs(pid, merged)
                return merged
        return cached

    if _is_no_face_cached(pid):
        return None

    try:
        async with sem:
            resp = await client.get(img_url, timeout=8.0)
            if resp.status_code != 200:
                return None
            base_emb = await asyncio.to_thread(_extract_single_embedding_sync, resp.content)
            if base_emb is None:
                _mark_no_face(pid)
                return None
            refs = [base_emb]
            if tmdb_api_key and tmdb_id:
                refs.extend(await fetch_tmdb_refs(client, tmdb_id, tmdb_api_key, base_emb))
        merged = np.vstack(refs[:MAX_REFS])
        save_cached_refs(pid, merged)
        return merged
    except Exception:
        return None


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
        embs = await asyncio.gather(*(get_cast_embeddings(client, sem, p, tmdb_api_key) for p in cast))

    cast_embs = [(p, e) for p, e in zip(cast, embs) if e is not None]
    if not cast_embs:
        return []

    matches: Dict[str, Dict[str, Any]] = {}
    for f in detected:
        f_emb = f.embedding.astype(np.float32)
        best_person = None
        best_refs = None
        best_score = -1.0
        for p, p_refs in cast_embs:
            score = max(cosine_sim(f_emb, ref) for ref in p_refs)
            if score > best_score:
                best_score = score
                best_person = p
                best_refs = p_refs

        print(f"[xray] face_candidate={best_person.get('name') if best_person else None} score={best_score:.3f}", flush=True)
        if best_person and best_score >= FACE_THRESHOLD:
            pid = str(best_person.get("id"))

            # Self-learning: add distinct high-confidence angle to .npy cache
            if best_refs is not None and best_refs.shape[0] < MAX_REFS and SELF_LEARN_MIN <= best_score < 0.90:
                if max(cosine_sim(f_emb, ref) for ref in best_refs) < 0.90:
                    updated = np.vstack([best_refs, f_emb])[:MAX_REFS]
                    save_cached_refs(pid, updated)
                    print(f"[xray] learned new angle for {best_person.get('name')} ({updated.shape[0]}/{MAX_REFS})", flush=True)

            if pid not in matches or best_score > matches[pid]["confidence"]:
                matches[pid] = {
                    "id": pid,
                    "name": best_person.get("name"),
                    "character": best_person.get("character"),
                    "image_url": best_person.get("image_url"),
                    "confidence": round(best_score, 3),
                    "bbox": [round(float(x), 1) for x in f.bbox],
                }

    print(f"[xray] frame={len(frame_bytes)}B detected={len(detected)} cast={len(cast)} cast_embs={len(cast_embs)} matches={len(matches)}", flush=True)
    return sorted(matches.values(), key=lambda x: x["confidence"], reverse=True)


async def recognize_music(audio_bytes: Optional[bytes]) -> Optional[Dict[str, Any]]:
    if not audio_bytes:
        return None
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name
        res = await asyncio.wait_for(shazam.recognize(tmp_path), timeout=12.0)
        track = res.get("track") if isinstance(res, dict) else None
        print(f"[xray] music audio={len(audio_bytes)}B found={bool(track)} title={track.get('title') if track else None}", flush=True)
        if not track:
            return None
        images = track.get("images") or {}
        return {
            "title": track.get("title"),
            "artist": track.get("subtitle"),
            "cover_url": images.get("coverart") or images.get("background"),
            "shazam_url": track.get("url"),
        }
    except Exception as e:
        print(f"[xray] music_err audio={len(audio_bytes) if audio_bytes else 0}B err={type(e).__name__}: {e}", flush=True)
        return None
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "providers": active_providers,
        "ready": face_app is not None,
    }


@app.post("/analyze")
async def analyze(
    frame: Optional[UploadFile] = File(None),
    audio: Optional[UploadFile] = File(None),
    cast_json: str = Form("[]"),
    tmdb_api_key: Optional[str] = Form(None),
    authorization: Optional[str] = Header(None),
) -> Dict[str, Any]:
    verify_token(authorization)
    try:
        cast = json.loads(cast_json)
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="Invalid cast_json")

    frame_bytes = await frame.read() if frame else None
    audio_bytes = await audio.read() if audio else None

    actors, music = await asyncio.gather(
        recognize_faces(frame_bytes, cast, tmdb_api_key),
        recognize_music(audio_bytes),
    )
    return {
        "actors": actors,
        "music": music,
    }
