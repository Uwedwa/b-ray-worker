import asyncio
import inspect
import json
import logging
import os
from contextlib import asynccontextmanager
from typing import Any, Dict, Optional

os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", os.getenv("MAX_IMAGE_PIXELS", str(4096 * 4096)))

import cv2
import onnxruntime as ort
from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response
from insightface.app import FaceAnalysis
from pydantic import BaseModel
from shazamio import Shazam

from worker.anime import recognize_anime_faces
from worker.cache import get_learn_history, rollback_last_ref
from worker.faces import recognize_faces
from worker.music import MUSIC_PROVIDER, recognize_music
from worker.optimization import (
    FRAME_SKIP_ENABLED,
    annotate_low_confidence,
    compute_dhash,
)
from worker.security import _read_limited, verify_token
from worker.unknowns import (
    UNKNOWN_FACES_ENABLED,
    assign_unknown_cluster,
    delete_unknown_cluster,
    get_unknown_thumbnail_path,
    ALLOWED_FEEDBACK_REASONS,
    get_unknown_feedback_summary,
    list_unknown_clusters,
)
from worker.state import (
    ALLOWED_FACE_MODELS,
    ANIME_CACHE_DIR,
    ANIME_CASCADE_PATH,
    ANIME_DET_PATH,
    CACHE_DIR,
    CCIP_FEAT_PATH,
    CCIP_METRICS_PATH,
    UNKNOWN_CACHE_DIR,
    WorkerState,
)

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("b-ray-worker")

MODEL_NAME = (os.getenv("FACE_MODEL") or os.getenv("INSIGHTFACE_MODEL") or "buffalo_l").strip()
MAX_FRAME_BYTES = int(os.getenv("MAX_FRAME_BYTES", str(10 * 1024 * 1024)))
MAX_AUDIO_BYTES = int(os.getenv("MAX_AUDIO_BYTES", str(15 * 1024 * 1024)))
MAX_CAST_ITEMS = int(os.getenv("MAX_CAST_ITEMS", "250"))


def _select_execution_providers() -> list[str]:
    available = ort.get_available_providers()
    if "CUDAExecutionProvider" in available:
        selected = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    else:
        selected = ["CPUExecutionProvider"]
    logger.info("ONNX providers available=%s selected=%s", available, selected)
    return selected


def _create_ort_session(model_path: str, providers: list[str]) -> ort.InferenceSession:
    try:
        return ort.InferenceSession(model_path, providers=providers)
    except Exception as exc:
        if providers != ["CPUExecutionProvider"]:
            logger.warning("Failed to initialize %s with %s (%s); falling back to CPUExecutionProvider", model_path, providers, exc)
            return ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        raise


def load_models(state: WorkerState) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ANIME_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    UNKNOWN_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    insightface_root = os.path.expanduser(os.getenv("INSIGHTFACE_HOME", "~/.insightface"))
    if MODEL_NAME not in ALLOWED_FACE_MODELS:
        raise RuntimeError(f"Unsupported FACE_MODEL '{MODEL_NAME}'. Allowed: {sorted(ALLOWED_FACE_MODELS)}")
    if MUSIC_PROVIDER not in ("shazamio", "audd", "acrcloud", "none"):
        logger.warning("Unsupported MUSIC_PROVIDER '%s'. Music recognition will be skipped until fixed.", MUSIC_PROVIDER)
    providers = _select_execution_providers()
    logger.info(
        "Loading face model '%s' into '%s' (providers=%s). Note: pretrained InsightFace weights are subject to upstream non-commercial license.",
        MODEL_NAME,
        insightface_root,
        providers,
    )
    try:
        face_app = FaceAnalysis(name=MODEL_NAME, root=insightface_root, providers=providers)
        face_app.prepare(ctx_id=0 if "CUDAExecutionProvider" in providers else -1, det_size=(640, 640))
    except Exception as exc:
        if providers != ["CPUExecutionProvider"]:
            logger.warning("Failed to initialize FaceAnalysis with %s (%s); falling back to CPUExecutionProvider", providers, exc)
            providers = ["CPUExecutionProvider"]
            face_app = FaceAnalysis(name=MODEL_NAME, root=insightface_root, providers=providers)
            face_app.prepare(ctx_id=-1, det_size=(640, 640))
        else:
            raise
    state.face_app = face_app
    state.execution_providers = providers
    state.shazam = Shazam()
    if ANIME_CASCADE_PATH.exists():
        clf = cv2.CascadeClassifier(str(ANIME_CASCADE_PATH))
        if not clf.empty():
            state.anime_cascade = clf
    if ANIME_DET_PATH.exists():
        state.anime_det_session = _create_ort_session(str(ANIME_DET_PATH), providers)
    if CCIP_FEAT_PATH.exists() and CCIP_METRICS_PATH.exists():
        state.ccip_feat_session = _create_ort_session(str(CCIP_FEAT_PATH), providers)
        state.ccip_metrics_session = _create_ort_session(str(CCIP_METRICS_PATH), providers)


@asynccontextmanager
async def lifespan(application: FastAPI):
    state = WorkerState()
    application.state.worker = state
    await asyncio.to_thread(load_models, state)
    try:
        yield
    finally:
        close_fn = getattr(state.shazam, "close", None)
        if callable(close_fn):
            try:
                res = close_fn()
                if inspect.isawaitable(res):
                    await res
            except Exception as exc:
                logger.debug("Shazam close error: %s", exc)


app = FastAPI(title="Jellyfin X-Ray Worker", version="0.6.0", lifespan=lifespan)


def _get_state(request: Request) -> WorkerState:
    state = getattr(request.app.state, "worker", None)
    if state is None:
        state = WorkerState()
        request.app.state.worker = state
    return state


@app.get("/health")
def health(request: Request) -> Dict[str, Any]:
    state = _get_state(request)
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "music_provider": MUSIC_PROVIDER,
        "providers": getattr(state, "execution_providers", ["CPUExecutionProvider"]),
        "unknown_faces_enabled": UNKNOWN_FACES_ENABLED,
        "frame_skip_enabled": FRAME_SKIP_ENABLED,
        "ready": state.face_app is not None,
        "anime_ready": (
            state.ccip_feat_session is not None
            and state.ccip_metrics_session is not None
            and (state.anime_det_session is not None or state.anime_cascade is not None)
        ),
    }


class _EarlyAuthAndSizeMiddleware:
    """Pure ASGI middleware to reject unauthenticated or oversized POST /analyze before multipart buffering."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") == "http":
            path = (scope.get("path") or "").rstrip("/")
            method = (scope.get("method") or "").upper()
            if path == "/analyze" and method == "POST":
                from fastapi.responses import JSONResponse
                headers: Dict[str, str] = {}
                for k, v in (scope.get("headers") or []):
                    name = k.decode("latin-1").lower()
                    val = v.decode("latin-1")
                    if name == "authorization" and name in headers:
                        resp = JSONResponse(status_code=400, content={"detail": "Duplicate Authorization header"})
                        await resp(scope, receive, send)
                        return
                    headers.setdefault(name, val)
                try:
                    verify_token(headers.get("authorization"))
                except HTTPException as exc:
                    resp = JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})
                    await resp(scope, receive, send)
                    return

                max_total = MAX_FRAME_BYTES + MAX_AUDIO_BYTES + (2 * 1024 * 1024)
                cl = (headers.get("content-length") or "").strip()
                if cl and cl.isdigit() and int(cl) > max_total:
                    resp = JSONResponse(status_code=413, content={"detail": "Request payload too large"})
                    await resp(scope, receive, send)
                    return

                # Buffer chunks up to max_total to enforce a hard limit even on Transfer-Encoding: chunked
                chunks = []
                total_received = 0
                while True:
                    message = await receive()
                    if message.get("type") == "http.disconnect":
                        return
                    body = message.get("body", b"")
                    total_received += len(body)
                    if total_received > max_total:
                        resp = JSONResponse(status_code=413, content={"detail": "Request payload too large"})
                        await resp(scope, receive, send)
                        return
                    chunks.append(body)
                    if not message.get("more_body", False):
                        break

                full_body = b"".join(chunks)
                chunks.clear()
                sent_body = False

                async def _replay_receive():
                    nonlocal sent_body, full_body
                    if not sent_body:
                        sent_body = True
                        body = full_body
                        full_body = b""
                        return {"type": "http.request", "body": body, "more_body": False}
                    return await receive()

                await self.app(scope, _replay_receive, send)
                return

        await self.app(scope, receive, send)


app.add_middleware(_EarlyAuthAndSizeMiddleware)


@app.post("/analyze")
async def analyze(
    request: Request,
    frame: Optional[UploadFile] = File(None),
    audio: Optional[UploadFile] = File(None),
    cast_json: str = Form("[]"),
    tmdb_api_key: Optional[str] = Form(None),
    mode: str = Form("live"),
    speaker_hints_json: str = Form("[]"),
    media_key: str = Form(""),
    item_id: str = Form(""),
    title: str = Form(""),
    timestamp_sec: Optional[int] = Form(None),
    authorization: Optional[str] = Header(None),
) -> Dict[str, Any]:
    verify_token(authorization)
    state = _get_state(request)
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

    if frame_bytes and mode_norm == "live" and state.face_app is None:
        raise HTTPException(status_code=503, detail="Face model is still loading; please retry shortly.")

    frame_dhash = None
    cached_actors = None
    mk = media_key.strip()
    if mk:
        import hashlib
        mk_hash = hashlib.sha256(mk.encode("utf-8")).hexdigest()[:16]
        cast_ids = sorted(str(p.get("id") or "") for p in cast if isinstance(p, dict))
        cast_hash = hashlib.sha256("\n".join(cast_ids).encode("utf-8")).hexdigest()[:8]
        if mode_norm == "anime" and speaker_hints:
            sh_hash = hashlib.sha256("\n".join(sorted(speaker_hints)).encode("utf-8")).hexdigest()[:8]
            scope_key = f"{mode_norm}:{mk_hash}:{cast_hash}:{sh_hash}"
        else:
            scope_key = f"{mode_norm}:{mk_hash}:{cast_hash}"
    else:
        scope_key = ""
    if FRAME_SKIP_ENABLED and frame_bytes and scope_key:
        frame_dhash = await asyncio.to_thread(compute_dhash, frame_bytes)
        cached_actors = state.frame_cache.lookup(scope_key, frame_dhash)

    frame_skipped = cached_actors is not None
    if frame_skipped:
        async def _reuse_actors():
            return cached_actors
        face_task = asyncio.create_task(_reuse_actors())
    elif mode_norm == "anime":
        face_task = asyncio.create_task(recognize_anime_faces(state, frame_bytes, cast, speaker_hints))
    else:
        media_ctx = {
            "item_id": item_id.strip()[:64],
            "title": title.strip()[:160],
            "timestamp_sec": int(timestamp_sec) if timestamp_sec is not None and timestamp_sec >= 0 else None,
        }
        face_task = asyncio.create_task(recognize_faces(state, frame_bytes, cast, tmdb_api_key, media_ctx))
    music_task = asyncio.create_task(recognize_music(state, audio_bytes))
    try:
        actors, (music, music_error) = await asyncio.gather(face_task, music_task)
    finally:
        for t in (face_task, music_task):
            if not t.done():
                t.cancel()
        await asyncio.gather(face_task, music_task, return_exceptions=True)

    if not frame_skipped:
        actors = annotate_low_confidence(actors)
        if FRAME_SKIP_ENABLED and scope_key and frame_dhash is not None and actors:
            state.frame_cache.store(scope_key, frame_dhash, actors)

    return {
        "actors": actors,
        "music": music,
        "music_error": music_error,
        "frame_skipped": frame_skipped,
    }


class AssignUnknownRequest(BaseModel):
    person_id: str
    person_name: str = ""
    reason: str = ""


@app.get("/unknown-faces")
async def get_unknown_faces(
    request: Request,
    include_assigned: bool = False,
    authorization: Optional[str] = Header(None),
) -> Dict[str, Any]:
    verify_token(authorization)
    state = _get_state(request)
    clusters = await asyncio.to_thread(list_unknown_clusters, state, UNKNOWN_CACHE_DIR, include_assigned)
    return {"enabled": UNKNOWN_FACES_ENABLED, "clusters": clusters}


@app.get("/unknown-faces/{cluster_id}/image")
async def get_unknown_face_image(
    cluster_id: str,
    request: Request,
    authorization: Optional[str] = Header(None),
):
    verify_token(authorization)
    state = _get_state(request)
    def _read_thumb() -> Optional[bytes]:
        with state.unknown_lock:
            thumb = get_unknown_thumbnail_path(cluster_id, UNKNOWN_CACHE_DIR)
            if thumb is None:
                return None
            try:
                return thumb.read_bytes()
            except OSError:
                return None
    data = await asyncio.to_thread(_read_thumb)
    if data is None:
        raise HTTPException(status_code=404, detail="Unknown face thumbnail not found")
    return Response(content=data, media_type="image/jpeg")


@app.post("/unknown-faces/{cluster_id}/assign")
async def assign_unknown_face(
    cluster_id: str,
    body: AssignUnknownRequest,
    request: Request,
    authorization: Optional[str] = Header(None),
) -> Dict[str, Any]:
    verify_token(authorization)
    pid = body.person_id.strip()
    if not pid or len(pid) > 128:
        raise HTTPException(status_code=400, detail="Invalid person_id length")
    state = _get_state(request)
    res = await asyncio.to_thread(
        assign_unknown_cluster,
        state,
        cluster_id,
        pid,
        body.person_name,
        UNKNOWN_CACHE_DIR,
        CACHE_DIR,
        body.reason,
    )
    if res is None:
        raise HTTPException(status_code=404, detail="Unknown face cluster not found or invalid person_id")
    state.frame_cache.clear()
    return {"ok": True, **res}


@app.get("/unknown-faces/feedback")
async def get_unknown_feedback(
    limit: int = 50,
    authorization: Optional[str] = Header(None),
) -> Dict[str, Any]:
    verify_token(authorization)
    summary = await asyncio.to_thread(get_unknown_feedback_summary, UNKNOWN_CACHE_DIR, limit)
    return {"allowed_reasons": list(ALLOWED_FEEDBACK_REASONS), **summary}


@app.delete("/unknown-faces/{cluster_id}")
async def remove_unknown_face(
    cluster_id: str,
    request: Request,
    reason: str = "",
    authorization: Optional[str] = Header(None),
) -> Dict[str, Any]:
    verify_token(authorization)
    state = _get_state(request)
    deleted = await asyncio.to_thread(delete_unknown_cluster, state, cluster_id, UNKNOWN_CACHE_DIR, reason)
    if not deleted:
        raise HTTPException(status_code=404, detail="Unknown face cluster not found")
    return {"ok": True, "cluster_id": cluster_id}


@app.get("/cache/learn-history")
async def learn_history(
    person_id: Optional[str] = None,
    limit: int = 50,
    authorization: Optional[str] = Header(None),
) -> Dict[str, Any]:
    verify_token(authorization)
    entries = await asyncio.to_thread(get_learn_history, CACHE_DIR, person_id, limit)
    return {"entries": entries}


@app.post("/cache/{person_id}/rollback")
async def rollback_person_ref(
    person_id: str,
    request: Request,
    authorization: Optional[str] = Header(None),
) -> Dict[str, Any]:
    verify_token(authorization)
    pid = person_id.strip()
    if not pid or len(pid) > 128:
        raise HTTPException(status_code=400, detail="Invalid person_id length")
    state = _get_state(request)
    res = await asyncio.to_thread(rollback_last_ref, state, pid, CACHE_DIR)
    if res is None:
        raise HTTPException(status_code=409, detail="No learned embedding available to roll back (base ref preserved)")
    state.frame_cache.clear()
    return {"ok": True, **res}
