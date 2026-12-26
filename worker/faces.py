import asyncio
import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import cv2
import httpx
import numpy as np

from .cache import (
    MAX_REFS,
    append_cached_ref_safe,
    cosine_sim,
    is_no_face_cached,
    is_tmdb_checked,
    load_cached_refs,
    mark_no_face,
    mark_tmdb_checked,
    merge_and_save_refs_locked,
    save_refs_locked,
)
from .security import _safe_fetch_image
from .state import CACHE_DIR, UNKNOWN_CACHE_DIR, WorkerState
from .unknowns import UNKNOWN_FACES_ENABLED, record_unknown_face

logger = logging.getLogger("b-ray-worker.faces")

FACE_THRESHOLD = float(os.getenv("FACE_THRESHOLD", "0.32"))
SELF_LEARN_ENABLED = os.getenv("SELF_LEARN_ENABLED", "true").strip().lower() in ("1", "true", "yes", "on")
SELF_LEARN_MIN = float(os.getenv("SELF_LEARN_MIN", "0.58"))
MAX_IMAGE_PIXELS = int(os.getenv("MAX_IMAGE_PIXELS", str(4096 * 4096)))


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


def _detect_faces_with_image_sync(state: WorkerState, img_bytes: bytes) -> Tuple[Optional[np.ndarray], List[Any]]:
    if state.face_app is None or not img_bytes:
        return None, []
    img = _safe_imdecode(img_bytes)
    if img is None:
        return None, []
    with state.face_lock:
        return img, state.face_app.get(img)


def _detect_faces_sync(state: WorkerState, img_bytes: bytes) -> List[Any]:
    _, faces = _detect_faces_with_image_sync(state, img_bytes)
    return faces


def _extract_single_embedding_sync(state: WorkerState, img_bytes: bytes) -> Optional[np.ndarray]:
    faces = _detect_faces_sync(state, img_bytes)
    if not faces:
        return None
    best = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    emb = best.embedding.astype(np.float32)
    return emb if np.isfinite(emb).all() else None


async def fetch_tmdb_refs(
    state: WorkerState,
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
            emb = await asyncio.to_thread(_extract_single_embedding_sync, state, img_bytes)
            if emb is None:
                continue
            sim = cosine_sim(base_emb, emb)
            if 0.45 <= sim < 0.92:
                added.append(emb)
        return added, True
    except Exception:
        return added, False


async def get_cast_embeddings(
    state: WorkerState,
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
    if not pid or not isinstance(img_url, str) or not img_url or state.face_app is None:
        return None

    cached = await asyncio.to_thread(load_cached_refs, pid, CACHE_DIR)
    if cached is not None:
        tmdb_key = f"{pid}:{tmdb_id}"
        if tmdb_api_key and tmdb_id and cached.shape[0] == 1 and not is_tmdb_checked(state, tmdb_key):
            async with sem:
                extra, ok = await fetch_tmdb_refs(state, client, tmdb_id, tmdb_api_key, cached[0])
            mark_tmdb_checked(state, tmdb_key, 86400 if ok else 120)
            if extra:
                return await asyncio.to_thread(merge_and_save_refs_locked, state, pid, cached, extra, CACHE_DIR)
        return cached

    if is_no_face_cached(state, pid):
        return None

    try:
        async with sem:
            img_bytes = await _safe_fetch_image(client, img_url, timeout_sec=8.0)
        if not img_bytes:
            mark_no_face(state, pid, 600)
            return None
        base_emb = await asyncio.to_thread(_extract_single_embedding_sync, state, img_bytes)
        if base_emb is None:
            mark_no_face(state, pid)
            return None
        refs = [base_emb]
        if tmdb_api_key and tmdb_id:
            async with sem:
                extra, ok = await fetch_tmdb_refs(state, client, tmdb_id, tmdb_api_key, base_emb)
            mark_tmdb_checked(state, f"{pid}:{tmdb_id}", 86400 if ok else 120)
            refs.extend(extra)
        merged = await asyncio.to_thread(merge_and_save_refs_locked, state, pid, np.atleast_2d(base_emb), refs[1:], CACHE_DIR)
        return merged
    except Exception:
        mark_no_face(state, pid, 300)
        return None


async def recognize_faces(
    state: WorkerState,
    frame_bytes: Optional[bytes],
    cast: List[Dict[str, Any]],
    tmdb_api_key: Optional[str],
    media_context: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    if state.face_app is None or not frame_bytes or not cast:
        return []

    frame_img, detected = await asyncio.to_thread(_detect_faces_with_image_sync, state, frame_bytes)
    if not detected:
        return []

    sem = asyncio.Semaphore(6)
    async with httpx.AsyncClient() as client:
        tasks = [asyncio.create_task(get_cast_embeddings(state, client, sem, p, tmdb_api_key)) for p in cast]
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
        best_pid_norm = ""
        best_score = float("-inf")
        person_best_scores: Dict[str, float] = {}
        for idx, (p, p_refs) in enumerate(cast_embs):
            matching_refs = [ref for ref in p_refs if ref.shape == f_emb.shape]
            if not matching_refs:
                continue
            score = max(cosine_sim(f_emb, ref) for ref in matching_refs)
            cand_pid = str(p.get("id") or "").strip() or f"__idx_{idx}"
            prev_best = person_best_scores.get(cand_pid)
            if prev_best is None or score > prev_best:
                person_best_scores[cand_pid] = score
            if score > best_score:
                best_score = score
                best_idx = idx
                best_person = p
                best_refs = p_refs
                best_pid_norm = cand_pid
        second_score = max(
            (s for k, s in person_best_scores.items() if k != best_pid_norm),
            default=float("-inf"),
        )

        logger.debug("face_candidate=%s score=%.3f", best_person.get("name") if best_person else None, best_score)
        if best_person and best_score >= FACE_THRESHOLD:
            raw_id = best_person.get("id")
            if raw_id is None:
                continue
            pid = str(raw_id).strip()
            if not pid:
                continue
            margin = (best_score - second_score) if len(person_best_scores) >= 2 and second_score > float("-inf") else 0.0
            if (
                SELF_LEARN_ENABLED
                and best_refs is not None
                and best_refs.shape[0] < MAX_REFS
                and SELF_LEARN_MIN <= best_score < 0.90
                and margin >= 0.05
                and best_refs[0].shape == f_emb.shape
                and cosine_sim(f_emb, best_refs[0]) >= 0.45
            ):
                updated = await asyncio.to_thread(
                    append_cached_ref_safe,
                    state,
                    pid,
                    f_emb,
                    CACHE_DIR,
                    0.90,
                    str(best_person.get("name") or ""),
                    best_score,
                )
                prev_ref_count = int(best_refs.shape[0])
                if updated is not None:
                    cast_embs[best_idx] = (best_person, updated)
                    if updated.shape[0] > prev_ref_count:
                        logger.info("learned new angle for %s (%d/%d)", best_person.get("name"), updated.shape[0], MAX_REFS)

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
        elif UNKNOWN_FACES_ENABLED:
            det_score = float(getattr(f, "det_score", 1.0))
            ctx = media_context or {}
            try:
                await asyncio.to_thread(
                    record_unknown_face,
                    state,
                    frame_img,
                    f.bbox,
                    f_emb,
                    det_score,
                    UNKNOWN_CACHE_DIR,
                    str(ctx.get("item_id") or ""),
                    str(ctx.get("title") or ""),
                    ctx.get("timestamp_sec"),
                    str(best_person.get("id") or "") if best_person else "",
                    str(best_person.get("name") or "") if best_person else "",
                    float(best_score) if (best_person and np.isfinite(best_score)) else None,
                )
            except OSError as exc:
                logger.warning("Failed to record unknown face (disk full/read-only?): %s", exc)

    logger.info(
        "frame=%dB detected=%d cast=%d cast_embs=%d matches=%d",
        len(frame_bytes),
        len(detected),
        len(cast),
        len(cast_embs),
        len(matches),
    )
    return sorted(matches.values(), key=lambda x: x["confidence"], reverse=True)
