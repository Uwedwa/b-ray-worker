import asyncio
import logging
import os
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import httpx
import numpy as np

from .cache import (
    MAX_REFS,
    append_cached_ref_safe,
    is_no_face_cached,
    load_cached_refs,
    mark_no_face,
    merge_and_save_refs_locked,
    save_refs_locked,
)
from .faces import SELF_LEARN_ENABLED, _safe_imdecode
from .security import _safe_fetch_image
from .state import ANIME_CACHE_DIR, WorkerState

logger = logging.getLogger("b-ray-worker.anime")

CCIP_THRESHOLD = float(os.getenv("CCIP_THRESHOLD", "0.21"))
CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def _neutralize_lighting(bgr_img: np.ndarray) -> np.ndarray:
    if bgr_img is None or bgr_img.size == 0 or bgr_img.ndim != 3 or bgr_img.shape[2] != 3:
        return bgr_img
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


def _extract_ccip_feat_sync(state: WorkerState, bgr_img: np.ndarray) -> Optional[np.ndarray]:
    if state.ccip_feat_session is None or bgr_img is None or bgr_img.size == 0:
        return None
    norm_bgr = _neutralize_lighting(bgr_img)
    rgb = cv2.cvtColor(norm_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (384, 384), interpolation=cv2.INTER_CUBIC)
    arr = (resized.astype(np.float32) / 255.0 - CLIP_MEAN) / CLIP_STD
    chw = np.transpose(arr, (2, 0, 1))[None, ...].astype(np.float32)
    with state.anime_lock:
        out = state.ccip_feat_session.run(["output"], {"input": chw})[0][0]
    return out.astype(np.float32)


def _ccip_distances_sync(state: WorkerState, query_feat: np.ndarray, ref_feats: np.ndarray) -> np.ndarray:
    refs = np.atleast_2d(ref_feats).astype(np.float32)
    if state.ccip_metrics_session is None or refs.shape[0] == 0 or refs.ndim != 2 or refs.shape[1] != query_feat.shape[0]:
        return np.ones((refs.shape[0],), dtype=np.float32)
    batch = np.vstack([query_feat[None, :], refs]).astype(np.float32)
    with state.anime_lock:
        mat = state.ccip_metrics_session.run(["output"], {"input": batch})[0]
    return mat[0, 1:]


def _detect_anime_faces_yolov8(state: WorkerState, img: np.ndarray) -> List[Tuple[int, int, int, int]]:
    if state.anime_det_session is None:
        return []
    ih, iw = img.shape[:2]
    in_meta = state.anime_det_session.get_inputs()[0]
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
    with state.anime_lock:
        out = state.anime_det_session.run(None, {in_meta.name: inp})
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


def _detect_anime_faces_sync(state: WorkerState, img_bytes: bytes) -> List[Tuple[List[float], np.ndarray]]:
    if (state.anime_det_session is None and state.anime_cascade is None) or state.ccip_feat_session is None or not img_bytes:
        return []
    img = _safe_imdecode(img_bytes)
    if img is None:
        return []
    ih, iw = img.shape[:2]

    boxes: List[Tuple[int, int, int, int]] = []
    det_stage = "yolov8n_anime"
    if state.anime_det_session is not None:
        boxes = _detect_anime_faces_yolov8(state, img)
    elif state.anime_cascade is not None:
        scale = 1.0
        det_img = img
        if iw > 640:
            scale = iw / 640.0
            det_img = cv2.resize(img, (640, max(1, int(ih / scale))), interpolation=cv2.INTER_AREA)

        gray = cv2.cvtColor(det_img, cv2.COLOR_BGR2GRAY)
        eq_gray = cv2.equalizeHist(gray)
        with state.anime_lock:
            det_stage = "eq_1.05_2"
            faces = state.anime_cascade.detectMultiScale(eq_gray, scaleFactor=1.05, minNeighbors=2, minSize=(20, 20))
            if len(faces) == 0:
                det_stage = "gray_1.05_2"
                faces = state.anime_cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=2, minSize=(20, 20))
            if len(faces) == 0:
                det_stage = "eq_1.03_1"
                faces = state.anime_cascade.detectMultiScale(eq_gray, scaleFactor=1.03, minNeighbors=1, minSize=(24, 24))
            if len(faces) == 0:
                det_stage = "gray_1.03_1"
                faces = state.anime_cascade.detectMultiScale(gray, scaleFactor=1.03, minNeighbors=1, minSize=(24, 24))

        for (x, y, w, h) in faces:
            boxes.append((int(x * scale), int(y * scale), int(w * scale), int(h * scale)))

    if not boxes and state.anime_det_session is None and state.face_app is not None:
        det_stage = "insightface_fallback"
        with state.face_lock:
            real_faces = state.face_app.get(img)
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
        emb = _extract_ccip_feat_sync(state, crop)
        if emb is not None and np.isfinite(emb).all():
            results.append(([float(x), float(y), float(x + w), float(y + h)], emb))
    logger.debug("det img=%dx%d stage=%s raw_boxes=%d cropped=%d crops=%s", iw, ih, det_stage, len(boxes), len(results), crop_info)
    return results


def _extract_anime_portrait_embedding_sync(state: WorkerState, img_bytes: bytes) -> Optional[np.ndarray]:
    if state.ccip_feat_session is None or not img_bytes:
        return None
    img = _safe_imdecode(img_bytes)
    if img is None:
        return None
    return _extract_ccip_feat_sync(state, img)


async def get_anime_cast_embeddings(
    state: WorkerState,
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    person: Dict[str, Any],
) -> Optional[np.ndarray]:
    raw_id = person.get("id")
    pid = str(raw_id).strip() if raw_id is not None else ""
    img_url = person.get("image_url")
    if not pid or not isinstance(img_url, str) or not img_url or state.ccip_feat_session is None:
        return None

    cached = await asyncio.to_thread(load_cached_refs, pid, ANIME_CACHE_DIR)
    if cached is not None:
        return cached

    cache_key = f"anime:{pid}"
    if is_no_face_cached(state, cache_key):
        return None

    try:
        async with sem:
            img_bytes = await _safe_fetch_image(client, img_url, timeout_sec=8.0)
        if not img_bytes:
            mark_no_face(state, cache_key, 600)
            return None
        base_emb = await asyncio.to_thread(_extract_anime_portrait_embedding_sync, state, img_bytes)
        if base_emb is None or not np.isfinite(base_emb).all():
            mark_no_face(state, cache_key)
            return None
        merged = np.vstack([base_emb])
        merged = await asyncio.to_thread(merge_and_save_refs_locked, state, pid, merged, [], ANIME_CACHE_DIR)
        return merged
    except Exception:
        mark_no_face(state, cache_key, 300)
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
    state: Optional[WorkerState] = None,
    distance_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
    append_ref_fn: Optional[Callable[[str, np.ndarray], Optional[np.ndarray]]] = None,
    threshold: Optional[float] = None,
    max_refs: Optional[int] = None,
) -> Dict[str, Dict[str, Any]]:
    eff_threshold = CCIP_THRESHOLD if threshold is None else threshold
    eff_max_refs = MAX_REFS if max_refs is None else max_refs
    if distance_fn is None:
        if state is None:
            raise ValueError("Either state or distance_fn must be provided")
        distance_fn = lambda q, refs: _ccip_distances_sync(state, q, refs)
    if append_ref_fn is None and state is not None:
        append_ref_fn = lambda pid, emb: append_cached_ref_safe(state, pid, emb, ANIME_CACHE_DIR)

    matches: Dict[str, Dict[str, Any]] = {}
    for face_idx, (bbox, f_emb) in enumerate(detected):
        scored: List[Tuple[float, float, int, np.ndarray]] = []
        for idx, (p, p_refs) in enumerate(cast_embs):
            dists = distance_fn(f_emb, p_refs)
            if dists.size == 0 or not np.isfinite(dists).all():
                continue
            raw_dist = float(np.min(dists))
            adj_dist = max(0.0, raw_dist - 0.03) if _matches_speaker_hint(p, hints_lower) else raw_dist
            scored.append((adj_dist, raw_dist, idx, dists))

        if not scored:
            continue

        scored.sort(key=lambda item: (item[0], item[1]))
        best_adj, best_raw, best_idx, best_dists = scored[0]
        best_person, best_refs = cast_embs[best_idx]

        # Compute ambiguity margin strictly from raw CCIP distances across distinct person_ids
        best_pid_norm = str(best_person.get("id") or "").strip() or f"__idx_{best_idx}"
        other_raw = [
            item[1] for item in scored
            if (str(cast_embs[item[2]][0].get("id") or "").strip() or f"__idx_{item[2]}") != best_pid_norm
        ]
        raw_second = min(other_raw) if other_raw else 999.0
        raw_margin = raw_second - best_raw

        if logger.isEnabledFor(logging.DEBUG):
            top5 = ", ".join(
                f"{str(cast_embs[i][0].get('character') or cast_embs[i][0].get('name') or cast_embs[i][0].get('id'))}:{ad:.3f}(raw={rd:.3f})"
                for ad, rd, i, _ in scored[:5]
            )
            logger.debug("face#%d top5=[%s]", face_idx, top5)

        if best_adj <= eff_threshold and (best_raw <= 0.10 or raw_margin >= 0.025):
            raw_id = best_person.get("id")
            pid = str(raw_id).strip() if raw_id is not None else ""
            if not pid:
                continue
            conf = round(max(0.0, min(1.0, 1.0 - best_raw)), 3)
            if (
                SELF_LEARN_ENABLED
                and append_ref_fn is not None
                and bool(other_raw)
                and best_refs is not None
                and best_refs.shape[0] < eff_max_refs
                and 0.06 <= best_raw <= 0.16
                and raw_margin >= 0.05
            ):
                base_dist = float(best_dists[0])
                nearest_dist = best_raw
                if base_dist <= 0.16 and nearest_dist > 0.06:
                    prev_ref_count = int(best_refs.shape[0])
                    updated = append_ref_fn(pid, f_emb)
                    if updated is not None:
                        cast_embs[best_idx] = (best_person, updated)
                        if updated.shape[0] > prev_ref_count:
                            logger.info("self-learned %s refs=%d dist=%.3f margin=%.3f", pid, updated.shape[0], best_raw, raw_margin)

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
    state: WorkerState,
    frame_bytes: Optional[bytes],
    cast: List[Dict[str, Any]],
    speaker_hints: List[str],
) -> List[Dict[str, Any]]:
    if not cast:
        return []

    hints_lower = [h.strip().lower() for h in speaker_hints if isinstance(h, str) and h.strip()]
    matches: Dict[str, Dict[str, Any]] = {}
    detected: List[Tuple[List[float], np.ndarray]] = []

    if (
        frame_bytes
        and state.ccip_feat_session is not None
        and state.ccip_metrics_session is not None
        and (state.anime_det_session is not None or state.anime_cascade is not None)
    ):
        detected = await asyncio.to_thread(_detect_anime_faces_sync, state, frame_bytes)
        if detected:
            sem = asyncio.Semaphore(6)
            async with httpx.AsyncClient() as client:
                tasks = [asyncio.create_task(get_anime_cast_embeddings(state, client, sem, p)) for p in cast]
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
            logger.info("cast_embs=%d/%d threshold=%.3f", len(cast_embs), len(cast), CCIP_THRESHOLD)
            if cast_embs:
                matches = await asyncio.to_thread(_score_anime_faces_sync, detected, cast_embs, hints_lower, state)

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

    logger.info(
        "frame=%dB detected=%d cast=%d matches=%d",
        len(frame_bytes) if frame_bytes else 0,
        len(detected),
        len(cast),
        len(matches),
    )
    return sorted(matches.values(), key=lambda x: x["confidence"], reverse=True)
