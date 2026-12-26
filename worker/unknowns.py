import json
import logging
import os
import re
import secrets
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from .cache import MAX_REFS, _append_learn_event, cosine_sim, load_cached_refs, save_cached_refs
from .security import safe_pid
from .state import CACHE_DIR, UNKNOWN_CACHE_DIR, WorkerState

logger = logging.getLogger("b-ray-worker.unknowns")

UNKNOWN_FACES_ENABLED = os.getenv("UNKNOWN_FACES_ENABLED", "true").strip().lower() in ("1", "true", "yes", "on")
UNKNOWN_CLUSTER_THRESHOLD = float(os.getenv("UNKNOWN_CLUSTER_THRESHOLD", "0.50"))
UNKNOWN_MAX_CLUSTERS = max(10, int(os.getenv("UNKNOWN_MAX_CLUSTERS", "200")))
UNKNOWN_MAX_REFS = max(1, min(10, int(os.getenv("UNKNOWN_MAX_REFS", "5"))))
UNKNOWN_MIN_FACE_PX = max(24, int(os.getenv("UNKNOWN_MIN_FACE_PX", "56")))
UNKNOWN_MIN_DET_SCORE = float(os.getenv("UNKNOWN_MIN_DET_SCORE", "0.65"))

_CLUSTER_ID_RE = re.compile(r"^unk_[a-f0-9]{6,24}$")
ALLOWED_FEEDBACK_REASONS = ("blur", "angle", "lighting", "occluded", "makeup", "extra", "false_positive", "other")
HARD_EXAMPLE_REASONS = ("angle", "lighting", "makeup", "occluded")
SKIP_NPY_REASONS = ("blur",)
IGNORE_ON_DISMISS_REASONS = ("false_positive", "extra")
IGNORED_SIM_THRESHOLD = float(os.getenv("UNKNOWN_IGNORED_SIM", "0.72"))
IGNORED_MAX_REFS = max(50, int(os.getenv("UNKNOWN_IGNORED_MAX", "500")))


def _ignored_path(unknown_dir: Path) -> Path:
    return unknown_dir / "ignored_faces.npy"


def _load_ignored_embs(unknown_dir: Path) -> Optional[np.ndarray]:
    p = _ignored_path(unknown_dir)
    if not p.exists():
        return None
    try:
        arr = np.atleast_2d(np.load(p, allow_pickle=False).astype(np.float32))
        if arr.ndim != 2 or arr.shape[0] <= 0 or not np.isfinite(arr).all():
            return None
        return arr
    except Exception:
        return None


def _is_ignored_face(unknown_dir: Path, emb: np.ndarray) -> bool:
    ignored = _load_ignored_embs(unknown_dir)
    if ignored is None:
        return False
    return any(cosine_sim(emb, r) >= IGNORED_SIM_THRESHOLD for r in ignored if r.shape == emb.shape)


def _add_ignored_embs(unknown_dir: Path, embs: np.ndarray) -> int:
    if embs is None or embs.size == 0:
        return 0
    arr = np.atleast_2d(embs.astype(np.float32))
    if arr.ndim != 2 or arr.shape[0] <= 0 or not np.isfinite(arr).all():
        return 0
    existing = _load_ignored_embs(unknown_dir)
    if existing is not None:
        if existing.shape[1] != arr.shape[1]:
            logger.warning(
                "Ignoring dimension mismatch for ignored_faces.npy (existing=%d, new=%d); preserving existing blocklist",
                existing.shape[1],
                arr.shape[1],
            )
            return int(existing.shape[0])
        merged = np.vstack([existing, arr])
    else:
        merged = arr
    if merged.shape[0] > IGNORED_MAX_REFS:
        merged = merged[-IGNORED_MAX_REFS:]
    unknown_dir.mkdir(parents=True, exist_ok=True)
    _save_npy_atomic(_ignored_path(unknown_dir), merged)
    return int(merged.shape[0])
_MAX_APPEARANCES = 5


def _normalize_reason(reason: Optional[str]) -> str:
    r = (reason or "").strip().lower()
    return r if r in ALLOWED_FEEDBACK_REASONS else ""


def _feedback_path(unknown_dir: Path) -> Path:
    return unknown_dir / "feedback.jsonl"


def record_unknown_feedback(
    state: WorkerState,
    cluster_id: str,
    action: str,
    reason: str = "",
    person_id: str = "",
    person_name: str = "",
    item_id: str = "",
    title: str = "",
    timestamp_sec: Optional[int] = None,
    unknown_dir: Path = UNKNOWN_CACHE_DIR,
) -> bool:
    norm_reason = _normalize_reason(reason)
    if not norm_reason:
        return False
    entry = {
        "ts": int(time.time()),
        "cluster_id": cluster_id,
        "action": action,
        "reason": norm_reason,
        "person_id": (person_id or "").strip()[:128] or None,
        "person_name": (person_name or "").strip()[:120] or None,
        "item_id": (item_id or "").strip()[:64] or None,
        "title": (title or "").strip()[:160] or None,
        "timestamp_sec": int(timestamp_sec) if timestamp_sec is not None and timestamp_sec >= 0 else None,
    }
    try:
        unknown_dir.mkdir(parents=True, exist_ok=True)
        target = _feedback_path(unknown_dir)
        lines: List[str] = []
        if target.exists():
            lines = [ln for ln in target.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
        lines.append(json.dumps(entry, separators=(",", ":")))
        if len(lines) > 500:
            lines = lines[-500:]
        fd, tmp_name = tempfile.mkstemp(prefix=".feedback_", suffix=".jsonl", dir=str(unknown_dir))
        os.close(fd)
        try:
            with open(tmp_name, "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
            os.replace(tmp_name, target)
        finally:
            if os.path.exists(tmp_name):
                os.remove(tmp_name)
        return True
    except (OSError, UnicodeDecodeError) as exc:
        logger.warning("Failed to record unknown feedback: %s", exc)
        return False


def get_unknown_feedback_summary(unknown_dir: Path = UNKNOWN_CACHE_DIR, limit: int = 50) -> Dict[str, Any]:
    p = _feedback_path(unknown_dir)
    if not p.exists():
        return {"total": 0, "by_reason": {}, "recent": []}
    by_reason: Dict[str, int] = {}
    recent: List[Dict[str, Any]] = []
    total = 0
    try:
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    except (OSError, UnicodeDecodeError):
        return {"total": 0, "by_reason": {}, "recent": []}
    for ln in lines:
        ln = ln.strip()
        if not ln:
            continue
        try:
            obj = json.loads(ln)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        total += 1
        r = str(obj.get("reason") or "other")
        by_reason[r] = by_reason.get(r, 0) + 1
        recent.append(obj)
    recent = recent[-max(1, min(200, int(limit))):]
    recent.reverse()
    return {"total": total, "by_reason": by_reason, "recent": recent}


def _merge_appearance(meta: Dict[str, Any], item_id: str, title: str, timestamp_sec: Optional[int]) -> None:
    if not item_id and not title:
        return
    clean_id = (item_id or "").strip()[:64]
    clean_title = (title or "").strip()[:160]
    clean_ts = int(timestamp_sec) if timestamp_sec is not None and timestamp_sec >= 0 else None
    apps = meta.get("appearances")
    if not isinstance(apps, list):
        apps = []
    key = (clean_id, clean_ts)
    if not any((a.get("item_id", ""), a.get("timestamp_sec")) == key for a in apps if isinstance(a, dict)):
        apps.append({"item_id": clean_id, "title": clean_title, "timestamp_sec": clean_ts})
        meta["appearances"] = apps[-_MAX_APPEARANCES:]


def is_valid_cluster_id(cluster_id: str) -> bool:
    return bool(_CLUSTER_ID_RE.match((cluster_id or "").strip()))


def _index_path(unknown_dir: Path) -> Path:
    return unknown_dir / "index.json"


def _load_index(unknown_dir: Path) -> Dict[str, Dict[str, Any]]:
    p = _index_path(unknown_dir)
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return {}
        return {k: v for k, v in data.items() if isinstance(k, str) and isinstance(v, dict)}
    except Exception:
        return {}


def _save_index(unknown_dir: Path, idx: Dict[str, Dict[str, Any]]) -> None:
    unknown_dir.mkdir(parents=True, exist_ok=True)
    target = _index_path(unknown_dir)
    fd, tmp_name = tempfile.mkstemp(prefix=".index_", suffix=".json", dir=str(unknown_dir))
    os.close(fd)
    try:
        with open(tmp_name, "w", encoding="utf-8") as f:
            json.dump(idx, f, separators=(",", ":"))
        os.replace(tmp_name, target)
    finally:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)


def _crop_face_jpeg(img: Optional[np.ndarray], bbox: Any, max_side: int = 160) -> Optional[bytes]:
    if img is None or bbox is None or len(bbox) < 4:
        return None
    try:
        h, w = img.shape[:2]
        x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
        bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
        pad_x, pad_y = bw * 0.28, bh * 0.28
        cx1 = max(0, int(round(x1 - pad_x)))
        cy1 = max(0, int(round(y1 - pad_y)))
        cx2 = min(w, int(round(x2 + pad_x)))
        cy2 = min(h, int(round(y2 + pad_y)))
        if cx2 <= cx1 or cy2 <= cy1:
            return None
        crop = img[cy1:cy2, cx1:cx2]
        ch, cw = crop.shape[:2]
        scale = min(1.0, float(max_side) / float(max(ch, cw)))
        if scale < 1.0:
            crop = cv2.resize(crop, (max(1, int(cw * scale)), max(1, int(ch * scale))), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        return buf.tobytes() if ok else None
    except Exception:
        return None


def _save_bytes_atomic(target: Path, data: bytes) -> None:
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.stem}_", suffix=target.suffix, dir=str(target.parent))
    os.close(fd)
    try:
        with open(tmp_name, "wb") as f:
            f.write(data)
        os.replace(tmp_name, target)
    finally:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)


def _save_npy_atomic(target: Path, arr: np.ndarray) -> None:
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.stem}_", suffix=".npy", dir=str(target.parent))
    os.close(fd)
    try:
        with open(tmp_name, "wb") as f:
            np.save(f, np.atleast_2d(arr.astype(np.float32)))
        os.replace(tmp_name, target)
    finally:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)


def record_unknown_face(
    state: WorkerState,
    img: Optional[np.ndarray],
    bbox: Any,
    emb: np.ndarray,
    det_score: float = 1.0,
    unknown_dir: Path = UNKNOWN_CACHE_DIR,
    item_id: str = "",
    title: str = "",
    timestamp_sec: Optional[int] = None,
    closest_id: str = "",
    closest_name: str = "",
    closest_score: Optional[float] = None,
) -> Optional[str]:
    """Record an unmatched face embedding and cluster it into the Unknown Faces pool."""
    if not UNKNOWN_FACES_ENABLED or emb is None or emb.ndim != 1 or not np.isfinite(emb).all():
        return None
    if not np.isfinite(det_score) or det_score < UNKNOWN_MIN_DET_SCORE:
        return None
    bw = float(bbox[2] - bbox[0]) if bbox is not None and len(bbox) >= 4 else 0.0
    bh = float(bbox[3] - bbox[1]) if bbox is not None and len(bbox) >= 4 else 0.0
    if not np.isfinite(bw) or not np.isfinite(bh) or bw < UNKNOWN_MIN_FACE_PX or bh < UNKNOWN_MIN_FACE_PX:
        return None

    quality = float(bw * bh * max(0.1, det_score))
    now_ts = int(time.time())
    emb_f32 = emb.astype(np.float32)

    with state.unknown_lock:
        if _is_ignored_face(unknown_dir, emb_f32):
            return None
        unknown_dir.mkdir(parents=True, exist_ok=True)
        index = _load_index(unknown_dir)

        best_cid: Optional[str] = None
        best_sim = -1.0
        best_refs: Optional[np.ndarray] = None

        for cid, meta in index.items():
            if meta.get("assigned_to"):
                continue
            cache_key = f"{unknown_dir}:{cid}"
            refs = state.unknown_embs_cache.get(cache_key)
            if refs is None:
                npy_path = unknown_dir / f"{cid}.npy"
                if not npy_path.exists():
                    continue
                try:
                    refs = np.atleast_2d(np.load(npy_path, allow_pickle=False).astype(np.float32))
                except Exception:
                    continue
                if not np.isfinite(refs).all():
                    continue
                state.unknown_embs_cache[cache_key] = refs
            if refs.ndim != 2 or refs.shape[0] <= 0 or refs.shape[1] != emb_f32.shape[0] or not np.isfinite(refs).all():
                continue
            sim = max(cosine_sim(emb_f32, r) for r in refs)
            if sim > best_sim:
                best_sim = sim
                best_cid = cid
                best_refs = refs

        if best_cid is not None and best_sim >= UNKNOWN_CLUSTER_THRESHOLD and best_refs is not None:
            meta = index[best_cid]
            meta["count"] = int(meta.get("count", 1)) + 1
            meta["last_seen"] = now_ts
            # Append new angle if distinct enough and below cap
            if best_refs.shape[0] < UNKNOWN_MAX_REFS and best_sim < 0.90:
                updated = np.vstack([best_refs, emb_f32])[:UNKNOWN_MAX_REFS]
                _save_npy_atomic(unknown_dir / f"{best_cid}.npy", updated)
                state.unknown_embs_cache[f"{unknown_dir}:{best_cid}"] = updated
            clean_id = (item_id or "").strip()[:64]
            clean_title = (title or "").strip()[:160]
            clean_ts = int(timestamp_sec) if timestamp_sec is not None and timestamp_sec >= 0 else None
            _merge_appearance(meta, clean_id, clean_title, clean_ts)
            if closest_name and closest_score is not None and np.isfinite(closest_score):
                prev_score = meta.get("closest_score")
                if prev_score is None or float(closest_score) > float(prev_score):
                    meta["closest_id"] = (closest_id or "").strip()[:128] or None
                    meta["closest_name"] = closest_name.strip()[:120]
                    meta["closest_score"] = round(float(closest_score), 3)
            # Refresh thumbnail if new crop has better quality
            if quality > float(meta.get("best_quality", 0.0)):
                jpg = _crop_face_jpeg(img, bbox)
                if jpg:
                    _save_bytes_atomic(unknown_dir / f"{best_cid}.jpg", jpg)
                    meta["best_quality"] = round(quality, 1)
                    meta["has_image"] = True
                    if clean_id:
                        meta["item_id"] = clean_id
                    if clean_title:
                        meta["title"] = clean_title
                    if clean_ts is not None:
                        meta["timestamp_sec"] = clean_ts
            elif not meta.get("item_id") and clean_id:
                meta["item_id"] = clean_id
                if clean_title:
                    meta["title"] = clean_title
                if clean_ts is not None:
                    meta["timestamp_sec"] = clean_ts
            _save_index(unknown_dir, index)
            return best_cid

        # Create a new cluster if below bounded cap
        active_count = sum(1 for m in index.values() if not m.get("assigned_to"))
        if active_count >= UNKNOWN_MAX_CLUSTERS:
            return None

        cid = f"unk_{secrets.token_hex(6)}"
        new_arr = np.atleast_2d(emb_f32)
        jpg = _crop_face_jpeg(img, bbox)
        has_img = False
        clean_id = (item_id or "").strip()[:64]
        clean_title = (title or "").strip()[:160]
        clean_ts = int(timestamp_sec) if timestamp_sec is not None and timestamp_sec >= 0 else None
        npy_file = unknown_dir / f"{cid}.npy"
        jpg_file = unknown_dir / f"{cid}.jpg"
        try:
            _save_npy_atomic(npy_file, new_arr)
            if jpg:
                _save_bytes_atomic(jpg_file, jpg)
                has_img = True
            index[cid] = {
                "id": cid,
                "count": 1,
                "first_seen": now_ts,
                "last_seen": now_ts,
                "best_quality": round(quality, 1),
                "has_image": has_img,
                "item_id": clean_id or None,
                "title": clean_title or None,
                "timestamp_sec": clean_ts,
                "appearances": [{"item_id": clean_id, "title": clean_title, "timestamp_sec": clean_ts}] if (clean_id or clean_title) else [],
                "assigned_to": None,
                "closest_id": ((closest_id or "").strip()[:128] or None) if closest_name else None,
                "closest_name": (closest_name.strip()[:120] if closest_name else None),
                "closest_score": (round(float(closest_score), 3) if (closest_name and closest_score is not None and np.isfinite(closest_score)) else None),
                "assigned_name": None,
            }
            _save_index(unknown_dir, index)
        except Exception:
            index.pop(cid, None)
            state.unknown_embs_cache.pop(f"{unknown_dir}:{cid}", None)
            for fp in (npy_file, jpg_file):
                try:
                    if fp.exists():
                        fp.unlink()
                except OSError:
                    pass
            raise
        state.unknown_embs_cache[f"{unknown_dir}:{cid}"] = new_arr
        return cid


def list_unknown_clusters(
    state: WorkerState,
    unknown_dir: Path = UNKNOWN_CACHE_DIR,
    include_assigned: bool = False,
) -> List[Dict[str, Any]]:
    with state.unknown_lock:
        index = _load_index(unknown_dir)
    out = [
        dict(meta)
        for meta in index.values()
        if include_assigned or not meta.get("assigned_to")
    ]
    out.sort(key=lambda m: (int(m.get("count", 0)), int(m.get("last_seen", 0))), reverse=True)
    return out


def get_unknown_thumbnail_path(cluster_id: str, unknown_dir: Path = UNKNOWN_CACHE_DIR) -> Optional[Path]:
    if not is_valid_cluster_id(cluster_id):
        return None
    p = (unknown_dir / f"{cluster_id}.jpg").resolve()
    try:
        p.relative_to(unknown_dir.resolve())
    except ValueError:
        return None
    return p if p.exists() else None


def assign_unknown_cluster(
    state: WorkerState,
    cluster_id: str,
    target_pid: str,
    target_name: str = "",
    unknown_dir: Path = UNKNOWN_CACHE_DIR,
    cache_dir: Path = CACHE_DIR,
    reason: str = "",
) -> Optional[Dict[str, Any]]:
    """Assign an unknown face cluster to a known actor, enriching their .npy cache."""
    pid = (target_pid or "").strip()
    if not is_valid_cluster_id(cluster_id) or not pid or len(pid) > 128:
        return None
    with state.unknown_lock:
        index = _load_index(unknown_dir)
        meta = index.get(cluster_id)
        if not meta or meta.get("assigned_to"):
            return None
        npy_path = unknown_dir / f"{cluster_id}.npy"
        if not npy_path.exists():
            return None
        norm_reason = _normalize_reason(reason)
        try:
            cluster_refs = np.atleast_2d(np.load(npy_path, allow_pickle=False).astype(np.float32))
        except Exception:
            return None
        if cluster_refs.ndim != 2 or cluster_refs.shape[0] <= 0 or not np.isfinite(cluster_refs).all():
            return None
        # Persist index update BEFORE mutating actor .npy / learn_history so disk errors don't split-brain
        prev_meta = dict(meta)
        meta["assigned_to"] = pid
        meta["assigned_name"] = (target_name or "").strip()[:120] or None
        meta["assigned_at"] = int(time.time())
        meta["has_image"] = False
        try:
            _save_index(unknown_dir, index)
        except OSError as exc:
            index[cluster_id] = prev_meta
            logger.warning("Aborting unknown face assign for %s: failed to save index: %s", cluster_id, exc)
            return None
        saved_to_npy = True
        memory_action = "saved"
        prev_count = 0
        with state.ref_write_lock:
            raw_existing = load_cached_refs(pid, cache_dir)
            if raw_existing is not None and raw_existing.shape[1] != cluster_refs.shape[1]:
                existing = raw_existing
                saved_to_npy = False
                merged = raw_existing
                memory_action = "skipped_dim_mismatch"
                logger.warning(
                    "Skipping .npy append for %s -> %s: dimension mismatch (existing=%d, cluster=%d)",
                    cluster_id, pid, raw_existing.shape[1], cluster_refs.shape[1],
                )
            else:
                existing = raw_existing
                prev_count = int(existing.shape[0]) if existing is not None else 0
                if norm_reason in SKIP_NPY_REASONS:
                    saved_to_npy = False
                    memory_action = "skipped_blur"
                    merged = existing if existing is not None else np.empty((0, cluster_refs.shape[1]), dtype=np.float32)
                elif existing is None:
                    merged = cluster_refs[:MAX_REFS]
                    saved_to_npy = save_cached_refs(pid, merged, cache_dir)
                    memory_action = "hard_example_saved" if norm_reason in HARD_EXAMPLE_REASONS else "saved"
                else:
                    if norm_reason in HARD_EXAMPLE_REASONS:
                        # Force-include hard angle/lighting/makeup examples in actor memory (up to MAX_REFS)
                        if MAX_REFS <= 1:
                            saved_to_npy = False
                            merged = existing
                            memory_action = "skipped_full"
                        else:
                            combined = np.vstack([existing, cluster_refs])
                            if combined.shape[0] > MAX_REFS:
                                # Keep base ref [0] + most recent hard examples
                                combined = np.vstack([combined[:1], combined[-(MAX_REFS - 1):]])
                            saved_to_npy = save_cached_refs(pid, combined, cache_dir)
                            merged = combined if saved_to_npy else existing
                            memory_action = "hard_example_saved"
                    elif existing.shape[0] >= MAX_REFS:
                        saved_to_npy = False
                        merged = existing
                        memory_action = "skipped_full"
                    else:
                        combined = np.vstack([existing, cluster_refs])[:MAX_REFS]
                        saved_to_npy = save_cached_refs(pid, combined, cache_dir)
                        merged = combined if saved_to_npy else existing
                        memory_action = "saved"
            if saved_to_npy:
                _append_learn_event(
                    cache_dir,
                    {
                        "ts": int(time.time()),
                        "person_id": pid,
                        "person_name": (target_name or "").strip()[:120] or None,
                        "prev_count": prev_count,
                        "new_count": int(merged.shape[0]),
                        "source": "assign_unknown",
                        "reason": norm_reason or None,
                    },
                )
        if norm_reason not in SKIP_NPY_REASONS and memory_action not in ("skipped_full", "skipped_dim_mismatch") and not saved_to_npy:
            index[cluster_id] = prev_meta
            try:
                _save_index(unknown_dir, index)
            except OSError:
                pass
            logger.warning("Aborting unknown face assign for %s -> %s: failed to save .npy", cluster_id, pid)
            return None
        state.unknown_embs_cache.pop(f"{unknown_dir}:{cluster_id}", None)
        for ext in (".npy", ".jpg"):
            fp = unknown_dir / f"{cluster_id}{ext}"
            if fp.exists():
                try:
                    fp.unlink()
                except OSError:
                    pass
        fb_saved = record_unknown_feedback(
            state,
            cluster_id,
            "assign",
            reason=reason,
            person_id=pid,
            person_name=meta["assigned_name"] or "",
            item_id=str(meta.get("item_id") or ""),
            title=str(meta.get("title") or ""),
            timestamp_sec=meta.get("timestamp_sec"),
            unknown_dir=unknown_dir,
        )
        return {
            "cluster_id": cluster_id,
            "person_id": pid,
            "person_name": meta["assigned_name"],
            "total_refs": int(merged.shape[0]),
            "max_refs": MAX_REFS,
            "feedback_recorded": fb_saved,
            "saved_to_npy": saved_to_npy,
            "memory_action": memory_action,
        }


def delete_unknown_cluster(
    state: WorkerState,
    cluster_id: str,
    unknown_dir: Path = UNKNOWN_CACHE_DIR,
    reason: str = "",
) -> bool:
    if not is_valid_cluster_id(cluster_id):
        return False
    with state.unknown_lock:
        index = _load_index(unknown_dir)
        meta = index.get(cluster_id)
        if meta is None:
            return False
        index.pop(cluster_id, None)
        try:
            _save_index(unknown_dir, index)
        except OSError as exc:
            logger.warning("Failed to save index while deleting %s: %s", cluster_id, exc)
            return False
        state.unknown_embs_cache.pop(f"{unknown_dir}:{cluster_id}", None)
        norm_reason = _normalize_reason(reason)
        if norm_reason in IGNORE_ON_DISMISS_REASONS:
            npy_fp = unknown_dir / f"{cluster_id}.npy"
            if npy_fp.exists():
                try:
                    arr = np.atleast_2d(np.load(npy_fp, allow_pickle=False).astype(np.float32))
                    if np.isfinite(arr).all():
                        _add_ignored_embs(unknown_dir, arr)
                except Exception as exc:
                    logger.debug("Failed to add %s to ignored_faces.npy: %s", cluster_id, exc)
        record_unknown_feedback(
            state,
            cluster_id,
            "dismiss",
            reason=reason,
            item_id=str(meta.get("item_id") or ""),
            title=str(meta.get("title") or ""),
            timestamp_sec=meta.get("timestamp_sec"),
            unknown_dir=unknown_dir,
        )
        for ext in (".npy", ".jpg"):
            fp = unknown_dir / f"{cluster_id}{ext}"
            if fp.exists():
                try:
                    fp.unlink()
                except OSError:
                    pass
        return True
