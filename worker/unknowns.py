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

from .cache import MAX_REFS, cosine_sim, load_cached_refs, merge_and_save_refs_locked, save_refs_locked
from .state import CACHE_DIR, UNKNOWN_CACHE_DIR, WorkerState

logger = logging.getLogger("b-ray-worker.unknowns")

UNKNOWN_FACES_ENABLED = os.getenv("UNKNOWN_FACES_ENABLED", "true").strip().lower() in ("1", "true", "yes", "on")
UNKNOWN_CLUSTER_THRESHOLD = float(os.getenv("UNKNOWN_CLUSTER_THRESHOLD", "0.50"))
UNKNOWN_MAX_CLUSTERS = max(10, int(os.getenv("UNKNOWN_MAX_CLUSTERS", "200")))
UNKNOWN_MAX_REFS = max(1, min(10, int(os.getenv("UNKNOWN_MAX_REFS", "5"))))
UNKNOWN_MIN_FACE_PX = max(24, int(os.getenv("UNKNOWN_MIN_FACE_PX", "56")))
UNKNOWN_MIN_DET_SCORE = float(os.getenv("UNKNOWN_MIN_DET_SCORE", "0.65"))

_CLUSTER_ID_RE = re.compile(r"^unk_[a-f0-9]{6,24}$")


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
        return data if isinstance(data, dict) else {}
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
) -> Optional[str]:
    """Record an unmatched face embedding and cluster it into the Unknown Faces pool."""
    if not UNKNOWN_FACES_ENABLED or emb is None or emb.ndim != 1 or not np.isfinite(emb).all():
        return None
    if det_score < UNKNOWN_MIN_DET_SCORE:
        return None
    bw = float(bbox[2] - bbox[0]) if bbox is not None and len(bbox) >= 4 else 0.0
    bh = float(bbox[3] - bbox[1]) if bbox is not None and len(bbox) >= 4 else 0.0
    if bw < UNKNOWN_MIN_FACE_PX or bh < UNKNOWN_MIN_FACE_PX:
        return None

    quality = float(bw * bh * max(0.1, det_score))
    now_ts = int(time.time())
    emb_f32 = emb.astype(np.float32)

    with state.unknown_lock:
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
            # Refresh thumbnail if new crop has better quality
            if quality > float(meta.get("best_quality", 0.0)):
                jpg = _crop_face_jpeg(img, bbox)
                if jpg:
                    _save_bytes_atomic(unknown_dir / f"{best_cid}.jpg", jpg)
                    meta["best_quality"] = round(quality, 1)
                    meta["has_image"] = True
            _save_index(unknown_dir, index)
            return best_cid

        # Create a new cluster if below bounded cap
        active_count = sum(1 for m in index.values() if not m.get("assigned_to"))
        if active_count >= UNKNOWN_MAX_CLUSTERS:
            return None

        cid = f"unk_{secrets.token_hex(6)}"
        new_arr = np.atleast_2d(emb_f32)
        _save_npy_atomic(unknown_dir / f"{cid}.npy", new_arr)
        state.unknown_embs_cache[f"{unknown_dir}:{cid}"] = new_arr
        jpg = _crop_face_jpeg(img, bbox)
        has_img = False
        if jpg:
            _save_bytes_atomic(unknown_dir / f"{cid}.jpg", jpg)
            has_img = True
        index[cid] = {
            "id": cid,
            "count": 1,
            "first_seen": now_ts,
            "last_seen": now_ts,
            "best_quality": round(quality, 1),
            "has_image": has_img,
            "assigned_to": None,
            "assigned_name": None,
        }
        _save_index(unknown_dir, index)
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
) -> Optional[Dict[str, Any]]:
    """Assign an unknown face cluster to a known actor, enriching their .npy cache."""
    pid = (target_pid or "").strip()
    if not is_valid_cluster_id(cluster_id) or not pid:
        return None
    with state.unknown_lock:
        index = _load_index(unknown_dir)
        meta = index.get(cluster_id)
        if not meta:
            return None
        npy_path = unknown_dir / f"{cluster_id}.npy"
        if not npy_path.exists():
            return None
        cluster_refs = np.atleast_2d(np.load(npy_path, allow_pickle=False).astype(np.float32))
        existing = load_cached_refs(pid, cache_dir, expected_dim=cluster_refs.shape[1])
        if existing is None:
            merged = cluster_refs[:MAX_REFS]
            save_refs_locked(state, pid, merged, cache_dir)
        else:
            extras = [r for r in cluster_refs]
            merged = merge_and_save_refs_locked(state, pid, existing, extras, cache_dir)
        meta["assigned_to"] = pid
        meta["assigned_name"] = (target_name or "").strip()[:120] or None
        meta["assigned_at"] = int(time.time())
        meta["has_image"] = False
        state.unknown_embs_cache.pop(f"{unknown_dir}:{cluster_id}", None)
        _save_index(unknown_dir, index)
        for ext in (".npy", ".jpg"):
            fp = unknown_dir / f"{cluster_id}{ext}"
            if fp.exists():
                try:
                    fp.unlink()
                except OSError:
                    pass
        return {
            "cluster_id": cluster_id,
            "person_id": pid,
            "person_name": meta["assigned_name"],
            "total_refs": int(merged.shape[0]),
            "max_refs": MAX_REFS,
        }


def delete_unknown_cluster(
    state: WorkerState,
    cluster_id: str,
    unknown_dir: Path = UNKNOWN_CACHE_DIR,
) -> bool:
    if not is_valid_cluster_id(cluster_id):
        return False
    with state.unknown_lock:
        index = _load_index(unknown_dir)
        if cluster_id not in index:
            return False
        index.pop(cluster_id, None)
        state.unknown_embs_cache.pop(f"{unknown_dir}:{cluster_id}", None)
        _save_index(unknown_dir, index)
        for ext in (".npy", ".jpg"):
            fp = unknown_dir / f"{cluster_id}{ext}"
            if fp.exists():
                try:
                    fp.unlink()
                except OSError:
                    pass
        return True
