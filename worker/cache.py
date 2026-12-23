import os
import tempfile
import time
from pathlib import Path
from typing import List, Optional

import numpy as np

from .security import safe_pid
from .state import CACHE_DIR, NO_FACE_TTL_SECONDS, WorkerState

MAX_REFS = int(os.getenv("MAX_FACE_REFS", "5"))


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0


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


def save_refs_locked(state: WorkerState, pid: str, refs: np.ndarray, cache_dir: Path = CACHE_DIR) -> None:
    with state.ref_write_lock:
        save_cached_refs(pid, refs, cache_dir)


def merge_and_save_refs_locked(
    state: WorkerState,
    pid: str,
    fallback: np.ndarray,
    extra: List[np.ndarray],
    cache_dir: Path = CACHE_DIR,
) -> np.ndarray:
    with state.ref_write_lock:
        disk_cur = load_cached_refs(pid, cache_dir, expected_dim=fallback.shape[1])
        cur = disk_cur if disk_cur is not None else fallback
        valid_extra = [
            e for e in extra
            if isinstance(e, np.ndarray) and e.ndim == 1 and e.shape[0] == cur.shape[1] and np.isfinite(e).all()
        ]
        if not valid_extra:
            return cur
        merged = np.vstack([cur, *valid_extra])[:MAX_REFS]
        save_cached_refs(pid, merged, cache_dir)
        return merged


def append_cached_ref_safe(
    state: WorkerState,
    pid: str,
    new_emb: np.ndarray,
    cache_dir: Path,
    dedup_sim: Optional[float] = None,
) -> Optional[np.ndarray]:
    with state.ref_write_lock:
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


def is_no_face_cached(state: WorkerState, pid: str) -> bool:
    exp = state.no_face_cache.get(pid)
    if exp is None:
        return False
    if time.monotonic() > exp:
        state.no_face_cache.pop(pid, None)
        return False
    return True


def mark_no_face(state: WorkerState, pid: str, ttl_seconds: int = NO_FACE_TTL_SECONDS) -> None:
    if len(state.no_face_cache) > 5000:
        state.no_face_cache.clear()
    state.no_face_cache[pid] = time.monotonic() + ttl_seconds


def is_tmdb_checked(state: WorkerState, key: str) -> bool:
    exp = state.tmdb_checked_cache.get(key)
    if exp is None:
        return False
    if time.monotonic() > exp:
        state.tmdb_checked_cache.pop(key, None)
        return False
    return True


def mark_tmdb_checked(state: WorkerState, key: str, ttl_seconds: int = 86400) -> None:
    if len(state.tmdb_checked_cache) > 5000:
        state.tmdb_checked_cache.clear()
    state.tmdb_checked_cache[key] = time.monotonic() + ttl_seconds
