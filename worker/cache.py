import json
import logging
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from .security import safe_pid
from .state import CACHE_DIR, NO_FACE_TTL_SECONDS, WorkerState

logger = logging.getLogger("b-ray-worker.cache")

MAX_REFS = max(1, int(os.getenv("MAX_FACE_REFS", "5")))


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = np.asarray(a, dtype=np.float64)
    bf = np.asarray(b, dtype=np.float64)
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    if not np.isfinite(denom) or denom <= 0:
        return 0.0
    val = float(np.dot(af, bf) / denom)
    return val if np.isfinite(val) else 0.0


def load_cached_refs(pid: str, cache_dir: Path = CACHE_DIR, expected_dim: Optional[int] = None) -> Optional[np.ndarray]:
    cache_file = cache_dir / f"{safe_pid(pid)}.npy"
    if not cache_file.exists():
        return None
    try:
        raw = np.load(cache_file, allow_pickle=False)
        if raw.ndim not in (1, 2):
            return None
        arr = np.atleast_2d(raw.astype(np.float32))
        if arr.ndim != 2 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
            return None
        if not np.isfinite(arr).all():
            return None
        if expected_dim is not None and arr.shape[1] != expected_dim:
            return None
        return arr
    except Exception:
        return None


def save_cached_refs(pid: str, refs: np.ndarray, cache_dir: Path = CACHE_DIR) -> bool:
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        spid = safe_pid(pid)
        target = cache_dir / f"{spid}.npy"
        fd, tmp_name = tempfile.mkstemp(prefix=f".{spid}_", suffix=".npy", dir=str(cache_dir))
        os.close(fd)
        try:
            with open(tmp_name, "wb") as f:
                np.save(f, np.atleast_2d(refs.astype(np.float32)))
            os.replace(tmp_name, target)
            return True
        finally:
            if os.path.exists(tmp_name):
                os.remove(tmp_name)
    except Exception as exc:
        logger.warning("Failed to save cached refs for %s: %s", pid, exc)
        return False


def save_refs_locked(state: WorkerState, pid: str, refs: np.ndarray, cache_dir: Path = CACHE_DIR) -> bool:
    with state.ref_write_lock:
        return save_cached_refs(pid, refs, cache_dir)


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
            if disk_cur is None:
                save_cached_refs(pid, cur, cache_dir)
            return cur
        merged = np.vstack([cur, *valid_extra])[:MAX_REFS]
        save_cached_refs(pid, merged, cache_dir)
        return merged


def _history_path(cache_dir: Path) -> Path:
    return cache_dir / "learn_history.jsonl"


def _append_learn_event(cache_dir: Path, event: Dict[str, Any], max_lines: int = 500) -> None:
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        p = _history_path(cache_dir)
        lines: List[str] = []
        if p.exists():
            lines = [ln for ln in p.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
        lines.append(json.dumps(event, separators=(",", ":")))
        if len(lines) > max_lines:
            lines = lines[-max_lines:]
        fd, tmp_name = tempfile.mkstemp(prefix=".history_", suffix=".jsonl", dir=str(cache_dir))
        os.close(fd)
        try:
            with open(tmp_name, "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
            os.replace(tmp_name, p)
        finally:
            if os.path.exists(tmp_name):
                os.remove(tmp_name)
    except Exception:
        pass


def get_learn_history(
    cache_dir: Path = CACHE_DIR,
    person_id: Optional[str] = None,
    limit: int = 50,
) -> List[Dict[str, Any]]:
    p = _history_path(cache_dir)
    if not p.exists():
        return []
    out: List[Dict[str, Any]] = []
    try:
        for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
            if not ln.strip():
                continue
            try:
                ev = json.loads(ln)
            except Exception:
                continue
            if person_id and str(ev.get("person_id")) != str(person_id):
                continue
            out.append(ev)
    except Exception:
        return []
    out.reverse()
    return out[: max(1, min(200, limit))]


def rollback_last_ref(
    state: WorkerState,
    pid: str,
    cache_dir: Path = CACHE_DIR,
) -> Optional[Dict[str, Any]]:
    """Remove the most recently added embedding for a person (never removes the base ref at index 0)."""
    with state.ref_write_lock:
        current = load_cached_refs(pid, cache_dir)
        if current is None or current.shape[0] <= 1:
            return None
        prev_count = int(current.shape[0])
        trimmed = current[:-1]
        if not save_cached_refs(pid, trimmed, cache_dir):
            return None
        new_count = int(trimmed.shape[0])
        event = {
            "ts": int(time.time()),
            "person_id": str(pid).strip(),
            "prev_count": prev_count,
            "new_count": new_count,
            "source": "rollback",
        }
        _append_learn_event(cache_dir, event)
        return event


def append_cached_ref_safe(
    state: WorkerState,
    pid: str,
    new_emb: np.ndarray,
    cache_dir: Path,
    dedup_sim: Optional[float] = None,
    person_name: str = "",
    score: Optional[float] = None,
) -> Optional[np.ndarray]:
    if not isinstance(new_emb, np.ndarray) or new_emb.ndim != 1 or not np.isfinite(new_emb).all():
        return None
    with state.ref_write_lock:
        current = load_cached_refs(pid, cache_dir)
        if current is None:
            return None
        if current.shape[0] >= MAX_REFS:
            return current
        if current.shape[1] != new_emb.shape[0]:
            return current
        if dedup_sim is not None and any(cosine_sim(new_emb, ref) >= dedup_sim for ref in current):
            return current
        prev_count = int(current.shape[0])
        updated = np.vstack([current, new_emb.astype(np.float32)])[:MAX_REFS]
        if not save_cached_refs(pid, updated, cache_dir):
            return current
        _append_learn_event(
            cache_dir,
            {
                "ts": int(time.time()),
                "person_id": str(pid).strip(),
                "person_name": (person_name or "").strip()[:120] or None,
                "score": round(float(score), 3) if score is not None and np.isfinite(score) else None,
                "prev_count": prev_count,
                "new_count": int(updated.shape[0]),
                "source": "self_learn",
            },
        )
        return updated


def is_no_face_cached(state: WorkerState, pid: str) -> bool:
    exp = state.no_face_cache.get(pid)
    if exp is None:
        return False
    if time.monotonic() > exp:
        state.no_face_cache.pop(pid, None)
        return False
    return True


def _prune_ttl_dict(d: Dict[str, float], max_entries: int = 5000) -> None:
    if len(d) <= max_entries:
        return
    now = time.monotonic()
    expired = [k for k, exp in list(d.items()) if now > exp]
    for k in expired:
        d.pop(k, None)
    if len(d) > max_entries:
        # Drop oldest ~25% by expiration timestamp instead of clearing all entries at once
        drop_count = max(1, len(d) // 4)
        for k, _ in sorted(list(d.items()), key=lambda kv: kv[1])[:drop_count]:
            d.pop(k, None)


def mark_no_face(state: WorkerState, pid: str, ttl_seconds: int = NO_FACE_TTL_SECONDS) -> None:
    _prune_ttl_dict(state.no_face_cache)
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
    _prune_ttl_dict(state.tmdb_checked_cache)
    state.tmdb_checked_cache[key] = time.monotonic() + ttl_seconds
