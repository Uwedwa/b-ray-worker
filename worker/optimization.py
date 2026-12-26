import os
import threading
import time
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

FRAME_SKIP_ENABLED = os.getenv("FRAME_SKIP_ENABLED", "true").strip().lower() in ("1", "true", "yes", "on")
FRAME_SIMILARITY_MAX_DIST = max(0, min(64, int(os.getenv("FRAME_SIMILARITY_MAX_DIST", "4"))))
FRAME_CACHE_TTL_SECONDS = max(1, int(os.getenv("FRAME_CACHE_TTL_SECONDS", "30")))
FRAME_CACHE_MAX_ENTRIES = max(16, int(os.getenv("FRAME_CACHE_MAX_ENTRIES", "256")))
LOW_CONFIDENCE_THRESHOLD = float(os.getenv("LOW_CONFIDENCE_THRESHOLD", "0.45"))


def compute_dhash(img_bytes: Optional[bytes]) -> Optional[int]:
    """Compute a fast 64-bit difference hash (dHash) on a 9x8 grayscale thumbnail."""
    if not img_bytes:
        return None
    try:
        arr = np.frombuffer(img_bytes, dtype=np.uint8)
        gray = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
        if gray is None or gray.size == 0 or float(gray.std()) < 3.0:
            return None
        small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
        diff = small[:, 1:] > small[:, :-1]
        bits = 0
        for b in diff.flatten():
            bits = (bits << 1) | int(bool(b))
        return bits
    except Exception:
        return None


def hamming_distance(h1: int, h2: int) -> int:
    return (h1 ^ h2).bit_count()


def annotate_low_confidence(actors: List[Dict[str, Any]], threshold: float = LOW_CONFIDENCE_THRESHOLD) -> List[Dict[str, Any]]:
    """Mark low-confidence matches so callers can verify them with neighboring frames."""
    for a in actors:
        conf = a.get("confidence")
        if isinstance(conf, (int, float)) and conf < threshold:
            a["needs_verification"] = True
    return actors


class FrameSimilarityCache:
    """Bounded LRU cache mapping (scope_key, dHash) -> recent actor recognition results."""

    def __init__(
        self,
        max_entries: int = FRAME_CACHE_MAX_ENTRIES,
        max_dist: int = FRAME_SIMILARITY_MAX_DIST,
        ttl_seconds: int = FRAME_CACHE_TTL_SECONDS,
    ) -> None:
        self.max_entries = max_entries
        self.max_dist = max_dist
        self.ttl_seconds = ttl_seconds
        self._lock = threading.Lock()
        self._entries: "OrderedDict[str, List[Tuple[int, float, List[Dict[str, Any]]]]]" = OrderedDict()

    def lookup(
        self,
        scope_key: str,
        dhash: Optional[int],
        now: Optional[float] = None,
    ) -> Optional[List[Dict[str, Any]]]:
        if dhash is None or not scope_key:
            return None
        ts = time.monotonic() if now is None else now
        with self._lock:
            bucket = self._entries.get(scope_key)
            if not bucket:
                return None
            fresh = [item for item in bucket if ts - item[1] <= self.ttl_seconds]
            if not fresh:
                self._entries.pop(scope_key, None)
                return None
            self._entries[scope_key] = fresh
            self._entries.move_to_end(scope_key)
            best_dist = self.max_dist + 1
            best_actors: Optional[List[Dict[str, Any]]] = None
            for h, _t, actors in reversed(fresh):
                d = hamming_distance(dhash, h)
                if d < best_dist:
                    best_dist = d
                    best_actors = actors
                    if d == 0:
                        break
            if best_actors is not None and best_dist <= self.max_dist:
                return [dict(a) for a in best_actors]
            return None

    def store(
        self,
        scope_key: str,
        dhash: Optional[int],
        actors: List[Dict[str, Any]],
        now: Optional[float] = None,
    ) -> None:
        if dhash is None or not scope_key:
            return
        ts = time.monotonic() if now is None else now
        copied = [dict(a) for a in actors]
        with self._lock:
            bucket = self._entries.get(scope_key, [])
            bucket = [item for item in bucket if ts - item[1] <= self.ttl_seconds]
            bucket.append((dhash, ts, copied))
            if len(bucket) > 8:
                bucket = bucket[-8:]
            self._entries[scope_key] = bucket
            self._entries.move_to_end(scope_key)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
