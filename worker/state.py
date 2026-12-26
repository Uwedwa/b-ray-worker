import asyncio
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .optimization import FrameSimilarityCache

CACHE_DIR = Path(os.getenv("CACHE_DIR", "/app/cache/cast"))
ANIME_CACHE_DIR = Path(os.getenv("ANIME_CACHE_DIR", "/app/cache/anime_cast"))
UNKNOWN_CACHE_DIR = Path(os.getenv("UNKNOWN_CACHE_DIR", "/app/cache/unknown_faces"))
ANIME_CASCADE_PATH = Path("/app/models/lbpcascade_animeface.xml")
ANIME_DET_PATH = Path("/app/models/anime_face_detect_v1.4_n.onnx")
CCIP_FEAT_PATH = Path("/app/models/ccip_feat.onnx")
CCIP_METRICS_PATH = Path("/app/models/ccip_metrics.onnx")

ALLOWED_FACE_MODELS = {"buffalo_l", "buffalo_s", "buffalo_sc", "antelopev2"}
NO_FACE_TTL_SECONDS = 3600


@dataclass
class MusicCircuitBreaker:
    fail_threshold: int = 3
    cooldown_seconds: int = 120
    _fail_count: int = 0
    _open_until: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def is_open(self, now: Optional[float] = None) -> bool:
        ts = time.monotonic() if now is None else now
        with self._lock:
            return ts < self._open_until

    def record_success(self) -> None:
        with self._lock:
            self._fail_count = 0
            self._open_until = 0.0

    def record_failure(self, now: Optional[float] = None) -> bool:
        ts = time.monotonic() if now is None else now
        with self._lock:
            self._fail_count += 1
            if self._fail_count >= self.fail_threshold:
                self._open_until = ts + self.cooldown_seconds
                return True
            return False


@dataclass
class WorkerState:
    face_app: Optional[Any] = None
    anime_cascade: Optional[Any] = None
    anime_det_session: Optional[Any] = None
    ccip_feat_session: Optional[Any] = None
    ccip_metrics_session: Optional[Any] = None
    execution_providers: List[str] = field(default_factory=lambda: ["CPUExecutionProvider"])
    shazam: Optional[Any] = None
    shazam_sem: Optional[asyncio.Semaphore] = None
    face_lock: threading.Lock = field(default_factory=threading.Lock)
    anime_lock: threading.Lock = field(default_factory=threading.Lock)
    ref_write_lock: threading.Lock = field(default_factory=threading.Lock)
    unknown_lock: threading.Lock = field(default_factory=threading.Lock)
    no_face_cache: Dict[str, float] = field(default_factory=dict)
    tmdb_checked_cache: Dict[str, float] = field(default_factory=dict)
    unknown_embs_cache: Dict[str, Any] = field(default_factory=dict)
    frame_cache: FrameSimilarityCache = field(default_factory=FrameSimilarityCache)
    music_breaker: MusicCircuitBreaker = field(
        default_factory=lambda: MusicCircuitBreaker(
            fail_threshold=max(1, int(os.getenv("MUSIC_CIRCUIT_FAIL_THRESHOLD", "3"))),
            cooldown_seconds=max(10, int(os.getenv("MUSIC_CIRCUIT_COOLDOWN_SECONDS", "120"))),
        )
    )

    def get_shazam_sem(self) -> asyncio.Semaphore:
        if self.shazam_sem is None:
            self.shazam_sem = asyncio.Semaphore(2)
        return self.shazam_sem
