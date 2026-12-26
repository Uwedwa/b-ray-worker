import cv2
import numpy as np

from worker.optimization import (
    FrameSimilarityCache,
    annotate_low_confidence,
    compute_dhash,
    hamming_distance,
)


def _encode_jpg(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    assert ok
    return buf.tobytes()


def test_dhash_similarity_and_skip_cache():
    img_a = np.tile(np.linspace(0, 255, 160, dtype=np.uint8), (120, 1))
    img_a_noisy = np.clip(img_a.astype(np.int16) + 2, 0, 255).astype(np.uint8)
    img_b = np.flip(img_a, axis=1).copy()

    ha = compute_dhash(_encode_jpg(img_a))
    ha2 = compute_dhash(_encode_jpg(img_a_noisy))
    hb = compute_dhash(_encode_jpg(img_b))

    assert ha is not None and ha2 is not None and hb is not None
    assert hamming_distance(ha, ha2) <= 4
    assert hamming_distance(ha, hb) > 10

    cache = FrameSimilarityCache(max_entries=10, max_dist=4, ttl_seconds=30)
    sample = [{"id": "1", "name": "Actor", "confidence": 0.72}]
    cache.store("live:item-1", ha, sample, now=100.0)

    # Near-identical frame hits
    assert cache.lookup("live:item-1", ha2, now=105.0) == sample
    # Different scene misses
    assert cache.lookup("live:item-1", hb, now=105.0) is None
    # Different media_key misses
    assert cache.lookup("live:item-2", ha2, now=105.0) is None
    # Expired entry misses
    assert cache.lookup("live:item-1", ha2, now=200.0) is None


def test_annotate_low_confidence():
    actors = [
        {"id": "1", "confidence": 0.36},
        {"id": "2", "confidence": 0.78},
    ]
    out = annotate_low_confidence(actors, threshold=0.45)
    assert out[0].get("needs_verification") is True
    assert "needs_verification" not in out[1]
