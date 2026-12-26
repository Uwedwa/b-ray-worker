import numpy as np

from worker.cache import (
    append_cached_ref_safe,
    get_learn_history,
    load_cached_refs,
    rollback_last_ref,
    save_cached_refs,
)
from worker.state import WorkerState


def _unit(seed: int, dim: int = 512) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype(np.float32)
    return v / np.linalg.norm(v)


def test_learn_history_and_rollback(tmp_path):
    state = WorkerState()
    base = _unit(10)
    extra = _unit(20)
    save_cached_refs("p1", base, cache_dir=tmp_path)

    updated = append_cached_ref_safe(
        state,
        "p1",
        extra,
        tmp_path,
        dedup_sim=0.95,
        person_name="Test Actor",
        score=0.712,
    )
    assert updated is not None and updated.shape[0] == 2

    hist = get_learn_history(tmp_path, person_id="p1")
    assert len(hist) == 1
    assert hist[0]["source"] == "self_learn"
    assert hist[0]["person_name"] == "Test Actor"
    assert hist[0]["prev_count"] == 1 and hist[0]["new_count"] == 2

    rb = rollback_last_ref(state, "p1", cache_dir=tmp_path)
    assert rb is not None and rb["prev_count"] == 2 and rb["new_count"] == 1
    assert load_cached_refs("p1", cache_dir=tmp_path).shape[0] == 1

    # Never deletes the base reference at index 0
    assert rollback_last_ref(state, "p1", cache_dir=tmp_path) is None

    hist2 = get_learn_history(tmp_path, person_id="p1")
    assert len(hist2) == 2
    assert hist2[0]["source"] == "rollback"
