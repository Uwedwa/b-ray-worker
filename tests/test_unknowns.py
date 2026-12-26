import numpy as np

from worker.state import WorkerState
from worker.unknowns import (
    assign_unknown_cluster,
    delete_unknown_cluster,
    get_unknown_thumbnail_path,
    is_valid_cluster_id,
    list_unknown_clusters,
    record_unknown_face,
)


def _unit(seed: int, dim: int = 512) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype(np.float32)
    return v / np.linalg.norm(v)


def test_cluster_assign_and_delete(tmp_path):
    state = WorkerState()
    unk_dir = tmp_path / "unknown"
    cast_dir = tmp_path / "cast"
    cast_dir.mkdir()
    img = np.zeros((240, 240, 3), dtype=np.uint8)
    bbox = [40, 40, 140, 140]

    e1 = _unit(1)
    e1_near = (e1 + 0.05 * _unit(2)).astype(np.float32)
    e1_near /= np.linalg.norm(e1_near)
    e_other = _unit(99)

    c1 = record_unknown_face(state, img, bbox, e1, 0.95, unknown_dir=unk_dir)
    c2 = record_unknown_face(state, img, bbox, e1_near, 0.90, unknown_dir=unk_dir)
    c3 = record_unknown_face(state, img, bbox, e_other, 0.92, unknown_dir=unk_dir)

    assert c1 is not None and is_valid_cluster_id(c1)
    assert c2 == c1
    assert c3 is not None and c3 != c1

    clusters = list_unknown_clusters(state, unknown_dir=unk_dir)
    assert len(clusters) == 2
    assert clusters[0]["id"] == c1 and clusters[0]["count"] == 2
    assert get_unknown_thumbnail_path(c1, unknown_dir=unk_dir) is not None
    assert get_unknown_thumbnail_path("../secret", unknown_dir=unk_dir) is None

    res = assign_unknown_cluster(state, c1, "actor_42", "Jane Doe", unknown_dir=unk_dir, cache_dir=cast_dir)
    assert res is not None and res["person_id"] == "actor_42" and res["total_refs"] >= 1
    assert (cast_dir / "actor_42.npy").exists()

    remaining = list_unknown_clusters(state, unknown_dir=unk_dir)
    assert len(remaining) == 1 and remaining[0]["id"] == c3

    assert delete_unknown_cluster(state, c3, unknown_dir=unk_dir) is True
    assert list_unknown_clusters(state, unknown_dir=unk_dir) == []


def test_skips_tiny_and_low_det_faces(tmp_path):
    state = WorkerState()
    unk_dir = tmp_path / "unknown"
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    emb = _unit(7)

    assert record_unknown_face(state, img, [0, 0, 20, 20], emb, 0.99, unknown_dir=unk_dir) is None
    assert record_unknown_face(state, img, [0, 0, 80, 80], emb, 0.30, unknown_dir=unk_dir) is None
    assert list_unknown_clusters(state, unknown_dir=unk_dir) == []
