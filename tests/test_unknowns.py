import numpy as np

from worker.state import WorkerState
from worker.unknowns import (
    assign_unknown_cluster,
    delete_unknown_cluster,
    get_unknown_thumbnail_path,
    is_valid_cluster_id,
    get_unknown_feedback_summary,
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


def test_metadata_and_closest_candidate(tmp_path):
    state = WorkerState()
    unk_dir = tmp_path / "unknown"
    img = np.zeros((240, 240, 3), dtype=np.uint8)
    bbox = [40, 40, 140, 140]
    e1 = _unit(10)
    e1_near = (e1 + 0.04 * _unit(11)).astype(np.float32)
    e1_near /= np.linalg.norm(e1_near)

    cid = record_unknown_face(
        state, img, bbox, e1, 0.90,
        unknown_dir=unk_dir,
        item_id="abc123",
        title="Dune: Part Two (2024)",
        timestamp_sec=1200,
        closest_id="p_1",
        closest_name="Florence Pugh",
        closest_score=0.19,
    )
    assert cid is not None
    # Second hit with higher closest_score and new timestamp should update closest_score and append appearance
    cid2 = record_unknown_face(
        state, img, bbox, e1_near, 0.91,
        unknown_dir=unk_dir,
        item_id="abc123",
        title="Dune: Part Two (2024)",
        timestamp_sec=1240,
        closest_id="p_1",
        closest_name="Florence Pugh",
        closest_score=0.28,
    )
    assert cid2 == cid
    clusters = list_unknown_clusters(state, unknown_dir=unk_dir)
    assert len(clusters) == 1
    m = clusters[0]
    assert m["title"] == "Dune: Part Two (2024)"
    assert m["item_id"] == "abc123"
    assert m["closest_name"] == "Florence Pugh"
    assert abs(m["closest_score"] - 0.28) < 1e-3
    assert len(m["appearances"]) == 2


def test_reason_blur_skips_npy_and_hard_example_forces_save(tmp_path):
    state = WorkerState()
    unk_dir = tmp_path / "unknown"
    cast_dir = tmp_path / "cast"
    cast_dir.mkdir()
    img = np.zeros((240, 240, 3), dtype=np.uint8)
    bbox = [40, 40, 140, 140]

    # Blur should NOT create/modify actor .npy
    c_blur = record_unknown_face(state, img, bbox, _unit(20), 0.95, unknown_dir=unk_dir, item_id="i1", title="Test", timestamp_sec=10)
    r_blur = assign_unknown_cluster(state, c_blur, "actor_blur", "Actor Blur", unknown_dir=unk_dir, cache_dir=cast_dir, reason="blur")
    assert r_blur is not None
    assert r_blur["saved_to_npy"] is False
    assert r_blur["memory_action"] == "skipped_blur"
    assert not (cast_dir / "actor_blur.npy").exists()

    # Hard angle example should force-save into .npy
    c_ang = record_unknown_face(state, img, bbox, _unit(21), 0.95, unknown_dir=unk_dir, item_id="i1", title="Test", timestamp_sec=20)
    r_ang = assign_unknown_cluster(state, c_ang, "actor_ang", "Actor Ang", unknown_dir=unk_dir, cache_dir=cast_dir, reason="angle")
    assert r_ang is not None
    assert r_ang["saved_to_npy"] is True
    assert r_ang["memory_action"] == "hard_example_saved"
    assert (cast_dir / "actor_ang.npy").exists()

    # Feedback summary should count both
    fb = get_unknown_feedback_summary(unk_dir)
    assert fb["total"] == 2
    assert fb["by_reason"]["blur"] == 1
    assert fb["by_reason"]["angle"] == 1


def test_dismiss_false_positive_adds_ignored_blocklist(tmp_path):
    state = WorkerState()
    unk_dir = tmp_path / "unknown"
    img = np.zeros((240, 240, 3), dtype=np.uint8)
    bbox = [40, 40, 140, 140]

    emb = _unit(55)
    c_fp = record_unknown_face(state, img, bbox, emb, 0.95, unknown_dir=unk_dir)
    assert c_fp is not None
    assert delete_unknown_cluster(state, c_fp, unknown_dir=unk_dir, reason="false_positive") is True
    assert (unk_dir / "ignored_faces.npy").exists()

    # Re-recording the exact same embedding must now be ignored
    assert record_unknown_face(state, img, bbox, emb, 0.95, unknown_dir=unk_dir) is None
    assert list_unknown_clusters(state, unknown_dir=unk_dir) == []