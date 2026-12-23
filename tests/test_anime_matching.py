import numpy as np

from worker.anime import _matches_speaker_hint, _score_anime_faces_sync


def _make_cast():
    p1 = {"id": "anilist-1", "name": "Chika Anzai", "character": "Hanabi Yasuraoka", "image_url": "https://x/1.jpg"}
    p2 = {"id": "anilist-2", "name": "Nobunaga Shimazaki", "character": "Mugi Awaya", "image_url": "https://x/2.jpg"}
    e1 = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    e2 = np.array([[0.0, 1.0, 0.0]], dtype=np.float32)
    return [(p1, e1), (p2, e2)]


def _l2_dist(query: np.ndarray, refs: np.ndarray) -> np.ndarray:
    return np.linalg.norm(refs - query[None, :], axis=1).astype(np.float32)


def test_matches_speaker_hint_word_boundary():
    p = {"id": "1", "name": "Chika Anzai", "character": "Hanabi Yasuraoka"}
    assert _matches_speaker_hint(p, ["hanabi"]) is True
    assert _matches_speaker_hint(p, ["chika anzai"]) is True
    assert _matches_speaker_hint(p, ["hana"]) is False  # partial word must not match
    assert _matches_speaker_hint(p, ["a"]) is False  # < 2 chars ignored


def test_score_anime_faces_matches_clear_winner():
    cast_embs = _make_cast()
    q = np.array([0.98, 0.02, 0.0], dtype=np.float32)
    detected = [([10.0, 20.0, 110.0, 120.0], q)]

    matches = _score_anime_faces_sync(
        detected=detected,
        cast_embs=cast_embs,
        hints_lower=[],
        distance_fn=_l2_dist,
        threshold=0.21,
    )
    assert "anilist-1" in matches
    assert matches["anilist-1"]["character"] == "Hanabi Yasuraoka"
    assert matches["anilist-1"]["confidence"] > 0.9


def test_score_anime_faces_rejects_ambiguous_even_with_speaker_hint():
    cast_embs = _make_cast()
    # Nearly equidistant between p1 (0.141) and p2 (0.149) -> raw margin 0.008 (< 0.025)
    # Speaker hint lowers adj_dist by 0.03, which MUST NOT fabricate a raw margin!
    def fake_dist(_q, refs):
        if refs[0, 0] == 1.0:
            return np.array([0.141], dtype=np.float32)
        return np.array([0.149], dtype=np.float32)

    detected = [([0.0, 0.0, 50.0, 50.0], np.zeros(3, dtype=np.float32))]
    matches = _score_anime_faces_sync(
        detected=detected,
        cast_embs=cast_embs,
        hints_lower=["hanabi"],
        distance_fn=fake_dist,
        threshold=0.21,
    )
    assert matches == {}


def test_score_anime_faces_triggers_self_learning_when_confident_and_distinct():
    cast_embs = _make_cast()
    learned = []

    def fake_dist(_q, refs):
        if refs[0, 0] == 1.0:
            return np.array([0.12], dtype=np.float32)
        return np.array([0.45], dtype=np.float32)

    def fake_append(pid, emb):
        learned.append(pid)
        return np.vstack([cast_embs[0][1], emb])

    detected = [([0.0, 0.0, 50.0, 50.0], np.array([0.9, 0.1, 0.0], dtype=np.float32))]
    matches = _score_anime_faces_sync(
        detected=detected,
        cast_embs=cast_embs,
        hints_lower=[],
        distance_fn=fake_dist,
        append_ref_fn=fake_append,
        threshold=0.21,
        max_refs=5,
    )
    assert "anilist-1" in matches
    assert learned == ["anilist-1"]
    assert cast_embs[0][1].shape[0] == 2
