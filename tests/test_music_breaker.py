from worker.state import MusicCircuitBreaker


def test_circuit_breaker_opens_after_threshold_and_recovers():
    cb = MusicCircuitBreaker(fail_threshold=3, cooldown_seconds=120)
    assert cb.is_open(now=0.0) is False

    assert cb.record_failure(now=1.0) is False
    assert cb.is_open(now=1.0) is False

    assert cb.record_failure(now=2.0) is False
    assert cb.is_open(now=2.0) is False

    assert cb.record_failure(now=3.0) is True
    assert cb.is_open(now=3.0) is True
    assert cb.is_open(now=122.9) is True
    assert cb.is_open(now=123.1) is False


def test_circuit_breaker_resets_on_success():
    cb = MusicCircuitBreaker(fail_threshold=3, cooldown_seconds=60)
    cb.record_failure(now=0.0)
    cb.record_failure(now=1.0)
    cb.record_success()
    assert cb.record_failure(now=2.0) is False
    assert cb.is_open(now=2.0) is False
