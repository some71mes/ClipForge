from app.model_catalog import _memory_gb


def test_memory_probe_returns_non_negative_and_ordered_values():
    total, available = _memory_gb()
    assert total >= 0
    assert available >= 0
    if total:
        assert available <= total
