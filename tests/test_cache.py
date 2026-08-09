from fpl_assistant.cache import FileCache


def test_get_or_fetch_treats_corrupted_cache_file_as_a_miss(tmp_path):
    cache = FileCache(tmp_path)
    cache._path("key").write_text("{not valid json")

    result = cache.get_or_fetch("key", lambda: {"value": "fresh"}, ttl_seconds=60)

    assert result == {"value": "fresh"}


def test_get_or_fetch_calls_fetch_fn_once_within_ttl(tmp_path):
    cache = FileCache(tmp_path)
    calls = []

    def fetch():
        calls.append(1)
        return {"value": 42}

    first = cache.get_or_fetch("key", fetch, ttl_seconds=60)
    second = cache.get_or_fetch("key", fetch, ttl_seconds=60)

    assert first == {"value": 42}
    assert second == {"value": 42}
    assert len(calls) == 1


def test_get_or_fetch_refetches_after_ttl_expires(tmp_path):
    cache = FileCache(tmp_path)
    calls = []

    def fetch():
        calls.append(1)
        return {"value": len(calls)}

    cache.get_or_fetch("key", fetch, ttl_seconds=0)
    cache.get_or_fetch("key", fetch, ttl_seconds=0)

    assert len(calls) == 2
