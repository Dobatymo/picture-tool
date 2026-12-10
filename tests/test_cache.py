from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest import TestCase

from picturetool.cache import CacheInfo, evictable_lru_cache


class CacheTest(TestCase):
    def test_lru_and_selective_eviction(self):
        @evictable_lru_cache(maxsize=3)
        def load(path: str, *, frame: int = 0) -> object:
            return object()

        first = load("photo")
        load("other")
        second_frame = load(path="photo", frame=1)
        self.assertIs(load("photo"), first)
        kept = load("keep")
        self.assertEqual(load.cache_info(), CacheInfo(1, 4, 3, 3))

        load.cache_evict(lambda path, **_kwargs: path == "photo")
        self.assertEqual(load.cache_info(), CacheInfo(1, 4, 3, 1))
        self.assertIs(load("keep"), kept)
        self.assertIsNot(load("photo"), first)
        self.assertIsNot(load(path="photo", frame=1), second_frame)

        load.cache_clear()
        self.assertEqual(load.cache_info(), CacheInfo(0, 0, 3, 0))

    def test_zero_capacity(self):
        load = evictable_lru_cache(maxsize=0)(lambda items: object())
        self.assertIsNot(load([]), load([]))
        self.assertEqual(load.cache_info(), CacheInfo(0, 2, 0, 0))

    def test_eviction_during_a_miss(self):
        started = Event()
        finish = Event()

        @evictable_lru_cache()
        def load(path: str) -> object:
            started.set()
            if not finish.wait(5):
                raise TimeoutError
            return object()

        with ThreadPoolExecutor(max_workers=1) as worker:
            request = worker.submit(load, "photo")
            try:
                self.assertTrue(started.wait(5))
                load.cache_evict(lambda path: path == "photo")
            finally:
                finish.set()
            self.assertIsNot(load("photo"), request.result(timeout=5))
            self.assertEqual(load.cache_info(), CacheInfo(0, 2, 128, 1))
