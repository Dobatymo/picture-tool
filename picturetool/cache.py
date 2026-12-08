from collections import OrderedDict
from functools import wraps
from threading import RLock
from typing import Any, Callable, NamedTuple, Optional, Protocol, Tuple, TypeVar, cast
from typing import OrderedDict as OrderedDictT

from typing_extensions import ParamSpec

P = ParamSpec("P")
T_co = TypeVar("T_co", covariant=True)
CacheKey = Tuple[Tuple[Any, ...], Tuple[Tuple[str, Any], ...]]


class CacheInfo(NamedTuple):
    hits: int
    misses: int
    maxsize: Optional[int]
    currsize: int


class CachedFunction(Protocol[P, T_co]):
    cache_info: Callable[[], CacheInfo]
    cache_clear: Callable[[], None]
    cache_evict: Callable[[Callable[P, bool]], None]

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> T_co: ...


def evictable_lru_cache(maxsize: Optional[int] = 128) -> Callable[[Callable[P, T_co]], CachedFunction[P, T_co]]:
    """Cache results by hashable arguments. ``cache_evict`` passes the call arguments to the predicate."""
    maxsize = None if maxsize is None else max(0, maxsize)

    def decorate(func: Callable[P, T_co]) -> CachedFunction[P, T_co]:
        entries: OrderedDictT[CacheKey, T_co] = OrderedDict()
        lock = RLock()
        hits = misses = generation = 0

        @wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> T_co:
            nonlocal hits, misses
            if maxsize == 0:
                with lock:
                    misses += 1
                return func(*args, **kwargs)

            key = (args, tuple(kwargs.items()))
            with lock:
                try:
                    value = entries[key]
                except KeyError:
                    misses += 1
                    requested_generation = generation
                else:
                    hits += 1
                    entries.move_to_end(key)
                    return value

            value = func(*args, **kwargs)
            with lock:
                if requested_generation == generation and key not in entries:
                    entries[key] = value
                    if maxsize is not None and len(entries) > maxsize:
                        entries.popitem(last=False)
            return value

        def cache_info() -> CacheInfo:
            with lock:
                return CacheInfo(hits, misses, maxsize, len(entries))

        def cache_clear() -> None:
            nonlocal hits, misses, generation
            with lock:
                entries.clear()
                hits = misses = 0
                generation += 1

        def cache_evict(predicate: Callable[P, bool]) -> None:
            nonlocal generation
            with lock:
                matching = [key for key in entries if predicate(*key[0], **dict(key[1]))]
                for key in matching:
                    del entries[key]
                # A call still computing its result must not repopulate an invalidated entry.
                generation += 1

        cached = cast(CachedFunction[P, T_co], wrapper)
        cached.cache_info = cache_info
        cached.cache_clear = cache_clear
        cached.cache_evict = cache_evict
        return cached

    return decorate
