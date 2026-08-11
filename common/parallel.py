"""Multiprocessing helpers shared by fetch and train scripts."""
import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from typing import Callable, Iterable, Iterator, List, Optional, TypeVar

T = TypeVar("T")
R = TypeVar("R")


def default_workers(requested: Optional[int] = None) -> int:
    """Return a sensible worker count; 0 or None means single-threaded."""
    if requested is None:
        return max(1, (os.cpu_count() or 4) - 1)
    if requested <= 0:
        return 1
    return requested


def set_tokenizer_threads(workers: int) -> None:
    """Let the Rust `tokenizers` backend use multiple cores (rayon)."""
    n = max(1, workers)
    os.environ["RAYON_NUM_THREADS"] = str(n)
    os.environ["TOKENIZERS_PARALLELISM"] = "true"


def batched(iterable: Iterable[T], batch_size: int) -> Iterator[List[T]]:
    batch: List[T] = []
    for item in iterable:
        batch.append(item)
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def parallel_map(
    fn: Callable[[T], R],
    items: Iterable[T],
    workers: int,
    *,
    use_threads: bool = False,
    chunksize: int = 1,
) -> Iterator[R]:
    """Map *fn* over *items* with a process or thread pool."""
    if workers <= 1:
        yield from (fn(item) for item in items)
        return

    item_list = list(items)
    if not item_list:
        return

    executor_cls = ThreadPoolExecutor if use_threads else ProcessPoolExecutor
    with executor_cls(max_workers=workers) as pool:
        for result in pool.map(fn, item_list, chunksize=max(1, chunksize)):
            yield result


def parallel_map_unordered(
    fn: Callable[[T], R],
    items: Iterable[T],
    workers: int,
    *,
    use_threads: bool = False,
) -> Iterator[R]:
    if workers <= 1:
        yield from (fn(item) for item in items)
        return

    item_list = list(items)
    if not item_list:
        return

    executor_cls = ThreadPoolExecutor if use_threads else ProcessPoolExecutor
    with executor_cls(max_workers=workers) as pool:
        futures = [pool.submit(fn, item) for item in item_list]
        for fut in as_completed(futures):
            yield fut.result()
