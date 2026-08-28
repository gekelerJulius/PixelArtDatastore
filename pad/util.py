"""One worker pool, spawned once and kept for the life of the process.

Both CPU stages built a fresh `ProcessPoolExecutor` per chunk. Spawning six
interpreters (which re-import numpy, scipy and PIL) costs ~0.4s, and the
pipeline runs whatever is pending: with the scraper trickling images in, that
was routinely a chunk of four images — 0.4s of startup for 0.4s of work, ~400
times an hour. The pool is a module global instead.
"""
import multiprocessing
import os
from collections import deque
from concurrent.futures import BrokenExecutor, ProcessPoolExecutor, ThreadPoolExecutor

# Workers are processes and each holds a whole image, so the machine-wide cost
# is WORKERS x WORKER_RSS_GB. Both are hard ceilings, not hopes: RLIMIT_DATA
# makes a runaway worker raise MemoryError (and the caller fall back) instead of
# swapping the desktop to death.
WORKERS = min(int(os.environ.get("PAD_CLEAN_WORKERS", 6)), os.cpu_count() or 2)
WORKER_RSS_GB = float(os.environ.get("PAD_CLEAN_WORKER_GB", 4))
_pool = None


def _limit_worker():
    import resource
    cap = int(WORKER_RSS_GB * 2 ** 30)
    # DATA, not AS: by the time clean runs again the parent has had CUDA up for
    # the embed/caption stages, and a fork inherits its tens of GB of *virtual*
    # mappings - an address-space limit would trip on those before allocating a
    # byte. RLIMIT_DATA counts the anonymous memory the arrays actually use.
    resource.setrlimit(resource.RLIMIT_DATA, (cap, cap))


def pool():
    """The shared pool, spawned on first use.

    spawn, not fork: by the time these stages run the parent has torch (and its
    thread pools) loaded from the embed/caption stages, and forking that
    deadlocked the workers before they ran a line.
    ponytail: no max_tasks_per_child - it deadlocks this CPython (3.12.11)
    before a single worker starts. RLIMIT_DATA is what actually bounds a worker,
    and a worker that trips it takes the pool down and gets replaced below.
    """
    global _pool
    if _pool is None:
        _pool = ProcessPoolExecutor(
            WORKERS, mp_context=multiprocessing.get_context("spawn"),
            initializer=_limit_worker)
    return _pool


def imap(fn, jobs, chunksize=1):
    """map(fn, jobs) across the shared pool, in order.

    A worker killed by the cgroup takes the whole executor with it, and a
    persistent pool would then stay broken forever - where the old
    pool-per-chunk healed by accident. Drop it and re-raise: the pipeline
    already treats a failed chunk as retryable, and the retry gets a fresh pool.
    """
    try:
        yield from pool().map(fn, jobs, chunksize=chunksize)
    except BrokenExecutor:
        global _pool
        _pool = None
        raise


def tmap(fn, items, workers=4, ahead=2):
    """map(fn, items) over `workers` threads, in order, at most `ahead` batches
    of work queued beyond them.

    Threads, not processes: the callers here (file reads, PIL decodes, numpy
    preprocessing, http requests) all drop the GIL, and the results are large
    arrays that would cost more to pickle through a pipe than to compute.

    Bounded on purpose: `items` is often a generator over a whole archive or
    corpus, so the queue has to stay small or the entire thing is buffered.
    """
    with ThreadPoolExecutor(workers) as ex:
        futs = deque()
        for it in items:
            futs.append(ex.submit(fn, it))
            if len(futs) >= workers * ahead:
                yield futs.popleft().result()
        while futs:
            yield futs.popleft().result()
