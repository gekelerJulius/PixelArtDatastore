"""One worker pool, spawned once and kept for the life of the process.

Both CPU stages built a fresh `ProcessPoolExecutor` per chunk. Spawning six
interpreters (which re-import numpy, scipy and PIL) costs ~0.4s, and the
pipeline runs whatever is pending: with the scraper trickling images in, that
was routinely a chunk of four images — 0.4s of startup for 0.4s of work, ~400
times an hour. loky's reusable executor is the pool instead.
"""
import itertools
import os
import resource
import subprocess
import time
import urllib.error
import urllib.request
from collections import deque
from concurrent.futures import ThreadPoolExecutor


# Workers are processes and each holds a whole image, so the machine-wide cost
# is WORKERS x WORKER_RSS_GB. Both are hard ceilings, not hopes: RLIMIT_DATA
# makes a runaway worker raise MemoryError (and the caller fall back) instead of
# swapping the desktop to death.
WORKERS = min(int(os.environ.get("PAD_CLEAN_WORKERS", 6)), os.cpu_count() or 2)
WORKER_RSS_GB = float(os.environ.get("PAD_CLEAN_WORKER_GB", 4))
# Long enough that the pool outlives a slow GPU stage between two CPU chunks -
# which is the whole reason this module exists - but not forever, so a run that
# has moved on to hours of captioning gives the interpreters back.
IDLE_TIMEOUT = 900


def _limit_worker():
    cap = int(WORKER_RSS_GB * 2 ** 30)
    # DATA, not AS: by the time clean runs again the parent has had CUDA up for
    # the embed/caption stages, and a fork inherits its tens of GB of *virtual*
    # mappings - an address-space limit would trip on those before allocating a
    # byte. RLIMIT_DATA counts the anonymous memory the arrays actually use.
    resource.setrlimit(resource.RLIMIT_DATA, (cap, cap))
    # below the desktop, the scrapers and llama-server's CPU threads: the pool
    # is sized to every core, so it is the one thing that should give way
    os.nice(5)


def pool():
    """The shared pool. loky spawns it once and hands the same one back.

    loky, not ProcessPoolExecutor: it never forks (forking a parent that has
    torch loaded from the embed stage deadlocked the workers before they ran a
    line), and it heals itself. A worker killed by the cgroup - or one that
    trips RLIMIT_DATA - used to break a persistent executor permanently, so
    this module carried its own detect-and-recreate; loky replaces the dead
    worker and the next call just works. Measured identical to the hand-rolled
    pool on reuse: 6 pids across 4 chunks either way, same overhead.
    """
    # One thread per worker for the libraries that start a pool per core. A job
    # is one image, so OpenBLAS's and OpenCV's 20 threads apiece were only
    # oversubscription - 39 threads a worker - and their stacks count against
    # RLIMIT_DATA: when the pool went to 14 on 2026-09-16, 13 workers segfaulted
    # in `import cv2` in the first minute, one of them logging OpenBLAS's
    # `pthread_create failed ... Resource temporarily unavailable`.
    from loky import get_reusable_executor  # here, not at the top: one3 imports util on Colab, which has no loky
    return get_reusable_executor(max_workers=WORKERS, initializer=_limit_worker,
                                 timeout=IDLE_TIMEOUT,
                                 env={"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                                      "OPENCV_FOR_THREADS_NUM": "1"})


# What the machine can spare *now*. The pipeline shares a desktop, a card and
# 93 GB with whatever else is running, and every size below used to be a
# constant picked on a quiet day: 14 workers, a 2.5 GB card reserve, a 64 GB
# wall. Three readings, one per resource, asked again at every chunk
# (docs/measured/throughput.md § 14hp).
_cpu = []


def _ours():
    """CPU seconds of this process and every child it still has."""
    import psutil
    me, n = psutil.Process(), 0.0
    for p in [me] + me.children(recursive=True):
        try:
            t = p.cpu_times()
            n += t.user + t.system
        except psutil.Error:
            pass
    return n


def cores(floor=2):
    """Cores nobody *else* is using, averaged since the last call.

    Our own work is counted back in, or a pool that had filled the machine
    would read it as full and shrink itself to the floor. Memoised for two
    seconds: `imap` asks per job.
    """
    import psutil
    now = time.monotonic()
    if _cpu and now - _cpu[0] < 2:
        return _cpu[3]
    t = psutil.cpu_times()
    # guest time is already inside user/nice on Linux, so `sum(t)` counted a
    # running VM (Strata) twice and the pool shrank for cores that were free
    busy = sum(t) - t.idle - t.iowait - getattr(t, "guest", 0) - getattr(t, "guest_nice", 0)
    ours, n = _ours(), os.cpu_count() or 2
    # a child that exited took its seconds with it, so `ours` can run
    # backwards and `others` over; the clamp is for that, one reading long
    others = ((busy - _cpu[1]) - (ours - _cpu[2])) / (now - _cpu[0]) if _cpu else 0
    _cpu[:] = now, busy, ours, max(floor, min(n, round(n - others)))
    return _cpu[3]


def ram_gb():
    """GB this process can still take: the machine's MemAvailable, or what is
    left under its cgroup's wall if that is nearer.

    The wall counts page cache, which the kernel gives back, so the cgroup's
    half is `memory.max` less anon and shmem rather than less `memory.current`.
    ponytail: the leaf cgroup only; a limit on a parent slice is not seen.
    """
    import psutil
    free = psutil.virtual_memory().available
    try:
        with open("/proc/self/cgroup") as f:
            cg = "/sys/fs/cgroup" + f.read().strip().rsplit("::", 1)[1]
        with open(cg + "/memory.max") as f:
            cap = f.read().strip()
        if cap != "max":
            with open(cg + "/memory.stat") as f:
                stat = dict(line.split() for line in f)
            free = min(free, int(cap) - int(stat["anon"]) - int(stat["shmem"]))
    except (OSError, KeyError, IndexError):
        pass
    return free / 2 ** 30


def vram_mb():
    """MB of card this process could have: what is free plus what torch holds.

    Our own caching allocator keeps VRAM between stages and would otherwise
    look like a third party - the pipeline waiting forever for itself. 0 with
    no card, so a stage that needs one reads as not fitting.
    """
    import torch
    if not torch.cuda.is_available():
        return 0
    return (torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved()) / 2 ** 20


def smi():
    """nvidia-smi's "util%, W, MiB" for the card, as it prints it; '' with none."""
    return subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,power.draw,memory.used",
                           "--format=csv,noheader,nounits"],
                          capture_output=True, text=True).stdout.strip()


def _many(fn, jobs):
    return [fn(j) for j in jobs]


def imap(fn, jobs, chunksize=1):
    """map(fn, jobs) across the shared pool, in order, with no more running
    at once than the machine has cores and GB for.

    A worker that dies still raises (TerminatedWorkerError), which the pipeline
    already treats as a retryable chunk - and the retry gets a working pool
    without this module doing anything about it.

    Not `pool().map`: that submits everything, so all WORKERS ran whatever
    else the box was doing. The pool keeps its size - resizing loky respawns
    interpreters - and the idle workers cost nothing but their RSS.
    RLIMIT_DATA is the wall for the one worker that outgrows the budget.
    """
    ex, futs = pool(), deque()
    jobs = iter(jobs)
    while chunk := list(itertools.islice(jobs, chunksize)):
        # Half the pool is the floor on the CPU side, and RAM can still take it
        # lower. Giving way to the last idle core read well and measured badly:
        # beside 12 busy loops `clean` ran 26.5 rows/s with a floor of two
        # against 58.2 not giving way at all, and beside 20 it ran 4.8 against
        # 36.8 (§ 14hp) - on a full machine there is no idle core to wait for,
        # and the workers' nice 5 is already what yields to the desktop.
        # Two workers a GB: 14 of them were 4.07 GB of PSS in the running
        # pipeline, 0.29 apiece. At one a GB a pipeline with 20 GB of machine
        # left ran `clean` on two workers, 17.1 rows/s. An overshoot is a kill
        # contained to the scope and one chunk redone.
        room = min(max(WORKERS // 2, min(WORKERS, cores())), max(2, int(ram_gb() * 2)))
        while sum(not f.done() for f in futs) >= room:
            yield from futs.popleft().result()
        futs.append(ex.submit(_many, fn, chunk))
    while futs:
        yield from futs.popleft().result()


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


def urlopen_retry(req, timeout=300, waits=(120, 120, 0)):
    """urlopen, but a 502 waits and is retried; the response body is returned.

    llama-swap answers 502 for two different pauses, and both are recoverable.
    It 502s for the whole time it takes to load a model rather than holding the
    request, and attrs unloads at the end of every chunk - so the first call of
    each chunk lands in that window and a whole chunk of 30 came back 502 (60s
    was not enough to cover the load; 120s is). It also 502s when the upstream
    llama.cpp dies, which it restarts on the next request: on 2026-09-02
    `<qwen3-vl> upstream process exited unexpectedly` took a 37h caption pass
    down 10,334 images in, because this retry lived in attrs and caption called
    urlopen directly. Two waits, not one, because an unattended corpus pass is
    worth four minutes of insurance. A real outage still raises on the last
    wait, and the row then stays pending like any other failure.
    """
    for wait in waits:
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code != 502 or not wait:
                raise
            time.sleep(wait)


def device(fallback=True):
    """Where torch work runs: `PAD_DEVICE`, else the card if there is one.

    With `fallback`, a card that cannot even hand out a context - full, because
    a caption job holds it - answers "cpu" rather than the "cuda" that
    `is_available()` still reports. Two tests in the offline suite died of
    `CUDA error: out of memory` in `cuDevicePrimaryCtxRetain` whenever the
    pipeline was up, which is the one time the dev loop has to work. The stage
    models (`embed`, `caption`) pass False: a GPU lane quietly running on the
    CPU looks alive at a fraction of its rate, and failing is the better signal.
    """
    import torch
    want = os.environ.get("PAD_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    if want != "cuda" or not fallback:
        return want
    try:
        torch.empty(1, device="cuda")
        return "cuda"
    except (torch.AcceleratorError, RuntimeError) as e:
        print(f"  device: {e.__class__.__name__} on cuda, falling back to cpu", flush=True)
        return "cpu"


def amp_dtype(dev="cuda"):
    """The autocast dtype for `dev`: bf16 where the card has it natively (sm80+, and the CPU), fp16 below.

    A pre-Ampere card emulates bf16 at a tenth of its fp16 rate - a T4 does 2.1 TFLOP/s of bf16 matmul against
    21.5 fp16 and 3.7 fp32 (probes/amp_bench.py) - and `is_bf16_supported()` says True there because it counts
    the emulation. fp16 needs a GradScaler in training (`torch.amp.GradScaler(enabled=dt == torch.float16)`).
    """
    import torch
    if str(dev).split(":")[0] != "cuda":
        return torch.bfloat16
    return torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16


def ci(k, n, conf=0.95):
    """(lo, hi) of the exact (Clopper-Pearson) interval on k/n, as floats, or
    (None, None) for n=0.

    The house instrument for a proportion: a precision quoted without one is
    the non-result CLAUDE.md bans. Floats because scipy hands back np.float64
    and json.dumps, which the review pages feed, refuses it.
    """
    if not n:
        return None, None
    # the beta quantiles binomtest's `proportion_ci` is built on, called
    # directly: binomtest also computes a p-value nobody reads, 2.5ms a call
    # against 0.05ms, and /label's tally asks for ~800 of these every five
    # answers (1.2s, § 14gs). Identical to binomtest's to the last digit.
    from scipy.stats import beta
    k, n, a = int(k), int(n), (1 - conf) / 2
    lo = beta.ppf(a, k, n - k + 1) if k else 0.0
    hi = beta.ppf(1 - a, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi)


def boot(fn, *cols, n=2000, seed=0):
    """(lo, hi) of the 95% percentile bootstrap of fn(*cols), resampling rows
    together - paired, because the columns are scores of one item, and
    resampling them apart would understate the correlation and widen every
    interval. A resample fn refuses with ValueError (one class left) is skipped.

    Not `scipy.stats.bootstrap`: its resampling draws a different stream, and
    the intervals `verify.ci` and `pad evals` already published were drawn by
    exactly this one - `n` draws of `integers(0, len, len)` off one seeded
    Generator, the same stream as the (n, len) matrix `verify.ci` drew.
    """
    import numpy as np
    rng = np.random.default_rng(seed)
    m, got = len(cols[0]), []
    for _ in range(n):
        i = rng.integers(0, m, m)
        try:
            got.append(fn(*(c[i] for c in cols)))
        except ValueError:
            pass
    lo, hi = np.quantile(got, [0.025, 0.975])
    return float(lo), float(hi)
