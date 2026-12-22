"""Wall-clock and worker-memory limits for AutoPrognosis searches."""

from __future__ import annotations

import math
import os
import pickle
from concurrent.futures import wait
from numbers import Real
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from joblib.externals.loky import ProcessPoolExecutor
from threadpoolctl import threadpool_limits


def _run_search(estimator, data, deadline, path):
    # The directory is private to this fit. An interrupted write must never
    # replace the last validated pipeline with a partially written pickle.
    def checkpoint(state):
        pending = path.with_suffix(".tmp")
        with pending.open("wb") as out:
            pickle.dump(state, out, protocol=pickle.HIGHEST_PROTOCOL)
        pending.replace(path)

    with threadpool_limits(limits=1):
        estimator._fit(
            *data, deadline=deadline, checkpoint=checkpoint if deadline is not None else None
        )
    return {key: value for key, value in vars(estimator).items() if key.endswith("_")}


def fit_with_limits(estimator, data, time_limit, memory_limit, started):
    """Run native search in isolation so even an unresponsive third-party fit can stop."""
    for name, value in (("time_limit", time_limit), ("memory_limit", memory_limit)):
        if value is not None and (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError(f"{name} must be finite and nonnegative or None")
    if memory_limit == 0:
        raise MemoryError("No memory available for AutoPrognosis")
    deadline = None
    if time_limit is not None:
        # Include worker startup, final refits and result transport in the limit.
        reserve = min(3.0, max(0.2, 0.05 * time_limit))
        deadline = started + time_limit - reserve
        if monotonic() >= deadline:
            raise TimeoutError("No time left to fit a pipeline")

    env = dict.fromkeys(
        ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"),
        "1",
    )
    with TemporaryDirectory(prefix="autoprognosis-") as folder:
        path = Path(folder) / "incumbent"
        pool = ProcessPoolExecutor(max_workers=1, env=env)
        job = None
        try:
            worker = None
            if memory_limit is not None:
                from psutil import Process

                job = pool.submit(os.getpid)
                timeout = None if deadline is None else max(0, deadline - monotonic())
                worker = Process(job.result(timeout=timeout))
                if worker.memory_info().rss > memory_limit * 1e9:
                    raise MemoryError("AutoPrognosis exceeded its memory budget")
            job = pool.submit(_run_search, estimator, data, deadline, path)
            while not job.done():
                if worker is not None and worker.memory_info().rss > memory_limit * 1e9:
                    raise MemoryError("AutoPrognosis exceeded its memory budget")
                remaining = None if deadline is None else deadline - monotonic()
                if remaining is not None and remaining <= 0:
                    break
                if worker is not None:
                    remaining = min(0.05, remaining) if remaining is not None else 0.05
                wait([job], timeout=remaining)
            if job.done():
                return job.result()
        finally:
            running = job is not None and not job.cancel() and not job.done()
            pool.shutdown(wait=True, kill_workers=running)

        if not path.exists():
            raise TimeoutError("AutoPrognosis could not validate and refit a pipeline in time")
        with path.open("rb") as saved:
            return pickle.load(saved)
