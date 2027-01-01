"""Packed real DF factors shared by SCF and orbital optimization."""


from threading import Lock

_cache_lock = Lock()


def release(df):
    with _cache_lock:
        df.__dict__.pop("_aimp_packed", None)


def _cached(df, source, device, cp):
    with _cache_lock:
        entries = df.__dict__.setdefault("_aimp_packed", {})
        if device in entries and entries[device][0] is source:
            return entries[device][1]
        entries.pop(device, None)
        pool = cp.get_default_memory_pool()
        free, total = cp.cuda.runtime.memGetInfo()
        free += pool.free_bytes()
        if pool.get_limit():
            free = min(free, pool.get_limit() - pool.used_bytes())
        if source.nbytes < min(free * .55, free - max(512*2**20, total*.15)):
            try:
                data = cp.asarray(source, order="C")
                cp.cuda.get_current_stream().synchronize()
                entries[device] = (source, data)
                return data
            except (cp.cuda.memory.OutOfMemoryError, cp.cuda.runtime.CUDARuntimeError) as exc:
                if getattr(exc, "status", 2) != 2:
                    raise
        return source


def packed_blocks(df, batch, cache_allowed=True):
    import cupy as cp
    import numpy as np

    source = df._cderi
    # Only cache in-memory objects. Files may be overwritten at the same path.
    if not cache_allowed or not isinstance(source, np.ndarray) or source.ndim != 2 or source.dtype != np.float64:
        if cache_allowed:
            release(df)
        for block in df.loop(blksize=batch):
            yield cp.asarray(block, order="C")
        return

    data = _cached(df, source, cp.cuda.runtime.getDevice(), cp)
    for start in range(0, len(data), batch):
        yield cp.asarray(data[start:start+batch], order="C")
