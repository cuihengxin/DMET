"""Packed real DF factors shared by SCF and orbital optimization."""


def release(df):
    df.__dict__.pop("_aimp_packed", None)


def packed_blocks(df, batch, cache_allowed=True):
    import cupy as cp
    import numpy as np

    source = df._cderi
    # Only cache in-memory objects. Files may be overwritten at the same path.
    if not cache_allowed or not isinstance(source, np.ndarray) or source.ndim != 2 or source.dtype != np.float64:
        release(df)
        for block in df.loop(blksize=batch):
            yield cp.asarray(block, order="C")
        return

    device = cp.cuda.runtime.getDevice()
    cache = getattr(df, "_aimp_packed", None)
    if cache is not None and (cache[0] is not source or cache[1] != device):
        release(df)
        cache = None
    if cache is None:
        pool = cp.get_default_memory_pool()
        free, total = cp.cuda.runtime.memGetInfo()
        free += pool.free_bytes()
        if pool.get_limit():
            free = min(free, pool.get_limit() - pool.used_bytes())
        if source.nbytes < min(free * .55, free - max(512*2**20, total*.15)):
            try:
                data = cp.asarray(source, order="C")
                cp.cuda.get_current_stream().synchronize()
                cache = df._aimp_packed = (source, device, data)
            except (cp.cuda.memory.OutOfMemoryError, cp.cuda.runtime.CUDARuntimeError) as exc:
                if getattr(exc, "status", 2) != 2:
                    raise
    data = source if cache is None else cache[2]
    for start in range(0, len(data), batch):
        yield cp.asarray(data[start:start+batch], order="C")
