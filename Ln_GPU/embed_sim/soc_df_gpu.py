"""CPU libcint three-centre integrals, CUDA DF metric and SOC contractions."""
import os
from tempfile import TemporaryFile
from time import perf_counter

import numpy as np
from pyscf import df, gto, lib
from pyscf.df import outcore


def df_soc_gpu(mol, density, auxbasis=None, with_df=None):
    import cupy as cp

    profile = os.getenv("AIMP_SOC_PROFILE") == "1"

    def stamp():
        if not profile:
            return 0.0
        cp.cuda.get_current_stream().synchronize()
        return perf_counter()


    def run(storage):
        try:
            return _run(mol, density, auxbasis, storage, stamp, with_df, profile)
        except (cp.cuda.memory.OutOfMemoryError, cp.cuda.runtime.CUDARuntimeError) as exc:
            if getattr(exc, 'status', 2) != 2:
                raise
        # Release traceback references before retrying with less device storage.
        cp.get_default_memory_pool().free_all_blocks()

    result = run("auto")
    if result is None:
        print("DF SOC CUDA memory pressure: retry with host factors", flush=True)
        result = run("host")
    if result is None:
        print("DF SOC minimum CUDA tile unavailable, using CPU DF", flush=True)
        from .siso import df_soc_jk
        return df_soc_jk(mol, density, auxbasis)
    return result


def _run(mol, density, auxbasis, storage, stamp, with_df, profile):
    import cupy as cp
    from cupyx.scipy.linalg import solve_triangular

    cp.cuda.get_current_stream().synchronize()
    t0 = perf_counter()
    aux = df.addons.make_auxmol(mol, auxbasis)
    metric = aux.intor('int2c2e', hermi=1)
    from cupyx import errstate
    with errstate(linalg='raise'):
        try:
            lower = cp.linalg.cholesky(cp.asarray(metric))
            projector = None
            rank = aux.nao
        except np.linalg.LinAlgError:
            lower = None
            projector = cp.asarray(outcore._eig_decompose(aux, metric, 1e-7))
            rank = len(projector)
    n = mol.nao
    pairs = n * (n + 1) // 2
    dm = cp.asarray(density)
    symmetric = np.array_equal(density, density.T)
    j, k = cp.zeros((2, 3, n, n), dtype=cp.result_type(dm, float))
    if not symmetric:
        k2 = cp.zeros_like(k)
    pool = cp.get_default_memory_pool()
    free = cp.cuda.runtime.memGetInfo()[0] + pool.free_bytes()
    if pool.get_limit():
        free = min(free, max(0, pool.get_limit() - pool.used_bytes()))
    size = pairs * aux.nao * 8
    device = storage == 'auto' and size < free * .70
    budget = min(2**30, int((free - (size if device else 0)) * .35))
    rows = max(1, budget // (8 * aux.nao * 6))
    batch = max(1, min(128, budget // (n * n * 8 * 12)))
    print("DF SOC CUDA rank", rank, "batch", batch, "storage",
          "GPU" if device else "host", flush=True)
    timings = dict(integrals=0., transfer=0., fit=0., contraction=0.)
    with TemporaryFile(dir=lib.param.TMPDIR) as tmp:
        shape = (aux.nao, pairs)
        factors = cp.empty(shape) if device else np.memmap(tmp, mode='w+', shape=shape, dtype='float64')
        def fit(part, target):
            t = stamp()
            # libcint returns Fortran (pair, aux). Copy contiguous bytes first.
            rhs = cp.asfortranarray(cp.asarray(part.T, order='C'))
            timings['transfer'] += stamp() - t
            t = stamp()
            if projector is None:
                value = solve_triangular(lower, rhs, lower=True, overwrite_b=True)
            else:
                value = projector @ rhs
            # Apply the inverse metric to the scalar Coulomb integral only.
            if projector is None:
                value = solve_triangular(lower, value, lower=True, trans="T", overwrite_b=True)
            else:
                value = projector.T @ value
            timings['fit'] += stamp() - t
            t = stamp()
            if device:
                target[:] = value
            else:
                target[:] = value.get()
            timings['transfer'] += stamp() - t

        def tiles(total, width, process):
            start = 0
            while start < total:
                stop = min(start + width, total)
                try:
                    process(start, stop)
                except (cp.cuda.memory.OutOfMemoryError, cp.cuda.runtime.CUDARuntimeError) as exc:
                    if getattr(exc, 'status', 2) != 2 or stop-start == 1:
                        raise
                    width = (stop-start)//2
                    print('DF SOC retry', process.__name__, start, 'width', width, flush=True)
                    continue
                start = stop

        env = gto.conc_env(mol._atm, mol._bas, mol._env, aux._atm, aux._bas, aux._env)
        # Only PySCF in-core, full-rank CD factors from the same auxiliary
        # functions can be unwhitened using the transpose triangular solve.
        source = getattr(with_df, "_cderi", None)
        other = getattr(with_df, "auxmol", None)
        reuse = (projector is None and type(with_df) is df.DF and with_df.mol is mol
                 and isinstance(source, np.ndarray) and source.shape == shape
                 and source.dtype == np.float64 and other is not None
                 and other.cart == aux.cart and np.array_equal(other._bas, aux._bas)
                 and np.array_equal(other._atm, aux._atm)
                 and np.array_equal(other._env, aux._env))
        if reuse:
            def restore(a, b):
                rhs = cp.array(source[:, a:b], order="F", copy=True)
                value = solve_triangular(lower, rhs, lower=True, trans="T", overwrite_b=True)
                factors[:, a:b] = value if device else value.get()
            tiles(pairs, rows, restore)
        else:
            start = 0
            for lo, hi, count in outcore._guess_shell_ranges(mol, rows, 's2ij'):
                t = stamp()
                shells = (lo, hi, 0, mol.nbas, mol.nbas, mol.nbas + aux.nbas)
                raw = gto.moleintor.getints3c(mol._add_suffix('int3c2e'), *env,
                                              shls_slice=shells, comp=1, aosym='s2ij')
                timings['integrals'] += stamp() - t
                def fit_columns(a, b):
                    fit(raw[a:b], factors[:, start+a:start+b])
                tiles(count, rows, fit_columns)
                start += count
                del raw
        del lower, projector, metric
        loc = aux.ao_loc_nr()
        i, jcol = cp.tril_indices(n)
        def unpack(packed, sign):
            full = cp.empty((len(packed), n, n))
            full[:, i, jcol] = packed
            full[:, jcol, i] = sign * packed
            return full

        def contract(start, stop):
            t = stamp()
            lo, hi = np.searchsorted(loc, [start, stop])
            shells = (0, mol.nbas, 0, mol.nbas, mol.nbas+int(lo), mol.nbas+int(hi))
            raw = gto.moleintor.getints3c(mol._add_suffix('int3c2e_pvxp1'), *env,
                                          shls_slice=shells, comp=3, aosym='s2ij')
            timings['integrals'] += stamp() - t
            t = stamp()
            block = cp.asarray(factors[start:stop])
            parts = cp.asarray(raw.transpose(0, 2, 1), order='C')
            timings['transfer'] += stamp() - t
            t = stamp()
            coul = unpack(block, 1)
            weights = coul.reshape(len(coul), -1) @ dm.ravel()
            right = (dm @ coul).reshape(-1, n)
            # Commit only after the full tile succeeds to avoid double counting.
            dj, dk = cp.zeros((2, 3, n, n), dtype=j.dtype)
            if not symmetric:
                dk2 = cp.zeros_like(k)
            for axis in range(3):
                soc = unpack(parts[axis], -1)
                dj[axis] = (weights @ soc.reshape(len(coul), -1)).reshape(n, n)
                dk[axis] = soc.transpose(1, 0, 2).reshape(n, -1) @ right
                if not symmetric:
                    dk2[axis] = coul.reshape(-1, n).T @ (dm @ soc).reshape(-1, n)
            cp.add(j, dj, out=j)
            cp.add(k, dk, out=k)
            if not symmetric:
                cp.add(k2, dk2, out=k2)
            timings['contraction'] += stamp() - t

        # libcint requires whole auxiliary shells, including on retry.
        lo = 0
        while lo < aux.nbas:
            hi = max(lo+1, int(np.searchsorted(loc, loc[lo]+batch, side="right"))-1)
            try:
                contract(int(loc[lo]), int(loc[hi]))
            except (cp.cuda.memory.OutOfMemoryError, cp.cuda.runtime.CUDARuntimeError) as exc:
                if getattr(exc, 'status', 2) != 2 or hi == lo+1:
                    raise
                batch = max(1, (int(loc[hi])-int(loc[lo]))//2)
            else:
                lo = hi
                continue
            pool.free_all_blocks()
    if symmetric:
        k2 = -k.transpose(0, 2, 1)
    result = j.get(), k.get(), k2.get()
    print("DF SOC CUDA seconds", timings if profile else "", "total", perf_counter()-t0, flush=True)
    return result
