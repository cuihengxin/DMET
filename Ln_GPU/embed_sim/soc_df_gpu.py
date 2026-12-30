"""CPU libcint three-centre integrals, CUDA DF metric and SOC contractions."""
from tempfile import TemporaryFile
from time import perf_counter

import numpy as np
from pyscf import df, gto, lib
from pyscf.df import outcore


def df_soc_gpu(mol, density, auxbasis=None):
    import cupy as cp

    def stamp():
        cp.cuda.get_current_stream().synchronize()
        return perf_counter()

    def run(storage):
        try:
            return _run(mol, density, auxbasis, storage, stamp)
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


def _run(mol, density, auxbasis, storage, stamp):
    import cupy as cp
    from cupyx.scipy.linalg import solve_triangular

    t0 = stamp()
    aux = df.addons.make_auxmol(mol, auxbasis)
    metric = aux.intor('int2c2e', hermi=1)
    from cupyx import errstate
    with errstate(linalg='raise'):
        try:
            lower = cp.linalg.cholesky(cp.asarray(metric))
            projector = None
            rank = aux.nao
        except np.linalg.LinAlgError:
            projector = cp.asarray(outcore._eig_decompose(aux, metric, 1e-7))
            rank = len(projector)
    n = mol.nao
    pairs = n * (n + 1) // 2
    dm = cp.asarray(density)
    symmetric = np.array_equal(density, density.T)
    j, k, k2 = cp.zeros((3, 3, n, n), dtype=cp.result_type(dm, float))
    free = cp.cuda.runtime.memGetInfo()[0]
    pool = cp.get_default_memory_pool()
    if pool.get_limit():
        free = min(free, max(0, pool.get_limit() - pool.total_bytes()))
    size = 4 * pairs * rank * 8
    device = storage == 'auto' and size < free * .70
    budget = min(2**30, int((free - (size if device else 0)) * .35))
    rows = max(1, budget // (8 * aux.nao * 6))
    batch = max(1, min(128, budget // (n * n * 8 * 12)))
    print("DF SOC CUDA rank", rank, "batch", batch, "storage",
          "GPU" if device else "host", flush=True)
    timings = dict(integrals=0., transfer=0., fit=0., contraction=0.)
    with TemporaryFile(dir=lib.param.TMPDIR) as tmp:
        shape = (4, rank, pairs)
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

        # Have libcint fill one reusable page-locked buffer directly.
        # PySCF's combined shell list indexes auxiliary shells after the AO shells.
        ranges = list(outcore._guess_shell_ranges(mol, rows, 's2ij'))
        env = gto.conc_env(mol._atm, mol._bas, mol._env, aux._atm, aux._bas, aux._env)
        try:
            buffer = cp.cuda.alloc_pinned_memory(24 * aux.nao * max(r[2] for r in ranges))
        except (MemoryError, cp.cuda.runtime.CUDARuntimeError) as exc:
            if getattr(exc, 'status', 2) != 2:
                raise
            buffer = None
        for label, comp, offset in [('int3c2e', 1, 0), ('int3c2e_pvxp1', 3, 1)]:
            start = 0
            for lo, hi, count in ranges:
                t = stamp()
                shells = (lo, hi, 0, mol.nbas, mol.nbas, mol.nbas + aux.nbas)
                raw = gto.moleintor.getints3c(mol._add_suffix(label), *env,
                                              shls_slice=shells, comp=comp,
                                              aosym='s2ij', out=buffer)
                timings['integrals'] += stamp() - t
                def fit_columns(a, b):
                    for axis, part in enumerate(raw.reshape(comp, count, aux.nao)):
                        fit(part[a:b], factors[offset+axis, :, start+a:start+b])
                tiles(count, rows, fit_columns)
                start += count
                del raw
            print(label, timings, flush=True)

        del buffer
        i, jcol = cp.tril_indices(n)
        def unpack(packed, sign):
            full = cp.empty((len(packed), n, n))
            full[:, i, jcol] = packed
            full[:, jcol, i] = sign * packed
            return full

        def contract(start, stop):
            t = stamp()
            block = cp.asarray(factors[:, start:stop])
            timings['transfer'] += stamp() - t
            t = stamp()
            coul = unpack(block[0], 1)
            weights = coul.reshape(len(coul), -1) @ dm.ravel()
            right = (dm @ coul).reshape(-1, n)
            # Commit only after the full tile succeeds to avoid double counting.
            dj, dk, dk2 = cp.zeros((3, 3, n, n), dtype=j.dtype)
            for axis in range(3):
                soc = unpack(block[axis+1], -1)
                dj[axis] = (weights @ soc.reshape(len(coul), -1)).reshape(n, n)
                dk[axis] = soc.transpose(1, 0, 2).reshape(n, -1) @ right
                if not symmetric:
                    dk2[axis] = coul.reshape(-1, n).T @ (dm @ soc).reshape(-1, n)
            cp.add(j, dj, out=j)
            cp.add(k, dk, out=k)
            cp.add(k2, dk2, out=k2)
            timings['contraction'] += stamp() - t

        tiles(rank, batch, contract)
    if symmetric:
        k2 = -k.transpose(0, 2, 1)
    result = j.get(), k.get(), k2.get()
    print("DF SOC CUDA seconds", timings, "total", stamp()-t0, flush=True)
    return result
