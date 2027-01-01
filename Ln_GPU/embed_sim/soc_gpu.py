"""Full two-electron SOC. CUDA Hermite integrals or streamed libcint, FP64 J/K."""
import os
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter

import numpy as np
from pyscf import gto, lib


@lru_cache(None)
def _driver():
    # Use the same libcint function and optimizer as the loaded PySCF.
    source = Path(__file__).with_suffix('.c')
    with tempfile.TemporaryDirectory() as folder:
        shared = str(Path(folder) / 'soc.so')
        subprocess.run(['cc', '-O3', '-fopenmp', '-shared', '-fPIC', str(source),
                        '-o', shared], check=True)
        fill = ct.CDLL(shared).soc_fill
    ptr = ct.c_void_p
    fill.argtypes = [ptr, ptr, ptr, ct.c_int, ptr, ct.c_int, ptr, ptr,
                     ptr, ct.c_int, ct.c_int, ptr, ct.c_int]
    fill.restype = ct.c_int
    return fill


def _batches(loc, capacity):
    pairs, rows = [], []
    for i, di in enumerate(np.diff(loc)):
        for j in range(i+1):
            if i == j:
                a, b = np.tril_indices(di, -1)
            else:
                a, b = np.indices((di, loc[j+1]-loc[j])).reshape(2, -1)
            if len(a) == 0:
                continue
            if rows and len(rows) + len(a) > capacity:
                yield np.asarray(pairs, np.int32), np.asarray(rows, np.int32)
                pairs, rows = [], []
            pairs.append((i, j, len(rows)))
            rows.extend(zip(a+loc[i], b+loc[j]))
    if rows:
        yield np.asarray(pairs, np.int32), np.asarray(rows, np.int32)


# T_ij,kl = -T_ji,kl = T_ij,lk. Each thread handles one (component,ij,l).
# For symmetric D, K2 = -K1.T. For general D use the transposed density too.
_EXCHANGE = r"""
extern "C" __global__ void exchange(const double *t, const int *pairs,
    const double *dm, double *out, int n, int rows, long long nk) {
    int p = blockIdx.y;
    int x = blockIdx.z;
    int l = blockIdx.x * blockDim.x + threadIdx.x;
    if (l >= n) return;
    int i = pairs[2*p], j = pairs[2*p+1];
    const double *row = t + (x*rows+p)*nk;
    double ki = 0., kj = 0.;
    for (int k = 0; k < n; ++k) {
        long long hi = max(k,l);
        double val = row[hi*(hi+1)/2 + min(k,l)];
        ki += val * dm[j*n+k];
        kj -= val * dm[i*n+k];
    }
    atomicAdd(out + (x*n+i)*n+l, ki);
    atomicAdd(out + (x*n+j)*n+l, kj);
}
"""


def full_soc_jk(mol, dm, batch_mb=384):
    import cupy as cp

    start = perf_counter()
    n = mol.nao
    if dm.shape != (n, n) or np.iscomplexobj(dm):
        raise ValueError('Full GPU SOC requires a real AO density matrix')
    dm = np.ascontiguousarray(dm, dtype=np.float64)
    # AIMP_SOC=hybrid selects the libcint/CUDA comparison path.
    if os.getenv('AIMP_SOC', 'gpu') != 'hybrid' and mol.omega == 0:
        from .soc_md import _device_integrals
        if max(mol._bas[:,gto.ANG_OF],default=0) <= 4:
            try:
                return _device_integrals(mol, dm)
            except (cp.cuda.memory.OutOfMemoryError, MemoryError) as error:
                print('SOC CUDA memory limit, using streamed libcint integrals:',error,flush=True)
    loc = np.ascontiguousarray(mol.ao_loc_nr(), dtype=np.int32)
    name = mol._add_suffix('int2e_p1vxp1')
    atm = np.ascontiguousarray(mol._atm, dtype=np.int32)
    bas = np.ascontiguousarray(mol._bas, dtype=np.int32)
    env = np.ascontiguousarray(mol._env, dtype=np.float64)
    opt = gto.moleintor.make_cintopt(atm, bas, env, name)
    integral = getattr(gto.moleintor.libcgto, name)
    fill = _driver()
    threads = lib.num_threads()
    nk = n*(n+1)//2
    capacity = min(65535, max(1, int(batch_mb*2**20)//(24*nk)))
    density = cp.asarray(dm)
    k, l = cp.tril_indices(n)
    weights = density[k,l] + cp.where(k == l, 0., density[l,k])
    densities = [density]
    if not np.array_equal(dm, dm.T):
        densities.append(cp.ascontiguousarray(density.T))
    vj = cp.zeros((3,n,n), dtype=cp.float64)
    exchanges = [cp.zeros_like(vj) for _ in densities]
    exchange = cp.RawKernel(_EXCHANGE, 'exchange')
    stream = cp.cuda.get_current_stream()
    stream.synchronize()
    generated = transferred = contracted = 0.
    buffer = None
    for shells, indices in _batches(loc, capacity):
        rows = len(indices)
        if buffer is None or buffer.shape[1] < rows:
            buffer = np.empty((3, max(rows, min(capacity, n*(n-1)//2)), nk))
        packed = buffer.ravel()[:3*rows*nk].reshape(3,rows,nk)
        begin = perf_counter()
        status = fill(integral, opt, atm.ctypes.data, mol.natm, bas.ctypes.data,
                      mol.nbas, env.ctypes.data, loc.ctypes.data, shells.ctypes.data,
                      len(shells), rows, packed.ctypes.data, threads)
        if status:
            raise MemoryError('libcint SOC workspace allocation failed')
        ready = perf_counter()
        block = cp.asarray(packed)
        pairs = cp.asarray(indices)
        stream.synchronize()
        copied = perf_counter()
        i, j = pairs.T
        values = (block.reshape(3*rows,nk) @ weights).reshape(3,rows)
        vj[:,i,j] = values
        vj[:,j,i] = -values
        for d, out in zip(densities, exchanges):
            exchange(((n+127)//128, rows, 3), (128,),
                     (block, pairs, d, out, np.int32(n), np.int32(rows), np.int64(nk)))
        stream.synchronize()
        generated += ready - begin
        transferred += copied - ready
        contracted += perf_counter() - copied
        del block
    vk = exchanges[0].get()
    vk2 = -exchanges[-1].get().transpose(0,2,1)
    result = vj.get(), vk, vk2
    print(f'Full SOC nao={n} threads={threads} libcint={generated:.3f}s '
          f'H2D={transferred:.3f}s GPU JK={contracted:.3f}s '
          f'total={perf_counter()-start:.3f}s', flush=True)
    return result


def amfi_blocks(packed, density):
    """Contract atom-local SOC integrals in tiles over the first AO."""
    import cupy as cp
    n = len(density)
    dm = cp.asarray(density)
    packed = packed.reshape(3, n, n, -1)
    i, j = cp.indices((n, n))
    hi = cp.maximum(i, j)
    index = hi * (hi + 1) // 2 + cp.minimum(i, j)
    tile = max(1, (128 << 20) // (24 * n**3))
    vj = cp.empty((3, n, n), dtype=cp.result_type(dm, packed.dtype))
    vk = cp.empty_like(vj)
    vk2 = cp.zeros_like(vj)
    for start in range(0, n, tile):
        block = slice(start, start + tile)
        eri = cp.asarray(packed[:, block])[:, :, :, index]
        vj[:, block] = cp.einsum('xijkl,kl->xij', eri, dm)
        vk[:, block] = cp.einsum('xijkl,jk->xil', eri, dm)
        vk2 += cp.einsum('xijkl,li->xkj', eri, dm[:, block])
    return tuple(cp.asnumpy(v) for v in (vj, vk, vk2))


def soc_eigh(matrix):
    import cupy as cp
    values, vectors = cp.linalg.eigh(cp.asarray(matrix))
    return cp.asnumpy(values), cp.asnumpy(vectors)
