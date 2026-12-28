"""Run with LAMP_emb on PYTHONPATH. No integral caching."""
import multiprocessing as mp
from time import perf_counter
import numpy as np
from pyscf import gto, lib
from src.AIMP3_DMET_SCEI import get_jk


def partial_jk(args):
    mol, sites, density, threads = args
    lib.num_threads(threads)
    return get_jk(mol, 1, [sites], [density])


def benchmark(mol, sites, density, workers, threads):
    start = perf_counter()
    if workers == 1:
        result = partial_jk((mol, sites, density, threads))
    else:
        jobs = [(mol, sites[i::workers], density, threads) for i in range(workers)]
        with mp.get_context('spawn').Pool(workers) as pool:
            result = np.sum(pool.map(partial_jk, jobs), axis=0)
    return np.asarray(result), perf_counter() - start


if __name__ == '__main__':
    mol = gto.M(atom='O 0 0 0; H 0 1 0; H 0 0 1', basis='ccpvtz')
    sites = [gto.M(atom=[('F', (3+i*.1, 1, 0))], charge=-1, basis='ccpvdz')
             for i in range(160)]
    density = sites[0].RHF().get_init_guess()
    reference = None
    for workers in (1, 2, 4):
        for repeat in range(2):
            jk, elapsed = benchmark(mol, sites, density, workers, 4//workers)
            if reference is None:
                reference = jk
            print(workers, elapsed, np.max(abs(reference-jk)), flush=True)
            np.testing.assert_allclose(jk, reference, atol=1e-10, rtol=0)
