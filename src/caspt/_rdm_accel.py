"""Optional native 4-RDM postprocessing and direct Fock-contracted 4-RDM.

Build the native helper with: python -m caspt._rdm_accel
"""
import ctypes
import functools
from pathlib import Path
import numpy as np
from pyscf import fci


@functools.lru_cache(maxsize=1)
def _native_library():
    path = Path(__file__).with_name('_rdm_native.so')
    if not path.exists():
        raise RuntimeError('Build optional RDM helper with: python -m caspt._rdm_accel')
    library = ctypes.CDLL(str(path))
    ptr = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
    library.complete4.argtypes = [ctypes.c_int, ptr, ptr]
    library.complete4.restype = ctypes.c_int
    library.reorder4.argtypes = [ctypes.c_int, ptr, ptr, ptr, ptr]
    return library


def make_rdm1234_compiled(ci, norb, nelec):
    from pyscf.fci import rdm, cistring
    library = _native_library()
    bra = np.asarray(ci, dtype=float, order='C')
    na_e, nb_e = fci.addons._unpack_nelec(nelec)
    la = cistring.gen_linkstr_index(range(norb), na_e)
    lb = cistring.gen_linkstr_index(range(norb), nb_e)
    arrays = [np.empty((norb,)*(2*k)) for k in range(1, 5)]
    args = [x.ctypes.data_as(ctypes.c_void_p) for x in arrays]
    rdm.librdm.FCIrdm4_drv(rdm.librdm.FCI4pdm_kern_sf, *args,
        bra.ctypes.data_as(ctypes.c_void_p), bra.ctypes.data_as(ctypes.c_void_p),
        *[ctypes.c_int(x) for x in (norb, la.shape[0], lb.shape[0], la.shape[1], lb.shape[1])],
        la.ctypes.data_as(ctypes.c_void_p), lb.ctypes.data_as(ctypes.c_void_p))
    d1, d2, d3, d4 = arrays
    rdm._complete_dm3_(d2, d3)
    if library.complete4(norb, d3, d4):
        raise MemoryError('Native 4-RDM scratch allocation failed')
    d1, d2, d3 = rdm.reorder_dm123(d1.T, d2, d3, inplace=True)
    library.reorder4(norb, np.ascontiguousarray(d1), d2, d3, d4)
    return d1, d2, d3, d4


class ContractedRDM4:
    """Only the rank-six Fock contraction, never an explicit rank-eight RDM."""
    def __init__(self, value):
        self.value = value


def contracted_rdm4(ci, norb, nelec, energies, grouped_dm3):
    # O3 F = contracted Gamma4 + (e_r+e_u+e_x) Gamma3, for diagonal F.
    fci_fock = fci.direct_spin1.contract_1e(np.diag(energies), ci, norb, nelec)
    transition = fci.rdm.reorder_dm123(*fci.rdm.make_dm123(
        'FCI3pdm_kern_sf', ci, fci_fock, norb, nelec), inplace=True)[2]
    result = transition.transpose(0, 2, 4, 1, 3, 5).copy()
    for axis in (3, 4, 5):
        shape = [1]*6
        shape[axis] = norb
        result -= energies.reshape(shape)*grouped_dm3
    return ContractedRDM4(result)


if __name__ == '__main__':
    import subprocess
    source = Path(__file__).with_suffix('.c')
    subprocess.run(['cc', '-O3', '-shared', '-fPIC', str(source), '-o',
                    str(source.with_name('_rdm_native.so'))], check=True)
