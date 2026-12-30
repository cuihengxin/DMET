"""FP64 GPU second half of PySCF SC-NEVPT2 AO-to-MO transformation."""
from types import FunctionType
import numpy as np
from pyscf.mrpt import nevpt2


def transform(mo, ncore, ncas, fload, cvcv=None, ao_loc=None):
    import cupy as cp
    from gpu4pyscf.lib.cupy_helper import unpack_tril

    if mo.dtype != np.float64:
        raise TypeError("Real FP64 orbitals required")
    nao, nmo = mo.shape
    occ = ncore + ncas
    nv = nmo - occ
    if cvcv is None:
        cvcv = np.empty((ncore*nv, ncore*nv))
    pacv = np.empty((nmo, ncas, ncore, nv))
    papa = np.empty((nmo, ncas, nmo, ncas))
    aapp = np.empty((ncas, ncas, nmo, nmo))
    c = cp.asarray(mo)
    order = None
    if ao_loc is not None:
        # Outcore half_e1 stores triangular AO pairs shell by shell.
        p, q = np.tril_indices(nao)
        shell = np.repeat(np.arange(len(ao_loc)-1), np.diff(ao_loc))
        order = cp.asarray(np.lexsort((q, p, shell[q], shell[p])).argsort())
    for i in range(occ):
        packed = fload(i, i+1)
        if order is not None:
            packed = cp.asarray(packed)[:, order]
        if packed.shape != (nmo-ncore, nao*(nao+1)//2):
            raise ValueError("Unexpected PySCF half-transformed integral layout")
        # Only active-active pairs need both complete MO indices.
        if i < ncore:
            core_rows = np.empty((nv,ncore,nv))
        for first in range(0, len(packed), 32):
            last = min(first+32, len(packed))
            buf = unpack_tril(cp.asarray(packed[first:last]))
            rows = slice(ncore+first, ncore+last)
            cv = (c[:, :ncore].T @ buf @ c[:, occ:]).get()
            if i < ncore:
                active = max(0, min(last, ncas)-first)
                pacv[i, first:first+active] = cv[:active]
                if last > ncas:
                    core_rows[max(0, first-ncas):last-ncas] = cv[active:]
            else:
                pacv[rows, i-ncore] = cv
                papa[rows, i-ncore] = (c.T @ buf @ c[:, ncore:occ]).get()
                if first < ncas:
                    aapp[i-ncore, first:min(last,ncas)] = (c.T @ buf[:ncas-first] @ c).get()
        if i < ncore:
            cvcv[i*nv:(i+1)*nv] = core_rows.reshape(nv,ncore*nv)
            papa[i] = (c.T @ unpack_tril(cp.asarray(packed[:ncas])) @ c[:, ncore:occ]).get()
    return np.ascontiguousarray(aapp.transpose(2,3,0,1)), papa, pacv, cvcv


def _bind(fn, **overrides):
    # Private namespace per call, leaving other PySCF calculations untouched.
    return FunctionType(fn.__code__, dict(fn.__globals__, **overrides),
                        fn.__name__, fn.__defaults__, fn.__closure__)


def active_contraction(fn, device):
    def evaluate(h1, h2, dms, ci, norb, nelec, link_index=None):
        if not {'f3ca', 'f3ac'} <= dms.keys():
            return fn(h1, h2, dms, ci, norb, nelec, link_index)
        if device == 'cpu':
            import numpy as xp
        else:
            import cupy as xp
            if 8 * norb**6 * 8 > xp.cuda.runtime.memGetInfo()[0]:
                return fn(h1, h2, dms, ci, norb, nelec, link_index)
        tensors = {key: xp.asarray(dms[key]) for key in ('2', '3', 'f3ca', 'f3ac')}
        result = _bind(fn, numpy=xp)(xp.asarray(h1), xp.asarray(h2), tensors,
                                     ci, norb, nelec, link_index)
        return result if device == 'cpu' else xp.asnumpy(result)
    return evaluate


def kernel(mc, root=0, verbose=None, *, device='gpu'):
    if device not in ("gpu", "cpu"):
        raise ValueError("device must be gpu or cpu")
    converged = np.atleast_1d(mc.converged)
    if not converged[root if len(converged) > 1 else 0]:
        raise RuntimeError("Converge CAS before NEVPT2")
    solver = nevpt2.NEVPT(mc, root=root)
    if verbose is not None:
        solver.verbose = verbose
    eris = nevpt2._ERIS
    if device == 'gpu':
        eris = _bind(nevpt2._ERIS,
                     trans_e1_incore=_bind(nevpt2.trans_e1_incore, _trans=transform),
                     trans_e1_outcore=_bind(nevpt2.trans_e1_outcore, _trans=transform))
    sr = _bind(nevpt2.Sr, make_a16=active_contraction(nevpt2.make_a16, device))
    si = _bind(nevpt2.Si, make_a22=active_contraction(nevpt2.make_a22, device))
    parts = dict(_ERIS=eris, Sr=sr, Si=si)
    if device == "gpu":
        for name in ("Sr", "Si", "Srs", "Sij"):
            fn = parts.get(name, getattr(nevpt2, name))
            parts[name] = _bind(fn, numpy=PerturberOps())
    return _bind(nevpt2.NEVPT.kernel, **parts)(solver)


class PerturberOps:
    """Fuse paired external indices and use FP64 GEMM for three-factor norms."""
    def __getattr__(self, name):
        return getattr(np, name)

    def einsum(self, expr, *args, **kwargs):
        if len(args) != 3 or kwargs:
            return np.einsum(expr, *args, **kwargs)
        import cupy as cp
        if sum(x.nbytes for x in args) * 4 > cp.cuda.runtime.memGetInfo()[0]:
            return np.einsum(expr, *args, **kwargs)
        arrays = [cp.asarray(x) for x in args]
        # In Sr/Si the middle operand is the active tensor; contract it
        # with the first factor before reducing over the remaining indices.
        if expr.endswith('->i'):
            return cp.asnumpy(cp.einsum(expr, *arrays, optimize=('einsum_path',(0,1),(0,1))))
        return cp.asnumpy(cp.einsum(expr, *arrays, optimize=('einsum_path',(0,2),(0,1))))
