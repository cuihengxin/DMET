"""Run with python verify_dmet.py in Ln_GPU on a CUDA node."""
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from pyscf import gto, scf

sys.path.insert(0, str(Path(__file__).resolve().parent / "AIMP-main"))
from embed_sim import dmet_gpu, gpu, sacasscf_mixer as cpu
from embed_sim.df import DFSSDMET
from embed_sim.dmet_gpu import GPUDFSSDMET


def check():
    mol = gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="sto-3g", charge=1, spin=1, verbose=0)
    mf = gpu.density_fit(scf.ROHF(mol)).run()
    assert mf.converged and mf.with_df._cderi is not None

    def embed(cls, title):
        obj = cls(mf, title=title, imp_idx=[0, 1], with_df=mf.with_df, verbose=0)
        obj.build(restore_imp=True, save_chk=False)
        return obj

    # The full-cluster ROHF factors must survive both projection paths.
    with patch.object(mf.with_df, 'build', side_effect=AssertionError('DF rebuilt')):
        ref = embed(DFSSDMET, 'cpu').es_mf
        obj = embed(GPUDFSSDMET, 'gpu')
        dev = obj.es_mf
        with patch.object(dmet_gpu, '_incore', return_value=None):
            disk = embed(GPUDFSSDMET, 'disk').es_mf
    np.testing.assert_allclose(np.vstack(list(disk.with_df.loop())),
                               np.vstack(list(dev.with_df.loop())), atol=1e-12, rtol=0)
    assert ref.converged and dev.converged
    assert dev.mol.nao == 0 and dev.mo_coeff.shape[0] < mol.nao
    np.testing.assert_allclose(ref.e_tot, dev.e_tot, atol=1e-9, rtol=0)
    np.testing.assert_allclose(np.vstack(list(ref.with_df.loop())),
                               np.vstack(list(dev.with_df.loop())), atol=1e-12, rtol=0)

    energies = []
    for backend, embedded in ((cpu, ref), (gpu, dev)):
        mc = backend.sacasscf_mixer(embedded, 2, 1, statelis=[0, 2])
        mc.conv_tol = 1e-10
        mc.conv_tol_grad = 1e-6
        mc.kernel(embedded.mo_coeff)
        assert np.all(mc.converged)
        corr = backend.sacasscf_nevpt2(mc, method="SC")
        energies.append((np.asarray(mc.fcisolver.e_states), corr))
    for name, left, right, tol in zip(("CAS", "PT2"), *energies, (1e-7, 1e-8)):
        print(name, "max absolute error (Ha)", np.max(np.abs(left-right)))
        np.testing.assert_allclose(left, right, atol=tol, rtol=0)
    total = obj.total_cas(mc)
    np.testing.assert_allclose(total.mo_coeff.T @ mf.get_ovlp() @ total.mo_coeff,
                               np.eye(mol.nao), atol=1e-10, rtol=0)


if __name__ == "__main__":
    original = Path.cwd()
    with TemporaryDirectory() as tmp:
        try:
            os.chdir(tmp)
            check()
        finally:
            os.chdir(original)
