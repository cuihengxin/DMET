"""Dense reference implementation of periodic embedded orbital response."""

from types import SimpleNamespace

import numpy as np
import cupy as cp
from pyscf import ao2mo, gto, lib, mcscf, scf
from gpu4pyscf.lib.cupy_helper import pack_tril
from gpu4pyscf.pbc.grad.rhf import ewald_derivatives

from .gradients import EnergyGradient, GammaGDFDerivatives


def _bath(embedding, parent, overlap, coefficients):
    from embed_sim.caspt._reverse import Numpy, eigh, value
    from embed_sim.grad._totalcas_ac0 import _align, _invsqrt

    impurity = np.asarray(embedding.imp.get(), dtype=int)
    environmental = np.setdiff1d(np.arange(embedding.mol.nao), impurity)
    inverse_root = _invsqrt(overlap)
    forward = inverse_root @ overlap
    density = (coefficients * parent.mo_occ[None, :]) @ coefficients.T
    local = forward @ density @ forward.T
    occupations, vectors = eigh(local[np.ix_(environmental, environmental)])
    occupations = value(occupations)
    threshold = embedding.threshold
    virtual = occupations < threshold
    core = occupations > 2 - threshold
    bath = ~(virtual | core)
    if (core.sum(), bath.sum(), virtual.sum()) != (embedding.ncore, embedding.nbath, embedding.nvir):
        raise ValueError('Replayed and original periodic DMET bath ranks differ')

    environment_basis = inverse_root[:, environmental]
    embedded = Numpy().concatenate(
        [inverse_root[:, impurity], environment_basis @ vectors[:, bath]], axis=1
    )
    targets = embedding.emb_orb.get()
    core_end = embedding.neo + embedding.ncore
    ovlp = value(overlap)
    return (
        _align(environment_basis @ vectors[:, core], targets[:, embedding.neo:core_end], ovlp),
        _align(embedded, targets[:, :embedding.neo], ovlp),
        _align(environment_basis @ vectors[:, virtual], targets[:, core_end:], ovlp),
    )


def _parent_model(embedding):
    """Adapt the periodic reference to the shared embedding response driver."""
    gpu = embedding.mf
    n = embedding.mol.nao
    nao_pair = n * (n+1) // 2
    # The reverse implementation must retain several full AO ERI tensors.
    estimated_mb = 8 * (10*n**4 + nao_pair**2) / 1e6
    if estimated_mb > embedding.max_memory - lib.current_memory()[0]:
        raise MemoryError(f'Dense periodic response requires approximately {estimated_mb:.0f} MB')
    packed = np.zeros((nao_pair, nao_pair))
    df = gpu.with_df
    for block, _, sign in df.loop_gamma_point(max(1, int(.8*df.get_blksize()))):
        factors = pack_tril(block).get()
        packed += sign * (factors.T @ factors)
    eri = ao2mo.restore(1, packed, n)

    mol = gto.Mole()
    mol.nelectron = embedding.mol.nelectron
    mol.spin = embedding.mol.spin
    mol.verbose = embedding.verbose
    mol.build()
    mol.incore_anyway = True
    parent = (scf.ROHF if mol.spin else scf.RHF)(mol)
    parent.max_memory = embedding.max_memory
    parent.mo_coeff = gpu.mo_coeff.get()
    parent.mo_occ = gpu.mo_occ.get()
    parent.mo_energy = gpu.mo_energy.get()
    h = gpu.get_hcore().get()
    s = gpu.get_ovlp().get()
    parent.get_hcore = lambda *args: h
    parent.get_ovlp = lambda *args: s
    # Keep the Hessian action on the periodic backend. The CPU object
    # supplies only the orbital rotation conventions to the shared solver.
    def get_jk(mol=None, dm=None, hermi=1, **kwargs):
        if dm is None:
            dm = parent.make_rdm1()
        j, k = gpu.get_jk(dm=cp.asarray(dm), hermi=hermi, **kwargs)
        return (None if j is None else j.get(), None if k is None else k.get())

    def gen_response(*args, hermi=0, with_j=True, **kwargs):
        def response(dm):
            j, k = get_jk(dm=dm, hermi=hermi, with_j=with_j)
            if mol.spin:
                return j.sum(axis=0) - k if with_j else -k
            return j - .5*k if with_j else -.5*k
        return response

    parent.get_jk = get_jk
    parent.gen_response = gen_response
    parent.converged = gpu.converged
    return parent, eri


def _casscf_sources(mc, state):
    """Target-state CASSCF AO densities for the embedding pullback."""
    if isinstance(mc, mcscf.addons.StateAverageMCSCFSolver):
        from embed_sim.grad._totalcas_ac0 import _standard_reference
        from embed_sim.grad.solvers import SA_CASSCF

        ref, roots, _ = _standard_reference(mc)
        if len(roots) == 1:
            return _casscf_sources(ref, 0)
        _, energy, *densities = SA_CASSCF(ref._scf, dict(
            ncas=ref.ncas, nelec=ref.nelecas, state=state, reference_cas=ref,
        ))
        return float(energy), densities
    if mc.fcisolver.nroots != 1:
        raise NotImplementedError('Expected a stationary single-state CASSCF')
    mo = mc.mo_coeff
    d1, d2 = mc.fcisolver.make_rdm12(mc.ci, mc.ncas, mc.nelecas)
    d1, d2 = mcscf.addons._make_rdm12_on_mo(d1, d2, mc.ncore, mc.ncas, mo.shape[1])
    h = mo.T @ mc.get_hcore() @ mo
    eri = ao2mo.incore.full(mc._scf._eri, mo, compact=False).reshape((mo.shape[1],)*4)
    weighted = h @ d1 + np.einsum('qtrs,ptrs->qp', eri, d2, optimize=True)
    pair = np.einsum('ip,jq,kr,ls,pqrs->ijkl', mo, mo, mo, mo, d2, optimize=True)
    return float(mc.e_tot), (mo @ d1 @ mo.T, pair, mo @ weighted @ mo.T)


def _fic_nevpt2_classes(mc):
    core = mc.ncore > 0
    virtual = mc.mo_coeff.shape[1] > mc.ncore + mc.ncas
    classes = []
    if core and virtual:
        classes.extend(('0', '+1', '-1', "0'"))
    if core:
        classes.extend(('+2', "+1'"))
    if virtual:
        classes.extend(('-2', "-1'"))
    return classes


def _fic_nevpt2_sources(mc, state):
    from embed_sim.dmet_nevpt import NEVPT
    from embed_sim.grad._totalcas_ac0 import _standard_reference

    ref, roots, weights = _standard_reference(mc)
    if len(roots) == 1:
        ref = ref.state_average_(weights)
        ref.ci = roots
        ref.fcisolver.e_states = np.atleast_1d(mc.e_tot)
    method = NEVPT(ref, state=state, classes=_fic_nevpt2_classes(ref))
    method.kernel()
    gradient = method.Gradients()
    densities = gradient.kernel()
    if not gradient.response_converged:
        raise RuntimeError('Embedded FIC-NEVPT2 Z-vector did not converge')
    return float(method.e_tot), densities


def energy_gradient(embedding, es_cas, *, state=0, method='casscf', external_ac0=False):
    """Return energy and analytic forces for a small real Gamma embedding.

    The FIC-NEVPT2 option uses the same variational reference and native
    relaxed densities for its energy and force. This is a dense implementation.
    """
    from embed_sim.grad._totalcas_ac0 import kernel

    if getattr(embedding, 'es_mf', None) is not es_cas._scf or not es_cas.converged:
        raise ValueError('Expected a converged CASSCF on the supplied embedding')
    if not embedding.mf.converged or embedding.orth.lower() != 'lowdin':
        raise NotImplementedError('Periodic response requires a converged Löwdin reference')
    from .dmet import AODMET

    if isinstance(embedding, AODMET):
        raise NotImplementedError('Periodic response currently replays the Löwdin DMET bath')
    if es_cas.frozen is not None or es_cas._scf._eri is None or getattr(es_cas, 'with_df', None):
        raise NotImplementedError('Periodic response requires unfrozen CASSCF and in-core embedded ERIs')
    if len(getattr(es_cas.fcisolver, 'fcisolvers', [es_cas.fcisolver])) != 1:
        raise NotImplementedError('Periodic response currently requires one spin sector')

    energies = np.atleast_1d(getattr(es_cas, 'e_states', es_cas.e_tot))
    if (isinstance(state, (bool, np.bool_)) or not isinstance(state, (int, np.integer))
            or not 0 <= state < len(energies)):
        raise IndexError('Target root outside the embedded CASSCF reference')
    derivatives = GammaGDFDerivatives(embedding.mf)
    parent, eri = _parent_model(embedding)
    correction_only = method == 'ac0-correction'
    if correction_only:
        energy, densities = 0., None
    elif method == 'casscf':
        energy, densities = _casscf_sources(es_cas, state)
    elif method == 'fic-nevpt2':
        energy, densities = _fic_nevpt2_sources(es_cas, state)
    else:
        raise ValueError("method must be 'casscf', 'fic-nevpt2', or 'ac0-correction'")

    def contract(dh, dg, ds, atoms):
        return (
            derivatives.hcore(dh) + derivatives.overlap(ds)
            + derivatives.pair_density(np.eye(embedding.mol.nao), 2*dg)
        )[atoms]

    adapter = SimpleNamespace(mf_or_cas=parent, mol=embedding.mol, nfo=embedding.ncore)
    options = {
        '_benchmark_skip_ac0': not (external_ac0 or correction_only), 'ac0_root': int(state),
        'ac0_excited': state != int(np.argmin(energies)),
    }
    correction, gradient, _ = kernel(
        adapter, es_cas, options, native_densities=densities, eri=eri,
        bath_builder=lambda _, s, c: _bath(embedding, parent, s, c),
        nuclear_contraction=contract,
    )
    if correction_only:
        return EnergyGradient(correction, gradient)
    gradient += ewald_derivatives(embedding.mol)[:-3]
    return EnergyGradient(energy + float(embedding.e_core + embedding.e_nuc) + correction, gradient)
