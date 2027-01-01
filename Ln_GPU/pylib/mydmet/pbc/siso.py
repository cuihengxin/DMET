"""Gamma-point GTH pseudopotential SOC for a DMET active space."""

import numpy as np
from pyscf.pbc.gto.pseudo import pp_int

from ._state_interaction import StateInteraction


def scalar_reference_cell(soc_cell):
    """Keep the scalar parts of the same GTH parameters for GPU SCF."""
    scalar = soc_cell.copy()
    scalar._pseudo = {
        label: [*pp[:4], len(pp[5:]), *(tuple(proj[:3]) for proj in pp[5:])]
        if isinstance(pp[4], tuple) else pp
        for label, pp in soc_cell._pseudo.items()
    }
    scalar.pseudo = scalar._pseudo
    return scalar


def project_gth_soc(cell, coefficients, xp):
    """Contract periodic GTH projectors directly in the active space."""
    kpts = np.zeros((1, 3))
    fakecell, blocks, pattern, splits = pp_int._sorted_fake_cell_vnl(cell, type="soc")
    if not blocks:
        raise ValueError("The cell has no GTH SOC projectors. Use a GTH-SOC potential.")

    # PySCF evaluates the periodic AO-projector half integrals on the host.
    half_integrals = pp_int._int_vnl(cell, fakecell, blocks, kpts)
    ncas = coefficients.shape[1]
    result = xp.zeros((3, ncas, ncas), dtype=xp.complex128)
    offsets = [0] * max(pattern[:, 0])
    for (start, stop), (nprojectors, l) in zip(zip(splits[:-1], splits[1:]), pattern):
        count = stop - start
        nm = 2*l + 1
        width = count*nm
        projected = []
        for i in range(nprojectors):
            offset = offsets[i]
            offsets[i] += width
            if l:
                half = xp.asarray(half_integrals[i][0, offset:offset + width])
                projected.append((half @ coefficients).reshape(count, nm, ncas))
        if l:
            active = xp.stack(projected, axis=1)
            strength = xp.asarray(np.stack(blocks[start:stop]))
            angular = xp.asarray(pp_int._angmom_matrix(l))
            result += xp.einsum(
                "timp,tij,amn,tjnq->apq", active.conj(), strength, angular, active,
                optimize=True,
            )
    return result


class PeriodicSISO(StateInteraction):
    """Use periodic SOC integrals with the existing molecular SI machinery.

    The parent integral driver returns real antisymmetric W with
    H_SOC = i * sum(W_a * sigma_a) / 2. The SI solver uses spin operators
    sigma_a / 2, so its Cartesian orbital components are i * W_a.
    """

    def __init__(self, title, embedding, mc, *, backend="gpu", soc_cell=None, **kwargs):
        if backend == "gpu":
            import cupy as xp
        elif backend == "cpu":
            xp = np
        else:
            raise ValueError("backend must be 'gpu' or 'cpu'")
        if kwargs.pop("amfi", False):
            raise ValueError("AMFI is unavailable for the periodic GTH-SOC operator")
        super().__init__(title, mc, **kwargs)
        self.xp = xp
        self.embedding = embedding
        parent = embedding.mf.cell
        self.cell = parent if soc_cell is None else soc_cell
        if soc_cell is not None:
            if (parent.ao_labels() != soc_cell.ao_labels()
                    or not np.allclose(parent.lattice_vectors(), soc_cell.lattice_vectors())
                    or not np.allclose(parent.atom_coords(), soc_cell.atom_coords())
                    or not np.array_equal(parent._bas, soc_cell._bas)
                    or not np.allclose(parent._env, soc_cell._env)
                    or parent._pseudo != scalar_reference_cell(soc_cell)._pseudo):
                raise ValueError("SOC cell must match the scalar reference cell and GTH parameters")
        self.eigenvalues = None
        self.eigenvectors = None
        if not np.allclose(embedding.mf.kpt, 0, atol=1e-10):
            raise ValueError("PeriodicSISO requires a Gamma-point reference")
        if self.cell.dimension != 3 or self.cell.cart:
            raise ValueError("PeriodicSISO requires a 3D cell with spherical AOs")
        if self.cell.has_ecp_soc():
            raise ValueError("PeriodicSISO supports GTH pseudopotential SOC only")
        if embedding.es_mf is not mc._scf:
            raise ValueError("mc must use the embedded mean-field object")
        if embedding.emb_orb.shape[0] != self.cell.nao:
            raise ValueError("Embedded orbitals must use the parent cell AO basis")
        if mc.mo_coeff.shape[0] != embedding.neo:
            raise ValueError("CASSCF orbitals must use the embedded basis")

    def _to_cpu(self, array):
        return array if self.xp is np else self.xp.asnumpy(array)

    def calc_z(self):
        xp = self.xp
        active = slice(self.mc.ncore, self.mc.ncore + self.mc.ncas)
        embedded = self.embedding.emb_orb[:, :self.embedding.neo]
        if xp is np and hasattr(embedded, "get"):
            embedded = embedded.get()
        embedded = xp.asarray(embedded)
        coefficients = embedded @ xp.asarray(self.mc.mo_coeff[:, active])
        if xp is np:
            w = pp_int.get_pp_soc(self.cell)[0]
            if not np.any(w):
                raise ValueError("The cell has zero GTH SOC integrals. Use a GTH-SOC potential.")
            projected = coefficients.conj().T @ w @ coefficients
        else:
            projected = project_gth_soc(self.cell, coefficients, xp)
        projected_host = self._to_cpu(projected)
        if not np.isfinite(projected_host).all() or not np.allclose(
            projected_host, -projected_host.conj().swapaxes(-1, -2), atol=1e-10
        ):
            raise ValueError("Expected finite anti-Hermitian SOC components")
        # The inherited SI implementation contracts transposed orbital
        # operators with PySCF transition densities.
        cartesian = 1j * projected.swapaxes(-1, -2)
        x, y, z = cartesian
        self.z = self._to_cpu(xp.stack(((x - 1j*y) / np.sqrt(2), z, -(x + 1j*y) / np.sqrt(2))))
        return self.z

    def solve(self):
        h = self.SOC_Hamiltonian
        if not np.isfinite(h).all() or not np.allclose(h, h.conj().T, atol=1e-9, rtol=0):
            raise ValueError("The SI-SO Hamiltonian must be finite and Hermitian")
        values, vectors = self.xp.linalg.eigh(self.xp.asarray(h))
        self.eigenvalues = self._to_cpu(values)
        self.eigenvectors = self._to_cpu(vectors)
        self.mag_ene = (self.eigenvalues - self.eigenvalues[0]) * 219474.63
        if self.save_mag:
            np.savetxt(self.title + "_mag.txt", self.mag_ene, fmt="%.6f")
        return self.eigenvalues, self.eigenvectors

    def kernel(self):
        self.calc_z()
        nelecas = self.mc.nelecas
        spin = self.mc.fcisolver.spin
        try:
            self.calc_Y()
        finally:
            self.mc.nelecas = nelecas
            self.mc.fcisolver.spin = spin
        self.calc_h()
        return self.solve()

    def electric_dipole(self, active_dipole):
        """Transform a spin-independent active-space dipole into the SOC basis."""
        if self.eigenvectors is None:
            raise RuntimeError("Run SI-SO before evaluating optical transitions")
        dipole = np.asarray(active_dipole)
        ncas = self.mc.ncas
        if (dipole.shape != (3, ncas, ncas)
                or not np.isfinite(dipole).all()
                or not np.allclose(dipole, dipole.conj().swapaxes(-1, -2))):
            raise ValueError("Expected three Hermitian active-space dipole components")
        matrix = np.zeros((3, self.nstates, self.nstates), dtype=complex)
        for spin in self.Slis:
            roots = self.casscf_state_idx[spin]
            solver = next(s for s in self.mc.fcisolver.fcisolvers if s.spin == spin)
            electrons = ((sum(self.mc.nelecas) + spin)//2,
                         (sum(self.mc.nelecas) - spin)//2)
            block = np.empty((3, len(roots), len(roots)), dtype=complex)
            for i, bra in enumerate(roots):
                for j, ket in enumerate(roots):
                    dm = solver.trans_rdm1(self.mc.ci[bra], self.mc.ci[ket], ncas, electrons)
                    block[:, i, j] = np.einsum('xpq,qp->x', dipole, dm)
            for ms in range(-spin, spin + 1, 2):
                idx = self.state_idx(spin, ms)
                matrix[:, idx[:, None], idx] = block
        vectors = self.eigenvectors
        return vectors.conj().T @ matrix @ vectors

    def oscillator_strengths(self, active_dipole):
        """Return positive direction-independent E1 strengths, indexed initial, final."""
        moments = self.electric_dipole(active_dipole)
        gaps = abs(self.eigenvalues[None, :] - self.eigenvalues[:, None])
        return (2./3.) * gaps * np.sum(abs(moments)**2, axis=0)

