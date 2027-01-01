"""Fixed-lattice optimization driven by periodic analytic nuclear gradients."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


@dataclass(frozen=True)
class RelaxationResult:
    cell: object
    energy: float
    gradient: np.ndarray
    displacement: np.ndarray
    converged: bool
    iterations: int
    message: str

    @property
    def force(self):
        return -self.gradient


def relax(cell, energy_gradient, *, movable=None, modes=None, gtol=3e-4,
          max_steps=50, bounds=None, callback=None):
    """Relax selected Cartesian atoms or linear displacement modes.

    The evaluator accepts a Cell and returns EnergyGradient with energy in Eh
    and analytic derivatives in Eh/Bohr. Modes have shape (nmode, natm, 3).
    Displacements and bounds are measured in Bohr.
    """
    initial = cell.atom_coords()
    if modes is not None and movable is not None:
        raise ValueError('Pass movable atoms or displacement modes')
    if modes is None:
        atoms = np.arange(cell.natm) if movable is None else np.asarray(movable)
        if (atoms.ndim != 1 or not np.issubdtype(atoms.dtype, np.integer)
                or not atoms.size or len(np.unique(atoms)) != len(atoms)
                or np.any((atoms < 0) | (atoms >= cell.natm))):
            raise ValueError('movable must contain distinct valid atom indices')
        components = (3*atoms[:, None] + np.arange(3)).ravel()
        modes = np.zeros((len(components), initial.size))
        modes[np.arange(len(components)), components] = 1.
        modes = modes.reshape(-1, *initial.shape)
    modes = np.asarray(modes, dtype=float)
    if (modes.ndim != 3 or modes.shape[1:] != initial.shape or not len(modes)
            or not np.isfinite(modes).all()
            or np.linalg.matrix_rank(modes.reshape(len(modes), -1)) != len(modes)):
        raise ValueError('Displacement modes must be finite, independent (natm, 3) arrays')
    if not np.isfinite(gtol) or gtol <= 0:
        raise ValueError('gtol must be finite and positive')

    current = None
    last = None
    last_variables = None

    def evaluate(variables):
        nonlocal current, last, last_variables
        if last_variables is not None and np.array_equal(last_variables, variables):
            return last.energy, np.einsum('kax,ax->k', modes, last.gradient)
        coords = initial + np.einsum('k,kax->ax', variables, modes)
        candidate = cell.set_geom_(coords, unit='Bohr', inplace=False)
        result = energy_gradient(candidate)
        gradient = np.asarray(result.gradient)
        if (gradient.shape != initial.shape or not np.isfinite(gradient).all()
                or not np.isfinite(result.energy)):
            raise ValueError('Invalid energy or analytic nuclear gradient')
        current, last, last_variables = candidate, result, variables.copy()
        projected = np.einsum('kax,ax->k', modes, gradient)
        if callback is not None:
            callback(candidate, result, variables.copy(), projected.copy())
        return result.energy, projected

    optimization = minimize(
        evaluate, np.zeros(len(modes)), jac=True, method='L-BFGS-B',
        bounds=bounds, options={'gtol': gtol, 'ftol': 1e-13, 'maxiter': max_steps},
    )
    _, gradient = evaluate(optimization.x)
    converged = optimization.success and np.max(np.abs(gradient)) <= gtol
    return RelaxationResult(
        current, float(last.energy), np.array(last.gradient, copy=True),
        optimization.x.copy(), bool(converged), int(optimization.nit), str(optimization.message),
    )
