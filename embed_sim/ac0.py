# SPDX-License-Identifier: GPL-3.0-only
"""Molecular state-specific CAS-AC0 and shared ERPA energy machinery.

Periodic references use :mod:`embed_sim.pbc.ac0`, which supplies the integral
and Hamiltonian hooks while reusing this module's ERPA and energy contractions.
Matrix Hamiltonians with an atomless Mole are supported through their supplied
one-electron, overlap and two-electron operators.
"""
from itertools import groupby
import numpy as np
from scipy import sparse
from pyscf import ao2mo, lib, mcscf, scf
from pyscf.ao2mo import _ao2mo
from pyscf.lib import logger

def _right(a, b):
    """Evaluate ``a @ b`` safely when ``b`` is a SciPy sparse matrix."""
    return (b.T @ a.T).T


def _erpa(plus, minus):
    """Solve the symmetric zeroth-order ERPA eigenvalue problem."""
    ev, u = np.linalg.eigh(0.5 * (plus + plus.T))
    if np.min(ev) < -1e-8:
        raise RuntimeError('Unstable zeroth-order ERPA A+B block')

    root = (u * np.sqrt(np.maximum(ev, 0))) @ u.T
    w2, z = np.linalg.eigh(root @ minus @ root)

    good = w2 > 1e-6
    omega = np.sqrt(np.maximum(w2, 0))
    y = root @ z
    x = np.zeros_like(y)
    x[:, good] = (minus @ y[:, good]) / omega[good]

    norm = np.sqrt(np.maximum(2 * np.sum(x * y, axis=0), 0))
    good &= norm > 0
    x[:, ~good] = 0
    y[:, ~good] = 0
    omega[~good] = 0
    x[:, good] /= norm[good]
    y[:, good] /= norm[good]
    return omega, x, y


def _erpa_excited(plus, minus):
    """GAMMCOR ERPAVECYX solver used for excited reference states.

    Unlike the ground-state symmetrized solver, this solves the generally
    nonsymmetric (A+B)(A-B) problem. Complex roots, negative omega-squared
    roots, and negative-norm (de-excitation) partners are excluded following
    current GAMMCOR ERPAVECYX behavior.
    """
    plus = 0.5 * (plus + plus.T)
    minus = 0.5 * (minus + minus.T)
    w2, y = np.linalg.eig(plus @ minus)

    # DGEEV may return nonorthogonal vectors inside degenerate subspaces.
    # Apply the same symmetric (Lowdin) orthogonalization as ORTHO_DEGVEC.
    real = np.flatnonzero(
        (abs(w2.imag) <= 1e-12) & (np.max(abs(y.imag), axis=0) <= 1e-10)
    )
    unused = set(map(int, real))
    while unused:
        seed = min(unused)
        group = [k for k in unused if abs(w2[k].real - w2[seed].real) <= 1e-8]
        unused.difference_update(group)
        if len(group) > 1:
            v = y[:, group].real
            sv, so = np.linalg.eigh(v.T @ v)
            if np.min(sv) > 1e-14:
                y[:, group] = v @ ((so / sv**0.5) @ so.T)

    omega = np.zeros(len(w2))
    x = np.zeros_like(y.real)
    yr = np.zeros_like(y.real)
    for k, value in enumerate(w2):
        if abs(value.imag) > 1e-12 or value.real <= 1e-6:
            continue
        om = np.sqrt(value.real)
        vec = y[:, k]
        if np.max(abs(vec.imag)) > 1e-10:
            continue
        vec = vec.real
        norm = 2 * np.dot(vec, minus @ vec) / om
        # GAMMCOR (ERPAVECYX, 2026-04-02): discard negative-frequency
        # partners because retaining them can introduce excited-state PES kinks.
        if norm <= 0:
            continue
        vec /= np.sqrt(norm)
        omega[k] = om
        yr[:, k] = vec
        x[:, k] = (minus @ vec) / om
    return omega, x, yr


def _df_transform(backend, mo, nh, extra_rows=0):
    """Transform molecular DF factors, optionally reserving trailing rows."""
    nq = backend.get_naoaux()
    n = mo.shape[1]
    output = np.empty((nq + extra_rows, n, nh))
    mo = np.asarray(mo, order='F')
    start = 0
    for block in backend.loop():
        count = len(block)
        if start + count > nq:
            raise ValueError('DF loop length differs from get_naoaux()')
        _ao2mo.nr_e2(
            block, mo, (0, n, 0, nh), aosym='s2', mosym='s1',
            out=output[start:start + count],
        )
        start += count
    if start != nq:
        raise ValueError('DF loop length differs from get_naoaux()')
    return output


class _Integrals:
    """MO integral, DF factor, and cumulant contraction helper for AC0."""

    def __init__(self, reference, mo, nc, na, dm2, occupation, backend,
                 max_memory=None, **kwargs):
        self.nc, self.na, self.nh = nc, na, nc + na
        self.n = len(occupation)
        self.occ = occupation

        group = np.zeros(self.n, dtype=int)
        group[nc:nc + na] = 1
        group[nc + na:] = 2
        self.group = group
        self._group_eq = group[:, None] == group
        self._group_act = (group[:, None] == 1) & (group == 1)

        self.backend = backend
        self.eri = None
        self.b = None
        self.max_memory = max_memory

        self._build_integrals(reference, mo, backend, max_memory, **kwargs)
        if self.b is not None:
            self.b_flat = self.b.reshape(len(self.b), -1)

        a = slice(nc, nc + na)
        eye = np.eye(na)
        occ = occupation[a]
        lam = 0.5 * dm2.transpose(1, 3, 0, 2)
        lam = (
            lam
            - 2 * np.einsum('p,q,pr,qs->pqrs', occ, occ, eye, eye)
            + np.einsum('p,q,ps,qr->pqrs', occ, occ, eye, eye)
        )
        self.lam = lam
        self.c1 = np.zeros((self.n, self.n, na, na))
        self.c2 = np.zeros_like(self.c1)
        self.w = np.zeros((self.n, self.n))
        if not na:
            return

        if self.b is None:
            eri = self.eri
            self.c1 = (
                np.einsum('xytu,aubt->xyab', eri[:, :, a, a], lam,
                          optimize=True)
                + np.einsum('xuty,autb->xyab', eri[:, a, a, :], lam,
                            optimize=True)
            )
            self.c2 = np.einsum(
                'xtyu,tuab->xyab', eri[:, a, :, a], lam, optimize=True
            )
            self.w[:, a] = (
                np.einsum('twpu,wutr->pr', eri[a, a, :, a], lam, optimize=True)
                + np.einsum('tupw,wurt->pr', eri[a, a, :, a], lam,
                            optimize=True)
            )
        else:
            bxa = np.ascontiguousarray(self.b[:, :, a])
            baa = self.b[:, a, a]
            nq = len(self.b)
            pair = (
                (bxa.reshape(nq, -1).T @ bxa.reshape(nq, -1))
                .reshape(self.n, na, self.n, na)
                .transpose(0, 2, 1, 3)
                .reshape(self.n * self.n, na * na)
            )
            self.c2 = (
                pair @ lam.reshape(na * na, na * na)
            ).reshape(self.n, self.n, na, na)
            self.c1 = (
                pair @ lam.transpose(1, 2, 0, 3).reshape(na * na, na * na)
            ).reshape(self.n, self.n, na, na)

            weighted = np.einsum('Qtu,aubt->Qab', baa, lam, optimize=True)
            weighted = weighted.reshape(nq, -1)
            first = (self.b.reshape(nq, -1).T @ weighted).reshape(
                self.n, self.nh, na, na
            )
            self.c1[:, :self.nh] += first
            self.c1[:self.nh, self.nh:] += first[self.nh:].transpose(
                1, 0, 2, 3
            )

            first = np.einsum('Qtw,wutr->Qur', baa, lam, optimize=True)
            second = np.einsum('Qtu,wurt->Qwr', baa, lam, optimize=True)
            self.w[:, a] = (
                np.einsum('Qpu,Qur->pr', bxa, first, optimize=True)
                + np.einsum('Qpw,Qwr->pr', bxa, second, optimize=True)
            )

    def _build_integrals(self, reference, mo, backend, max_memory,
                         ao_eri=None):
        """Supply molecular MO integrals or DF factors to the shared kernel."""
        if backend is None:
            source = ao_eri
            if source is None:
                source = getattr(reference, '_eri', None)
            if source is None:
                source = reference.mol
            self.eri = ao2mo.kernel(source, mo, compact=False).reshape(
                (self.n,) * 4
            )
        else:
            self.b = _df_transform(backend, mo, self.nh)

    def _col(self, a, b):
        return self.b_flat[:, np.maximum(a, b) * self.nh + np.minimum(a, b)]

    def factors(self, p, q, chunk=slice(None)):
        low = np.minimum(p, q)
        high = np.maximum(p, q)
        if np.any(low >= self.nh):
            raise AssertionError(
                'AC0 energy requested virtual-virtual DF factors'
            )
        return self.b_flat[chunk, high * self.nh + low]

    def values(self, p, q, r, s):
        if self.eri is not None:
            return self.eri[p, q, r, s]
        p, q, r, s = np.broadcast_arrays(p, q, r, s)
        out = np.zeros(p.shape)
        # Bound advanced-indexing temporary arrays, including exchange terms.
        step = max(1, min(len(self.b), 1048576 // max(out.size, 1)))
        for start in range(0, len(self.b), step):
            sl = slice(start, start + step)
            left = self.factors(p, q, sl)
            right = self.factors(r, s, sl)
            out += np.einsum('Q...,Q...->...', left, right)
        return out

    def exchange_kernel(self, rows, cols):
        """(p r|q s) for rows (r,s), columns (p,q), grouped into GEMMs.

        The required energy blocks always have occupied/active s and p. Group
        these labels before contraction, avoiding Q-by-row-by-column gathers.
        """
        if self.eri is not None:
            r, s = rows.T[:, :, None]
            p, q = cols.T[:, None, :]
            return self.eri[p, r, q, s]

        r0, r1 = rows[:, 0], rows[:, 1]
        c0, c1 = cols[:, 0], cols[:, 1]
        nh = self.nh
        b = self.b_flat
        out = np.empty((len(rows), len(cols)))

        s_labels = np.unique(r1)
        p_labels = np.unique(c0)
        row_groups = [np.flatnonzero(r1 == s) for s in s_labels]
        col_groups = [np.flatnonzero(c0 == p) for p in p_labels]

        left_ids = (
            np.maximum(r0[:, None], p_labels) * nh
            + np.minimum(r0[:, None], p_labels)
        )
        right_ids = (
            np.maximum(c1[:, None], s_labels) * nh
            + np.minimum(c1[:, None], s_labels)
        )

        factors = b.T
        max_memory = getattr(self, 'max_memory', None)
        if max_memory is not None and len(s_labels) * len(p_labels) >= 16:
            required = np.union1d(left_ids, right_ids)
            packed_bytes = len(required) * b.shape[0] * b.itemsize
            if packed_bytes / 1e6 <= max_memory - lib.current_memory()[0]:
                # Gather each DF column from the large array once. Subsequent
                # group gathers then read contiguous auxiliary vectors.
                factors = b[:, required].T
                left_ids = np.searchsorted(required, left_ids)
                right_ids = np.searchsorted(required, right_ids)

        for s, ri in enumerate(row_groups):
            for p, cj in enumerate(col_groups):
                left = factors[left_ids[ri, p]]
                right = factors[right_ids[cj, s]]
                out[ri[:, None], cj[None, :]] = left @ right.T
        return out

    def raw(self, rows, cols, f, zero=False, exchange=None, direct=None):
        """Evaluate raw ERPA A/B matrix elements for orbital-pair blocks."""
        r, s = rows.T[:, :, None]
        p, q = cols.T[:, None, :]
        nc, na, nh = self.nc, self.na, self.nh
        occ = self.occ

        if zero:
            val = np.zeros((len(rows), len(cols)))
            # Only the all-active zero-order block has an interaction term.
            allactive = (
                np.all((rows >= nc) & (rows < nh))
                and np.all((cols >= nc) & (cols < nh))
            )
        else:
            allactive = True

        if allactive:
            if direct is None:
                direct = self.pair_kernel(rows, cols)
            if exchange is None:
                exchange = self.exchange_kernel(rows, cols)
            val = (occ[p] - occ[q]) * (occ[r] - occ[s]) * (2 * direct - exchange)

            if (na and np.any((rows >= nc) & (rows < nh))
                    and np.any((cols >= nc) & (cols < nh))):
                def _active(x):
                    return (nc <= x) & (x < nh)

                def _idx(x):
                    return np.clip(x - nc, 0, na - 1)

                ri, cj = np.nonzero(_active(p) & _active(r))
                if ri.size:
                    val[ri, cj] += self.c1[
                        s[ri, 0], q[0, cj], _idx(p[0, cj]), _idx(r[ri, 0])
                    ]
                ri, cj = np.nonzero(_active(s) & _active(q))
                if ri.size:
                    val[ri, cj] += self.c1[
                        p[0, cj], r[ri, 0], _idx(s[ri, 0]), _idx(q[0, cj])
                    ]
                ri, cj = np.nonzero(_active(q) & _active(r))
                if ri.size:
                    val[ri, cj] -= self.c2[
                        p[0, cj], s[ri, 0], _idx(q[0, cj]), _idx(r[ri, 0])
                    ]
                ri, cj = np.nonzero(_active(p) & _active(s))
                if ri.size:
                    val[ri, cj] -= self.c2[
                        q[0, cj], r[ri, 0], _idx(p[0, cj]), _idx(s[ri, 0])
                    ]

        ff = f if not zero else f * self._group_eq
        ww = self.w * self._group_act if zero else self.w

        ri, cj = np.nonzero(r == p)
        if ri.size:
            val[ri, cj] += (
                (occ[p[0, cj]] - occ[s[ri, 0]]) * ff[q[0, cj], s[ri, 0]]
                - 0.5 * ww[q[0, cj], s[ri, 0]]
            )
        ri, cj = np.nonzero(s == q)
        if ri.size:
            val[ri, cj] += (
                (occ[q[0, cj]] - occ[r[ri, 0]]) * ff[p[0, cj], r[ri, 0]]
                - 0.5 * ww[p[0, cj], r[ri, 0]]
            )
        return val

    def pair_kernel(self, rows, cols):
        if self.b is not None:
            return self._col(*rows.T).T @ self._col(*cols.T)
        r, s = rows.T[:, :, None]
        p, q = cols.T[:, None, :]
        return self.eri[r, s, p, q]


def _pack_ca_exchange(groups, cv_factors, ncore, max_memory):
    """Stack core factors for exchange groups with an identical right block."""
    by_right = {}
    remaining = []
    for p, indices, right in groups:
        if p < ncore:
            by_right.setdefault(right, []).append((p, indices))
        else:
            remaining.append((p, indices, right))

    packed = []
    naux, nvir = cv_factors.shape[1:]
    for right, entries in by_right.items():
        shape = (len(entries), nvir, naux)
        ncol = len(entries[0][1])
        workspace = len(entries) * nvir * (naux + ncol) * cv_factors.itemsize
        if (len(entries) < 2
                or workspace / 1e6 > max_memory - lib.current_memory()[0]):
            remaining.extend((p, indices, right) for p, indices in entries)
            continue
        left = np.empty(shape, dtype=cv_factors.dtype)
        for block, (p, _) in zip(left, entries):
            block[:] = cv_factors[p].T
        packed.append(
            (left.reshape(-1, naux), [indices for _, indices in entries], right)
        )
    return remaining, packed


def _left_transform(mapping, values):
    return mapping * values if np.isscalar(mapping) else mapping @ values


def _tiled_exchange(ints, rows, cols, max_bytes):
    """Compute a compact Cartesian exchange tile with one DF contraction."""
    r, s = rows.T
    p, q = cols.T
    rr, ir = np.unique(r, return_inverse=True)
    pp, ip = np.unique(p, return_inverse=True)
    qq, iq = np.unique(q, return_inverse=True)
    ss, iss = np.unique(s, return_inverse=True)

    nleft = len(rr) * len(pp)
    nright = len(qq) * len(ss)
    if nleft * nright > 2 * len(rows) * len(cols):
        return ints.exchange_kernel(rows, cols)

    itemsize = ints.b.itemsize
    elements = max_bytes // itemsize - 2 * nleft * nright
    chunk = min(len(ints.b), elements // (nleft + nright))
    if chunk < 1:
        return ints.exchange_kernel(rows, cols)

    matrix = np.zeros((nleft, nright))
    for start in range(0, len(ints.b), chunk):
        sl = slice(start, start + chunk)
        left = ints.factors(rr[:, None], pp, sl).reshape(-1, nleft)
        right = ints.factors(qq[:, None], ss, sl).reshape(-1, nright)
        matrix += left.T @ right
    tensor = matrix.reshape(len(rr), len(pp), len(qq), len(ss))
    return tensor[ir[:, None], ip, iq, iss[:, None]]


def _tiled_energy(ints, f, sectors, active_backward, work):
    """Maps have shape (modes, pairs); core-virtual maps are scalar identities."""
    nc, nh, n = ints.nc, ints.nh, ints.n
    count = 1 if active_backward is not None else 0
    work_bytes, nq = work['response'], len(ints.b)
    memory_width = max(
        1,
        min(
            int(np.sqrt(work_bytes / (32 * 8))),
            int(work_bytes // (8 * 8 * max(nq, 1))),
        ),
    )
    tile_size = min(1024, memory_width)

    groups = [[0]] if count else []
    for _, indices in groupby(
            range(count, len(sectors)), key=lambda k: sectors[k][0][0, 1] < nc):
        group, pair_count, mode_count = [], 0, 0
        for index in indices:
            pairs, frequencies = sectors[index][:2]
            if (group and max(pair_count + len(pairs),
                              mode_count + len(frequencies)) > tile_size):
                groups.append(group)
                group, pair_count, mode_count = [], 0, 0
            group.append(index)
            pair_count += len(pairs)
            mode_count += len(frequencies)
        if group:
            groups.append(group)

    tiles = []
    for group in groups:
        pairs, frequencies, forward, transition = zip(
            *(sectors[k] for k in group)
        )
        tiles.append((
            np.concatenate(pairs),
            np.concatenate(frequencies),
            sparse.block_diag(forward, format='csc').T,
            sparse.block_diag(transition, format='csc').T,
            0,
            len(tiles) + 1,
            0,
        ))

    if count:
        active_plus = sectors[0][2] + active_backward
        active_minus = sectors[0][2] - active_backward

    response_count = len(tiles)
    virtual, eps = np.arange(nh, n), np.diag(f)
    gaps = eps[virtual][None, :] - eps[:nc, None]
    if np.any(gaps <= 0):
        raise RuntimeError('Nonpositive core-virtual ERPA gap')

    offsets = np.r_[0, np.cumsum([len(tile[0]) for tile in tiles])]
    cache = (
        ints._col(*np.concatenate([tile[0] for tile in tiles]).T)
        if response_count and 8 * nq * offsets[-1] <= work['columns']
        else None
    )
    va_start = next(
        (k for k in range(count, response_count) if tiles[k][0][0, 0] >= nh),
        response_count,
    )
    reuse = (
        cache is not None
        and 8 * max(tile_size, nc, len(virtual))
        * max(offsets[va_start] - offsets[count],
              offsets[-1] - offsets[va_start]) <= work_bytes // 8
    )
    families = (
        [(count, va_start, False), (va_start, response_count, True),
         (0, count, True)]
        if reuse
        else [(0, response_count, True)]
    )

    for first, last, reverse in families:
        if not (first < last and nc and len(virtual)):
            continue
        full, outer = (
            (virtual, np.arange(nc)) if reverse else (np.arange(nc), virtual)
        )
        batch = max(1, tile_size // len(full))
        for start in range(0, len(outer), batch):
            pairs = lib.cartesian_prod((outer[start:start + batch], full))
            if reverse:
                pairs = pairs[:, ::-1]
            identity = 1 / np.sqrt(2.0)
            tiles.append((
                pairs,
                gaps[pairs[:, 1], pairs[:, 0] - nh],
                identity,
                identity,
                first,
                last,
                len(full) if reuse and first >= count else 0,
            ))

    # A complete sector may exceed the target tile size, but must fit workspace.
    rows = max((len(tile[0]) for tile in tiles[count:]), default=0)
    cols = max((len(tile[0]) for tile in tiles[:response_count]), default=0)
    required = 8 * (16 * rows * cols + 2 * nq * (rows + cols))
    if required > work_bytes:
        return None

    energy = 0.0
    for i, (bi, wi, forward_i, transition_i, first, last, span) in enumerate(tiles):
        if count and i == 0:
            continue
        if cache is not None and i < response_count:
            left = cache[:, offsets[i]:offsets[i + 1]]
        else:
            left = ints._col(*bi.T)
        mixed_direct = (
            None if not span
            else left.T @ cache[:, offsets[first]:offsets[last]]
        )

        for j in range(first, min(last, response_count)):
            bj, wj, forward_j, transition_j = tiles[j][:4]
            start = offsets[j] - offsets[first]
            stop = offsets[j + 1] - offsets[first]
            if mixed_direct is not None:
                direct = mixed_direct[:, start:stop]
            else:
                right = (
                    cache[:, offsets[j]:offsets[j + 1]]
                    if cache is not None
                    else ints._col(*bj.T)
                )
                direct = left.T @ right

            reverse_pairs = bj[:, ::-1]
            if count and j == 0:
                forward = ints.raw(
                    bi, bj, f, direct=direct,
                    exchange=_tiled_exchange(ints, bi, bj, work_bytes // 2),
                )
                backward = ints.raw(
                    bi, reverse_pairs, f, direct=direct,
                    exchange=_tiled_exchange(
                        ints, bi, reverse_pairs, work_bytes // 2
                    ),
                )
                coupling = _left_transform(
                    forward_i,
                    forward @ active_plus + backward @ active_minus,
                )
            else:
                if mixed_direct is not None:
                    # Exchange swaps the two indices spanning the same set.
                    active_count = (offsets[last] - offsets[first]) // span
                    blocks = mixed_direct.reshape(-1, span, span, active_count)
                    exchange = blocks[:, start // active_count:stop // active_count]
                    exchange = exchange.swapaxes(1, 2).reshape(direct.shape)
                else:
                    exchange = _tiled_exchange(
                        ints, bi, reverse_pairs, work_bytes // 2
                    )
                backward = ints.raw(
                    bi, reverse_pairs, f, direct=direct, exchange=exchange
                )
                if i == j:
                    backward = np.tril(backward) + np.tril(backward, -1).T
                coupling = 2 * (
                    forward_j @ _left_transform(forward_i, backward).T
                ).T

            kernel = (
                transition_j @ _left_transform(transition_i, direct).T
            ).T
            coupling /= wi[:, None] + wj
            kernel *= coupling
            energy += (2 if i == j else 4) * kernel.sum()

    return float(energy) + _tiled_cv_energy(ints, gaps, work['cv'])


def _tiled_cv_energy(ints, gaps, max_bytes):
    """Occupied-pair weights are 2 below, 1 on, and 0 above the diagonal."""
    nc, nv = gaps.shape
    if not nc or not nv:
        return 0.0

    nq = len(ints.b)
    partners = min(nc, max(1, int(max_bytes // (8 * nv * (3 * nv + nq)))))
    limit = min(max_bytes, 8 * nv * (nq * (partners + 1) + 3 * nv * partners))
    batch = max(
        1,
        min(nc, int(limit / (8 * nv * (np.sqrt(nq * nq + 3 * limit / 8) + nq)))),
    )
    partners = partners if batch == 1 else batch

    energy = 0.0
    for i0, i1 in lib.prange(0, nc, batch):
        left = np.asarray(
            ints.b[:, ints.nh:, i0:i1], order='F'
        ).reshape(nq, -1, order='F')
        for j0, j1 in lib.prange(0, i1, partners):
            if j0 >= i0:
                right = left[:, (j0 - i0) * nv:(j1 - i0) * nv]
            else:
                right = np.asarray(
                    ints.b[:, ints.nh:, j0:j1], order='F'
                ).reshape(nq, -1, order='F')

            direct = (left.T @ right).reshape(i1 - i0, nv, j1 - j0, nv)
            weighted = direct / (
                gaps[i0:i1, :, None, None] + gaps[None, None, j0:j1, :]
            )
            block = (
                2 * np.einsum('iajb,iajb->ij', direct, weighted)
                - np.einsum('ibja,iajb->ij', direct, weighted)
            )
            if j1 <= i0:
                energy -= 2 * block.sum()
            else:
                occupied_i = np.arange(i0, i1)[:, None]
                occupied_j = np.arange(j0, j1)[None, :]
                pair_weights = (
                    2 * (occupied_i > occupied_j) + (occupied_i == occupied_j)
                )
                energy -= np.sum(pair_weights * block)
            del direct, weighted, right
        del left
    return float(energy)


def _correction(ints, f, excited=False, select_active_mode=None,
                return_modes=False, h0_shift=None, thr_sel_act=1e-8,
                thr_q_inact=1e-10, thr_q_virt=1e-7, max_memory=None):
    """Evaluate AC0, optionally resolving one active-active ERPA mode.

    ``select_active_mode`` implements the row-or-column mask used by GAMMCOR's
    AC0D routines. It returns only the contribution associated with that
    active-active response mode (and excludes the independent core--virtual
    MP2 block). ``return_modes`` also accumulates all active-mode contributions
    during this same contraction. No additional integral contractions are
    needed. ``h0_shift`` is an independently recomputed diagonal H0 shift, used
    to validate AC0D's cached denominators against full response reconstruction.
    """
    nc, na, nh, n = ints.nc, ints.na, ints.nh, ints.n
    if nc == 0 and nh == n:
        if return_modes:
            empty = {
                'pairs': np.empty((0, 2), int),
                'omega': np.empty(0),
                'x': np.empty((0, 0)),
                'y': np.empty((0, 0)),
                'corrections': np.empty(0),
                'energy_terms': [],
            }
            return 0.0, empty
        return 0.0

    # --- 1. Screen orbital-pair blocks and solve zeroth-order ERPA ---
    occ = ints.occ
    c = np.sqrt(occ) * np.where(occ < 0.5, -1, 1)

    def _accepted(p, q):
        if (nc <= p < nh and nc <= q < nh and occ[p]
                and abs(occ[p] - occ[q]) / occ[p] < thr_sel_act):
            return False
        return (
            abs(occ[p] + occ[q] - 2) > thr_q_inact
            and abs(occ[p] + occ[q]) > thr_q_virt
        )

    aa = [(p, q) for q in range(nc, nh) for p in range(q + 1, nh)
          if _accepted(p, q)]
    rawblocks = [aa]
    rawblocks += [[(p, q) for p in range(nc, nh) if _accepted(p, q)]
                  for q in range(nc)]
    rawblocks += [[(p, q) for q in range(nc, nh) if _accepted(p, q)]
                  for p in range(nh, n)]
    blocks = [np.array(b, dtype=int) for b in rawblocks if b]

    zero_f = f
    if h0_shift is not None:
        zero_f = f.copy()
        zero_f[np.diag_indices(n)] += h0_shift

    energy_terms = []
    weights, ps, ts = [], [], []
    ma = None
    active_x = active_y = None
    for b in blocks:
        fw = ints.raw(b, b, zero_f, True)
        bw = ints.raw(b, b[:, ::-1], zero_f, True)
        cp = c[b[:, 0]] + c[b[:, 1]]
        cm = c[b[:, 0]] - c[b[:, 1]]
        plus = (fw + bw) / np.outer(cp, cp)
        minus = (fw - bw) / np.outer(cm, cm)
        plus = np.tril(plus) + np.tril(plus, -1).T
        minus = np.tril(minus) + np.tril(minus, -1).T
        omega, x, y = (_erpa_excited if excited else _erpa)(plus, minus)
        if not weights:
            active_x = x.copy()
            active_y = y.copy()
        p = x / cp[:, None]
        m = y / cm[:, None]
        if len(aa) and not weights:
            ma = m
        elif not np.allclose(p, -m, atol=1e-8, rtol=1e-8):
            raise RuntimeError(
                'Unexpected non-active zero-order ERPA backward amplitude'
            )
        weights.append(omega)
        ps.append(p)
        ts.append(cp[:, None] * y)

    count = len(aa)
    if (ints.b is not None and max_memory is not None
            and select_active_mode is None and not return_modes
            and h0_shift is None):
        available = max(0, int((max_memory - lib.current_memory()[0]) * 1e6))
        if available:
            sectors = []
            for pairs, omega, forward, transition in zip(
                    blocks, weights, ps, ts):
                keep = omega > 0
                sectors.append(
                    (pairs, omega[keep], forward[:, keep], transition[:, keep])
                )
            active_backward = None if not count else ma[:, weights[0] > 0]
            work = {
                'response': available // 4,
                'columns': available // 8,
                'cv': available // 8,
            }
            energy = _tiled_energy(ints, f, sectors, active_backward, work)
            if energy is not None:
                return energy

    # --- 2. Couplings within small sectors (AA, CA, VA) ---
    mode_corr = np.zeros(count) if return_modes else None
    energy = 0.0
    transition_factors = None
    pair_factors = None

    if blocks:
        pairs = np.concatenate(blocks)
        omega = np.concatenate(weights)
        non = pairs[count:]
        pn = sparse.block_diag(ps[1:] if count else ps, format='csr')
        transition = sparse.block_diag(ts, format='csr')
        coupling = np.zeros((len(pairs), len(pairs)))

        if len(non):
            backward = ints.raw(non, non[:, ::-1], f)
            backward = np.tril(backward) + np.tril(backward, -1).T
            coupling[count:, count:] = 2 * (pn.T @ _right(backward, pn))
        if count and len(non):
            forward = ints.raw(non, pairs[:count], f)
            backward = ints.raw(non, pairs[:count, ::-1], f)
            cross = pn.T @ (forward @ (ps[0] + ma) + backward @ (ps[0] - ma))
            coupling[count:, :count] = cross
            coupling[:count, count:] = cross.T

        if ints.b is not None and max_memory is not None:
            factor_bytes = ints.b.shape[0] * len(pairs) * ints.b.itemsize
            kernel_bytes = len(pairs)**2 * ints.b.itemsize
            avail_mb = max_memory - lib.current_memory()[0]
            if (2 * factor_bytes + kernel_bytes) / 1e6 <= avail_mb:
                # Transform the DF factor once. The same transformed columns
                # also enter every coupling to a core-virtual orbital pair.
                pair_factors = ints._col(*pairs.T)
                transition_factors = _right(pair_factors, transition)

        if transition_factors is None:
            kernel = ints.pair_kernel(pairs, pairs)
            kernel[:count, :count] = 0
            kernel = transition.T @ _right(kernel, transition)
        else:
            kernel = transition_factors.T @ transition_factors
            # The transition transform is block diagonal and preserves AA.
            kernel[:count, :count] = 0

        if return_modes and count:
            numerator = 2 * (
                kernel[:count, count:] * coupling[:count, count:]
                + (kernel[count:, :count] * coupling[count:, :count]).T
            )
            # Non-active blocks shift rigidly with external orbital energy.
            external = np.array(
                [b[0, 1] if b[0, 1] < nc else b[0, 0]
                 for b in blocks[1:] for _ in b],
                dtype=int,
            )
            signs = np.where(external < nc, -1.0, 1.0)
            energy_terms.append(
                (numerator, omega[count:].copy(), external, signs, None)
            )

        den = omega[:, None] + omega
        good = (omega[:, None] > 0) & (omega > 0)
        if select_active_mode is not None:
            if not 0 <= select_active_mode < count:
                raise IndexError(
                    'active ERPA mode outside the active-active block'
                )
            selected = np.zeros(len(pairs), dtype=bool)
            selected[select_active_mode] = True
            good &= selected[:, None] | selected[None, :]

        terms = kernel * np.divide(
            coupling, den, out=np.zeros_like(coupling), where=good
        )
        energy = 2 * np.sum(terms)
        if return_modes and count:
            # A mode selects its row OR column, not their double-counted sum.
            mode_corr += 2 * (
                terms[:count, :].sum(axis=1)
                + terms[:, :count].sum(axis=0)
                - terms.diagonal()[:count]
            )
        del terms
    else:
        pairs = np.empty((0, 2), int)
        omega = np.empty(0)

    # --- 3. Core-virtual vs. small sectors and core-virtual MP2 block ---
    virtual = np.arange(nh, n)
    eps = np.diag(zero_f)
    cv_factors = None
    if ints.b is not None and nc > 1 and len(virtual):
        # Each core orbital is reused across many pairs. Pack its (aux,
        # virtual) block once when remaining memory can hold the extra copy.
        n_packed = nh if len(pairs) else nc
        factors = ints.b[:, nh:, :n_packed].transpose(2, 0, 1)
        pair_workspace = 4 * len(virtual)**2 * factors.itemsize
        if max_memory is not None and (
                (factors.nbytes + pair_workspace) / 1e6
                <= max_memory - lib.current_memory()[0]):
            cv_factors = np.ascontiguousarray(factors)

    mixed_columns = []
    if len(pairs):
        if len(non):
            mixed_columns.append((non[:, ::-1], slice(count, None)))
        if count:
            mixed_columns.extend((
                (pairs[:count], slice(None, count)),
                (pairs[:count, ::-1], slice(None, count)),
            ))

    mixed_groups = []
    right_columns = {}
    for cols, _ in mixed_columns:
        groups = []
        if cv_factors is not None:
            for p in np.unique(cols[:, 0]):
                indices = np.flatnonzero(cols[:, 0] == p)
                q = cols[indices, 1]
                key = None if np.array_equal(q, virtual) else tuple(q)
                right_columns.setdefault(key, len(right_columns))
                groups.append((p, indices, right_columns[key]))
        packed = []
        if groups:
            groups, packed = _pack_ca_exchange(
                groups, cv_factors, nc, max_memory
            )
        mixed_groups.append((groups, packed))

    for i in range(nc):
        cv = np.column_stack((virtual, np.full(len(virtual), i)))
        gap = eps[virtual] - eps[i]
        if np.any(gap <= 0):
            raise RuntimeError('Nonpositive core-virtual ERPA gap')

        if len(pairs):
            direct = None
            if pair_factors is not None:
                cv_block = (
                    ints._col(*cv.T) if cv_factors is None else cv_factors[i]
                )
                # Reversing an orbital pair leaves its direct integral intact.
                direct = cv_block.T @ pair_factors

            right_blocks = [
                cv_factors[i] if column is None
                else ints._col(np.asarray(column), i)
                for column in right_columns
            ]
            raw_blocks = []
            for (cols, columns), (groups, packed) in zip(
                    mixed_columns, mixed_groups):
                exchange = None
                if groups or packed:
                    exchange = np.empty((len(virtual), len(cols)))
                    for p, indices, right in groups:
                        exchange[:, indices] = (
                            cv_factors[p].T @ right_blocks[right]
                        )
                    for left, index_groups, right in packed:
                        blocks = (left @ right_blocks[right]).reshape(
                            len(index_groups), len(virtual), -1
                        )
                        for indices, block in zip(index_groups, blocks):
                            exchange[:, indices] = block
                direct_block = None if direct is None else direct[:, columns]
                raw_blocks.append(
                    ints.raw(cv, cols, f, exchange=exchange, direct=direct_block)
                )

            coupling = np.zeros((len(cv), len(pairs)))
            if len(non):
                coupling[:, count:] = np.sqrt(2) * _right(raw_blocks[0], pn)
            if count:
                fw, bw = raw_blocks[-2:]
                coupling[:, :count] = (
                    fw @ (ps[0] + ma) + bw @ (ps[0] - ma)
                ) / np.sqrt(2)

            if transition_factors is None:
                kernel = _right(ints.pair_kernel(cv, pairs), transition)
            else:
                kernel = cv_block.T @ transition_factors
            kernel /= np.sqrt(2)

            cvgood = omega[None, :] > 0
            if select_active_mode is not None:
                selected = np.zeros(len(pairs), dtype=bool)
                selected[select_active_mode] = True
                cvgood &= selected[None, :]

            if return_modes and count:
                energy_terms.append((
                    4 * (kernel[:, :count] * coupling[:, :count]).T,
                    gap.copy(), virtual, np.ones(len(virtual)), i,
                ))

            terms = kernel * np.divide(
                coupling, gap[:, None] + omega,
                out=np.zeros_like(coupling), where=cvgood,
            )
            energy += 4 * np.sum(terms)
            if return_modes and count:
                mode_corr += 4 * terms[:, :count].sum(axis=0)
            del terms

        if select_active_mode is not None:
            continue

        for j in range(i + 1):
            if cv_factors is None:
                other = np.column_stack((virtual, np.full(len(virtual), j)))
                direct = ints.pair_kernel(cv, other)
            else:
                direct = cv_factors[i].T @ cv_factors[j]
            if ints.b is not None:
                # (a j|b i) = (b i|a j) in the DF contraction
                exchange = direct.T
            else:
                exchange = ints.eri[virtual[:, None], j, virtual[None, :], i]

            denom = gap[:, None] + eps[nh:][None, :]
            denom -= eps[j]
            terms = 2 * direct
            terms -= exchange
            terms *= direct
            terms /= denom
            energy -= (1 if i == j else 2) * np.sum(terms)

    result = float(energy)
    if return_modes:
        modes = {
            'corrections': mode_corr,
            'energy_terms': energy_terms,
            'pairs': np.array(aa, dtype=int).reshape(-1, 2),
            'omega': (
                np.array([], dtype=float) if not weights else weights[0].copy()
            ),
            'x': np.empty((count, 0)) if active_x is None else active_x,
            'y': np.empty((count, 0)) if active_y is None else active_y,
        }
        return result, modes
    return result


class AC0(lib.StreamObject):
    """Molecular state-specific RHF/CAS-AC0 energy solver.

    ``reference`` is a converged molecular RHF or CASCI/CASSCF object.
    ``with_df=None`` inherits its DF provider; ``False`` selects conventional
    integrals. ``state`` is a zero-based SA-CASSCF or multiroot CASCI index.
    Thresholds and memory limits follow the shared ERPA implementation.

    Attributes:
        e_ref: Reconstructed reference energy for the chosen integral backend.
        e_corr: AC0 correlation energy.
        e_tot: Sum of reference and correlation energies.
        e_reference_input: Selected state energy stored on the input reference.
        reference_energy_shift: Difference between reconstructed and input energy.

    Periodic references use ``embed_sim.pbc.ac0.AC0``. Both classes share this
    energy kernel; the periodic subclass overrides Hamiltonian/integral setup.
    """

    _keys = {
        'reference', 'with_df', 'mol', 'stdout', 'verbose', 'max_memory',
        'threads', 'state', 'thr_sel_act', 'thr_q_inact', 'thr_q_virt',
        'e_reference_input',
        'reference_energy_shift', 'integral_representation', 'factor_shape',
        'e_ref', 'e_corr', 'e_tot', 'e_casscf', 'converged',
    }

    def __init__(self, reference, with_df=None, verbose=None, max_memory=None,
                 threads=None, state=None, thr_sel_act=1e-8,
                 thr_q_inact=1e-10, thr_q_virt=1e-7):
        self.reference = reference
        self.with_df = with_df
        self.mol = reference.mol
        self.stdout = reference.stdout
        self.verbose = reference.verbose if verbose is None else verbose
        self.max_memory = (
            reference.max_memory if max_memory is None else max_memory
        )
        self.threads = threads
        self.state = state
        self.thr_sel_act = thr_sel_act
        self.thr_q_inact = thr_q_inact
        self.thr_q_virt = thr_q_virt
        self.e_reference_input = None
        self.reference_energy_shift = None
        self.integral_representation = None

        self.e_ref = None
        self.e_corr = None
        self.e_tot = None
        self.e_casscf = None
        self.converged = False
        self.factor_shape = None

    def dump_flags(self, verbose=None):
        """Log CAS-AC0 configuration parameters."""
        log = logger.new_logger(self, verbose)
        log.info('')
        log.info('******** %s ********', self.__class__)
        log.info('state = %s', self.state)
        log.info('with_df = %s', self.with_df)
        log.info('thr_sel_act = %g', self.thr_sel_act)
        log.info('thr_q_inact = %g', self.thr_q_inact)
        log.info('thr_q_virt = %g', self.thr_q_virt)
        log.info('max_memory = %s MB (current use %s MB)',
                 self.max_memory, lib.current_memory()[0])
        return self

    def density_fit(self, auxbasis=None):
        """Enable density fitting using an auxiliary basis."""
        from pyscf import df
        self.with_df = df.DF(self.mol, auxbasis=auxbasis)
        self.with_df.max_memory = self.max_memory
        return self

    def kernel(self):
        with lib.with_omp_threads(self.threads):
            return self._kernel()

    def nuc_grad_method(self):
        """Return analytic nuclear gradients in Hartree/Bohr.

        Molecular references only. Supports unfrozen all-electron
        CASSCF/SA-CASSCF state 0 and the conventional RHF/MP2 limit.
        See :mod:`embed_sim.grad.ac0` for the
        natural-occupation, ERPA stability and integral-backend restrictions.
        """
        from embed_sim.grad.ac0 import Gradients
        return Gradients(self)

    Gradients = nuc_grad_method

    def reset(self, mol=None):
        """Reset the reference/backends and discard geometry-dependent caches.

        The reference must be converged again before evaluating AC0 at a new
        geometry. Gradient scanners perform that reference calculation.
        """
        self.reference.reset(mol)
        self.mol = self.reference.mol
        if mol is not None:
            self.reference.converged = False
        if self.with_df is not None and self.with_df is not False:
            self.with_df.reset(mol)
        self.e_ref = None
        self.e_corr = None
        self.e_tot = None
        self.e_casscf = None
        self.converged = False
        self.e_reference_input = None
        self.reference_energy_shift = None
        self.integral_representation = None
        self.factor_shape = None
        for name in (
                '_state_rdm12', '_state_fock_ao', '_response_modes',
                '_ints', '_fock', 'mo_coeff', 'natural_occ'):
            self.__dict__.pop(name, None)
        return self

    def _cas_rdms(self, ref, is_sa, is_multiroot):
        solver = ref.fcisolver
        if not (is_sa or is_multiroot):
            if self.state not in (None, 0):
                raise IndexError(
                    'A state-specific CASSCF reference has only state 0'
                )
            self.state = 0
            self.e_casscf = float(ref.e_tot)
            return solver.make_rdm12(ref.ci, ref.ncas, ref.nelecas)

        state = self.state
        if state is None:
            raise ValueError(
                'Multistate CAS AC0 requires a zero-based state index; '
                'use AC0(mc, state=i) or get_cas_ac0_energies(mc)'
            )
        if (isinstance(state, (bool, np.bool_))
                or not isinstance(state, (int, np.integer))):
            raise TypeError('state must be a zero-based integer index')
        nstates = len(ref.ci)
        if not 0 <= state < nstates:
            raise IndexError(
                f'state {state} outside multistate CAS range 0..{nstates - 1}'
            )
        self.state = state = int(state)

        if is_sa:
            if not hasattr(solver, 'states_make_rdm12'):
                raise TypeError(
                    'SA-CASSCF FCI solver does not provide states_make_rdm12'
                )
            energies = getattr(
                ref, 'e_states', getattr(solver, 'e_states', None)
            )
        else:
            energies = ref.e_tot
        self.e_casscf = None if energies is None else float(energies[state])

        if hasattr(self, '_state_rdm12'):
            return self._state_rdm12
        if is_sa:
            dm1s, dm2s = solver.states_make_rdm12(
                ref.ci, ref.ncas, ref.nelecas
            )
            return dm1s[state], dm2s[state]
        return solver.make_rdm12(ref.ci[state], ref.ncas, ref.nelecas)

    def _validate_reference(self, mf):
        if hasattr(self.mol, 'pbc_intor'):
            raise TypeError('Periodic references use embed_sim.pbc.ac0.AC0')
        if not isinstance(mf, scf.hf.RHF) or hasattr(mf, 'xc'):
            raise TypeError('AC0 requires real RHF/ROHF or CAS references')

    def _setup_reference(self, mf):
        """Hook for environment-specific Hamiltonian conventions."""

    def _validate_orbitals(self, mf, mo, overlap):
        """Additional environment-specific orbital checks."""

    def _validate_density(self, mf, density, overlap):
        """Additional environment-specific density checks."""

    def _resolve_backend(self, ref, mf, dense_uses_parent=False):
        forced = self.with_df is False
        backend = None if forced else self.with_df
        if backend is None and (not forced or dense_uses_parent):
            backend = getattr(ref, 'with_df', None)
            if backend is None:
                backend = getattr(mf, 'with_df', None)
        if backend is False:
            backend = None
        ao_eri = getattr(mf, '_eri', None)
        if ao_eri is None:
            ao_eri = getattr(ref, '_eri', None)
        if ao_eri is not None and np.iscomplexobj(ao_eri):
            if np.max(abs(np.asarray(ao_eri).imag)) > 1e-10:
                raise TypeError('Complex AO integrals are not supported')
            ao_eri = np.asarray(ao_eri).real
        return backend, forced, ao_eri

    def _uses_df_factors(self, backend, forced):
        return backend is not None and not forced

    def _prepare_backend(self, backend, use_3c):
        """Hook for backend-specific integral initialization."""

    def _get_naoaux(self, backend, use_3c):
        return backend.get_naoaux() if use_3c else 0

    def _build_hamiltonian(self, mf, backend, ao_eri, forced, density, overlap):
        hcore = mf.get_hcore()
        if hasattr(self, '_state_fock_ao'):
            fao = self._state_fock_ao
        else:
            provider = mf if backend is None else backend
            if forced and getattr(mf, 'with_df', None) is not None:
                provider = mf.undo_df()
            j, k = provider.get_jk(dm=density, hermi=1)
            fao = hcore + j - 0.5 * k
        return hcore, fao, mf.energy_nuc()

    def _make_integrals(self, mf, mo, nc, na, dm2, occ, backend, forced,
                        ao_eri):
        return _Integrals(
            mf, mo, nc, na, dm2, occ, backend,
            max_memory=self.max_memory, ao_eri=ao_eri,
        )

    def _kernel(self):
        self.converged = False
        ref = self.reference
        iscas = isinstance(ref, mcscf.casci.CASBase)

        if (self.max_memory is None or not np.isfinite(self.max_memory)
                or self.max_memory <= 0):
            raise ValueError('max_memory must be finite and positive (MB)')

        is_sa = isinstance(ref, mcscf.addons.StateAverageMCSCFSolver)
        is_multiroot = (
            iscas and not is_sa and np.asarray(ref.e_tot).ndim == 1
        )
        mf = ref._scf if iscas else ref
        self._validate_reference(mf)

        if not ref.converged:
            raise ValueError('Reference is not converged')
        if np.iscomplexobj(ref.mo_coeff):
            raise TypeError('Complex orbitals are not supported')

        self._setup_reference(mf)
        self.dump_flags()

        if iscas:
            nc, na = ref.ncore, ref.ncas
            dm1, dm2 = self._cas_rdms(ref, is_sa, is_multiroot)
        else:
            if self.state not in (None, 0):
                raise IndexError('An SCF reference has only state 0')
            self.state = 0
            self.e_casscf = float(ref.e_tot)
            if np.any(ref.mo_occ == 1):
                raise TypeError('Supply a CAS reference for open-shell AC0')
            valid_occ = np.isclose(ref.mo_occ, 0) | np.isclose(ref.mo_occ, 2)
            if not np.all(valid_occ):
                raise ValueError(
                    'RHF AC0 requires integer 0/2 occupations; supply a CAS '
                    'reference for an open-shell state'
                )
            nc = np.count_nonzero(np.isclose(ref.mo_occ, 2))
            na = 0
            dm1, dm2 = np.empty((0, 0)), np.empty((0,) * 4)

        mo = np.array(ref.mo_coeff, copy=True)
        # Matrix-only impurity/Hubbard references may use an atomless Mole.
        # Their overlap provider defines the actual one-particle dimension.
        overlap = np.asarray(mf.get_ovlp())
        if (mo.ndim != 2 or overlap.ndim != 2
                or overlap.shape != (mo.shape[0], mo.shape[0])):
            raise ValueError('Reference orbitals have incompatible AO dimensions')
        n = mo.shape[1]
        nh = nc + na
        if not 0 <= nc <= nh <= n:
            raise ValueError('Reference core/active spaces exceed the MO dimension')
        self._validate_orbitals(mf, mo, overlap)
        if na and np.max(abs(dm1 - np.diag(np.diag(dm1)))) > 1e-10:
            occ, u = np.linalg.eigh(dm1)
            u = u[:, ::-1]
            dm1 = np.diag(occ[::-1])
            mo[:, nc:nh] = mo[:, nc:nh] @ u
            dm2 = np.einsum(
                'pqrs,pi,qj,rk,sl->ijkl', dm2, u, u, u, u, optimize=True
            )

        occ = np.r_[np.ones(nc), np.diag(dm1) * 0.5, np.zeros(n - nh)]
        if np.any(occ < -1e-10) or np.any(occ > 1 + 1e-10):
            raise ValueError('Invalid natural occupations')
        occ = np.clip(occ, 0, 1)
        if (not np.all(np.isfinite(dm1)) or not np.all(np.isfinite(dm2))
                or np.iscomplexobj(dm2)):
            raise ValueError('Real finite reference densities are required')

        backend, forced_conventional, ao_eri = self._resolve_backend(ref, mf)
        use_3c = self._uses_df_factors(backend, forced_conventional)
        self._prepare_backend(backend, use_3c)

        # Persistent factors plus cumulant and small-sector work arrays.
        nq = self._get_naoaux(backend, use_3c)
        small = na * (n - na) + na * (na - 1) // 2
        workspace = 8 * (
            nq * n * nh
            + 5 * n * n * na * na
            + 6 * small * small
            + (0 if use_3c else n**4)
        ) / 1e6
        if workspace > self.max_memory - lib.current_memory()[0]:
            raise MemoryError(
                f'Estimated AC0 workspace {workspace:.0f} MB exceeds '
                f'available memory'
            )

        density = (mo * (2 * occ)) @ mo.T
        self._validate_density(mf, density, overlap)
        hcore, fao, nuclear_energy = self._build_hamiltonian(
            mf, backend, ao_eri, forced_conventional, density, overlap
        )

        f = mo.T @ fao @ mo
        for domain in (slice(0, nc), slice(nh, n)):
            block = f[domain, domain]
            if len(block):
                mo[:, domain] = mo[:, domain] @ np.linalg.eigh(block)[1]
        f = mo.T @ fao @ mo
        h = mo.T @ hcore @ mo

        self.mo_coeff = mo.copy()
        self.natural_occ = occ.copy()
        ints = self._make_integrals(
            mf, mo, nc, na, dm2, occ, backend, forced_conventional, ao_eri
        )

        active = np.arange(nc, nh)
        va = (
            ints.values(
                active[:, None, None, None],
                active[None, None, :, None],
                active[None, :, None, None],
                active[None, None, None, :],
            )
            if na
            else np.empty((0,) * 4)
        )
        self.e_ref = float(
            nuclear_energy
            + np.dot(occ, np.diag(h + f))
            + np.einsum('pqrs,pqrs->', ints.lam, va)
        )
        self.e_reference_input = self.e_casscf
        self.reference_energy_shift = (
            None if self.e_reference_input is None
            else self.e_ref - self.e_reference_input
        )
        self.integral_representation = (
            'three-center DF' if ints.b is not None else 'four-index MO'
        )
        self._ints = ints
        self._fock = f.copy()
        self._excited_solver = (is_sa or is_multiroot) and self.state > 0

        screening = {
            'thr_sel_act': self.thr_sel_act,
            'thr_q_inact': self.thr_q_inact,
            'thr_q_virt': self.thr_q_virt,
            'max_memory': self.max_memory,
        }
        if getattr(self, '_collect_modes', False):
            self.e_corr, self._response_modes = _correction(
                ints, f, excited=self._excited_solver,
                return_modes=True, **screening,
            )
        else:
            self.e_corr = _correction(
                ints, f, excited=self._excited_solver, **screening
            )

        self.e_tot = self.e_ref + self.e_corr
        if not np.isfinite(self.e_tot):
            raise RuntimeError('Nonfinite AC0 energy')

        self.with_df = False if forced_conventional else backend
        self.converged = True
        self.factor_shape = None if ints.b is None else ints.b.shape
        logger.note(
            self, 'CAS-AC0 state %d energy = %.12f; correlation = %.12f',
            self.state, self.e_tot, self.e_corr,
        )
        return self.e_tot


def get_cas_ac0_energy(mf, mc, state=None, **kwargs):
    """Return one AC0 energy; ``state`` is a zero-based SA-CASSCF index.

    ``mf`` is retained for source compatibility with pyscf-ac0. The SCF
    object associated with ``mc`` is authoritative.
    """
    return AC0(mc, state=state, **kwargs).kernel()

def _get_cas_ac0_energies(mc, states, solver_class, **kwargs):
    """Evaluate selected SA-CASSCF or multiroot CASCI roots.

    ``states=None`` evaluates every state in ``mc.ci``. Explicit state indices
    are zero based and their order (including repetitions) is preserved.
    Keyword options are forwarded to the supplied solver class.
    """
    is_sa = isinstance(mc, mcscf.addons.StateAverageMCSCFSolver)
    is_multiroot = (
        isinstance(mc, mcscf.casci.CASBase)
        and not is_sa
        and np.asarray(mc.e_tot).ndim == 1
    )
    if not (is_sa or is_multiroot):
        raise TypeError(
            'get_cas_ac0_energies requires a state-averaged or multiroot '
            'CAS reference'
        )
    if 'state' in kwargs:
        raise TypeError('pass state indices through states, not kwargs')

    selected = list(range(len(mc.ci)) if states is None else states)
    if is_sa:
        dm1s, dm2s = mc.fcisolver.states_make_rdm12(
            mc.ci, mc.ncas, mc.nelecas
        )
    else:
        rdms = [
            mc.fcisolver.make_rdm12(ci, mc.ncas, mc.nelecas) for ci in mc.ci
        ]
        dm1s = [rdm[0] for rdm in rdms]
        dm2s = [rdm[1] for rdm in rdms]

    energies = []
    for state in selected:
        obj = solver_class(mc, state=state, **kwargs)
        if (isinstance(state, (int, np.integer))
                and not isinstance(state, (bool, np.bool_))
                and 0 <= int(state) < len(mc.ci)):
            obj._state_rdm12 = (dm1s[int(state)], dm2s[int(state)])
        energies.append(obj.kernel())
    return np.asarray(energies)


def get_cas_ac0_energies(mc, states=None, **kwargs):
    """Evaluate selected molecular SA-CASSCF or multiroot CASCI states."""
    return _get_cas_ac0_energies(mc, states, AC0, **kwargs)
