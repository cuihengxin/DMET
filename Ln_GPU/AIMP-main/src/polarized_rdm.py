"""Spin-free excitation products for fully spin-polarized real CAS wavefunctions."""
import numpy as np
from pyscf.fci import cistring


class PolarizedRDM:
    """Reuse E_pq E_rs |CI> for the three-body RDM and both NEVPT intermediates."""

    @staticmethod
    def fits(n, nelec, free):
        from math import comb
        # Allow a transposed copy, gather workspace and two output buffers.
        return 8 * (4 * comb(n, nelec) * n**4 + 2 * n**6) < free // 2

    def __init__(self, ci, n, nelec, xp):
        self.xp = xp
        self.n = n
        links = cistring.gen_linkstr_index(range(n), int(nelec))
        p, q, source, sign = links.reshape(-1, 4).T
        sign = xp.asarray(sign, dtype=xp.float64)
        dest = np.repeat(np.arange(len(links)), links.shape[1])
        # The link from I to J under E_pq is the reverse link under E_qp.
        idx = (xp.asarray(dest), xp.asarray(q), xp.asarray(p))
        source = xp.asarray(source)
        ket = xp.asarray(ci.ravel())
        first = xp.zeros((len(ket), n, n))
        first[idx] = ket[source] * sign
        pair = xp.zeros((len(ket), n, n, n, n))
        pair[idx] = first[source] * sign[:, None, None]
        self.ket = ket
        self.first = first.transpose(0, 2, 1).reshape(len(ket), n*n)
        self.pair = pair

    def densities(self):
        n = self.n
        pair = self.pair.reshape(len(self.ket), -1)
        one = self.ket @ self.first
        two = self.ket @ pair
        three = self.first.T @ pair
        return tuple(self.xp.asnumpy(x.reshape((n,n)*k))
                     for k,x in enumerate((one,two,three),1))

    def contracted(self, name, eri):
        n = self.n
        left = self.pair.reshape(len(self.ket), -1)
        right = self.pair
        if name == 'NEVPTkern_aedf_ecdf':
            right = right.swapaxes(1,2)
        mat = right.reshape(-1, n**3) @ self.xp.asarray(eri).reshape(n, -1).T
        if name == 'NEVPTkern_aedf_ecdf':
            mat = mat.reshape(-1,n,n).swapaxes(1,2)
        result = (left.T @ mat.reshape(-1, n*n)).reshape((n,)*6)
        return self.xp.asnumpy(result).transpose(3, 2, 1, 0, 4, 5).copy()
