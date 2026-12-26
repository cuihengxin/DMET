"""Exact ccvv LHS couplings in independent core/virtual pair coordinates.

Global amplitudes remain in pair coordinates. Bounded three-dimensional
panels feed BLAS; no (core,core,vir,vir) array is allocated. The +/- normalization matches caspt2's vector basis.
"""
import functools
import numpy as np


@functools.lru_cache(maxsize=8)
def pair_plan(ncore, nvir):
    ci, cj = np.triu_indices(ncore)
    vi, vj = np.triu_indices(nvir)
    li, lj = np.tril_indices(ncore, -1)
    ai, aj = np.tril_indices(nvir, -1)
    minus_rows = np.full((ncore, ncore), -1, dtype=int)
    minus_rows[li, lj] = np.arange(len(li))
    norm_virtual = np.sqrt(1.+(vi != vj))
    return ci, cj, vi, vj, ai, aj, minus_rows, norm_virtual


class PackedCCVV:
    def __init__(self, plus, minus, ncore, nvir, context=None, projected=False):
        self.plus, self.minus = plus, minus
        self.ncore, self.nvir = ncore, nvir
        self.plan = pair_plan(ncore, nvir)
        self.context = context
        self.projected = projected


class PackedContext:
    """Reference-local coefficients for structured pair maps."""
    def __init__(self, fca, fcv, hp_av):
        self.fca, self.fcv, self.hp_av = (np.array(x, copy=True) for x in (fca, fcv, hp_av))
        self.lower_core = np.tril_indices(fca.shape[0], -1)
        for array in (self.fca, self.fcv, self.hp_av):
            array.flags.writeable = False


def lhs_couplings(packed, fca, fcv, hp_av, hp_acvv, hp_cv, t_ccav,
                  ht_cv, ht_acvv, newt_ccav, ec, ev, skip_diagonal=False):
    """Apply the pair maps with bounded 3-D tiles and BLAS; never expand ccvv."""
    ci, cj, va, vb, la, lb, _, norm_v = packed.plan
    nc, nv, na = packed.ncore, packed.nvir, fca.shape[1]
    plus, minus = np.zeros_like(packed.plus), np.zeros_like(packed.minus)
    root2, root3 = np.sqrt(2.), np.sqrt(3.)
    if nc == 0 or nv == 0:
        return PackedCCVV(plus, minus, nc, nv, packed.context, projected=True)
    if na:
        context = packed.context or PackedContext(fca, fcv, hp_av)
        fca, fcv, hp_av = context.fca, context.fcv, context.hp_av
        li, lj = context.lower_core
        # acvv <-> ccvv: contract the factored core map in virtual-pair
        # panels. The scratch has shape (core, core, pair-panel), not ccvv.
        panel = max(1, 262144//max(1, nc*nc))
        for antisym, left, right, aa, bb, source, target in (
                (False,ci,cj,va,vb,packed.plus,plus),
                (True,li,lj,la,lb,packed.minus,minus)):
            ncscale = np.full(len(left), root2) if antisym else np.sqrt(1.+(left != right))
            for start in range(0,len(aa),panel):
                stop = min(len(aa),start+panel)
                av,bv = aa[start:stop],bb[start:stop]
                width = stop-start
                tile = np.zeros((nc,nc,width),dtype=source.dtype)
                tile[right,left] = source[:,start:stop]/ncscale[:,None]
                off = left != right
                tile[left[off],right[off]] = ((-1. if antisym else 1.)
                    *source[off,start:stop]/root2)
                coefficients = (fca.T @ tile.reshape(nc,-1)).reshape(na,nc,width)
                if antisym:
                    ht_acvv[:,:,av,bv] += coefficients/np.sqrt(6.)
                    ht_acvv[:,:,bv,av] -= coefficients/np.sqrt(6.)
                    weights = (hp_acvv[:,:,av,bv]-hp_acvv[:,:,bv,av])/root2
                else:
                    vs = norm_v[start:stop]
                    ht_acvv[:,:,av,bv] -= coefficients/vs
                    voff = av != bv
                    ht_acvv[:,:,bv[voff],av[voff]] -= coefficients[:,:,voff]/root2
                    weights = (hp_acvv[:,:,av,bv]+hp_acvv[:,:,bv,av])*(vs/2.)
                tile = (fca @ weights.reshape(na,-1)).reshape(nc,nc,width)
                if antisym:
                    target[:,start:stop] += (tile[right,left]-tile[left,right])/np.sqrt(6.)
                else:
                    target[:,start:stop] += (tile[right,left]+tile[left,right])*(ncscale[:,None]/2.)
        # ccav and acav/acva maps: keep independent core pairs and expand
        # only a bounded batch of virtual matrices, shared by all contractions.
        batch = max(1,min(32,262144//max(1,nv*nv)))
        for antisym,left,right,aa,bb,source,target in (
                (False,ci,cj,va,vb,packed.plus,plus),
                (True,li,lj,la,lb,packed.minus,minus)):
            for start in range(0,len(left),batch):
                stop = min(len(left),start+batch)
                i,j = left[start:stop],right[start:stop]
                off = i != j
                scale = np.full(stop-start,root2) if antisym else np.sqrt(1.+off)
                tile = np.zeros((stop-start,nv,nv),dtype=source.dtype)
                values = source[start:stop]/(root2 if antisym else norm_v)
                tile[:,aa,bb] = values
                voff = aa != bb
                tile[:,bb[voff],aa[voff]] = (-1. if antisym else 1.)*values[:,voff]
                q = hp_av[None] @ tile.transpose(0,2,1)
                if antisym:
                    newt_ccav[i,j] += np.sqrt(1.5)*q
                    newt_ccav[j,i] -= np.sqrt(1.5)*q
                    amplitudes = (t_ccav[i,j]-t_ccav[j,i])/root2
                else:
                    newt_ccav[i,j] -= q/scale[:,None,None]
                    newt_ccav[j[off],i[off]] -= q[off]/root2
                    amplitudes = (t_ccav[i,j]+t_ccav[j,i])*(scale[:,None,None]/2.)
                qi = (tile @ fcv[j,:,None])[:,:,0]
                qj = (tile @ fcv[i,:,None])[:,:,0]
                for k in range(stop-start):
                    if antisym:
                        ht_cv[i[k]] += np.sqrt(1.5)*qi[k]
                        ht_cv[j[k]] -= np.sqrt(1.5)*qj[k]
                    else:
                        ht_cv[i[k]] += qi[k]/scale[k]
                        if off[k]:
                            ht_cv[j[k]] += qj[k]/root2
                tile = amplitudes.transpose(0,2,1) @ hp_av[None]
                if antisym:
                    target[start:stop] += (root3/root2)*(tile[:,aa,bb]-tile[:,bb,aa])
                    values = (hp_cv[i[:,None],aa]*fcv[j[:,None],bb]
                              -hp_cv[i[:,None],bb]*fcv[j[:,None],aa]
                              -hp_cv[j[:,None],aa]*fcv[i[:,None],bb]
                              +hp_cv[j[:,None],bb]*fcv[i[:,None],aa])
                    target[start:stop] += (root3/2.)*values
                else:
                    target[start:stop] -= (tile[:,aa,bb]+tile[:,bb,aa])*(norm_v/2.)
                    values = (hp_cv[i[:,None],aa]*fcv[j[:,None],bb]
                              +hp_cv[i[:,None],bb]*fcv[j[:,None],aa])
                    values[off] += (hp_cv[j[off,None],aa]*fcv[i[off,None],bb]
                                    +hp_cv[j[off,None],bb]*fcv[i[off,None],aa])
                    target[start:stop] += values*(norm_v[None,:]/(2.*scale[:,None]))
    if not skip_diagonal:
        for row,(i,j) in enumerate(zip(ci,cj)):
            plus[row] += (ec[i]+ec[j]-ev[va]-ev[vb])*packed.plus[row]
            if i != j:
                mrow = packed.plan[6][j,i]
                minus[mrow] += (ec[i]+ec[j]-ev[la]-ev[lb])*packed.minus[mrow]
    return PackedCCVV(plus,minus,nc,nv,packed.context,projected=True)
