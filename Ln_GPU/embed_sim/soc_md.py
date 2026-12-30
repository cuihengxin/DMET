"""Full spin-other-orbit and spin-same-orbit AO integrals via Hermite Gaussians.

Expand (grad i x grad j) and k*l in derivatives of their Gaussian products.
Only the independent i>j and k>=l pairs are stored. All Coulomb integrals
and contractions use double precision on the current CUDA device.
"""
from functools import lru_cache
from time import perf_counter
import numpy as np
from scipy import sparse
from pyscf import gto


@lru_cache(None)
def _powers(degree):
    return np.array([(i,j,k) for t in range(degree+1)
                     for i in range(t,-1,-1) for j in range(t-i,-1,-1)
                     for k in [t-i-j]], dtype=np.int32)


def _axis(a, b, pa, pb, inv, u, v):
    # Hermite coefficients and their two AO derivatives along one axis.
    table = np.zeros((a+2,b+2,len(inv),a+b+3))
    table[0,0,:,0] = 1
    for i in range(a+2):
        for j in range(b+2):
            if not (i or j):
                continue
            prev = table[i-1,j] if i else table[i,j-1]
            line = table[i,j]
            line[:] = (pa if i else pb)[:,None]*prev
            line[:,1:] += inv[:,None]*prev[:,:-1]
            line[:,:-1] += np.arange(1,line.shape[1])*prev[:,1:]
    di = -2*u[None,None,:,None]*table[1:,:b+1]
    dj = -2*v[None,None,:,None]*table[:a+1,1:]
    di[1:] += np.arange(1,a+1)[:,None,None,None]*table[:a,:b+1]
    dj[:,1:] += np.arange(1,b+1)[None,:,None,None]*table[:a+1,:b]
    return table[:a+1,:b+1], di, dj


def _shell(mol, s):
    l = mol.bas_angular(s)
    xyz = _powers(l)[l*(l+1)*(l+2)//6:]
    scale = [1/np.sqrt(4*np.pi), np.sqrt(3/(4*np.pi))][l] if l<2 else 1.
    transform = np.eye(len(xyz)) if mol.cart else gto.cart2sph(l, normalized='sp')
    coeff = np.kron(mol._libcint_ctr_coeff(s), transform)*scale
    return l, xyz, coeff, mol.bas_exp(s), mol.bas_coord(s)


def _pair(shell_a, shell_b):
    a, ia, ca, alpha, A = shell_a
    b, ib, cb, beta, B = shell_b
    u,v = (x.ravel() for x in np.meshgrid(alpha,beta,indexing='ij'))
    p = u+v
    h = _powers(a+b+1)
    pa = (v/p)[:,None]*(B-A)
    pb = -(u/p)[:,None]*(B-A)
    xyz = []
    for axis in range(3):
        plain, di, dj = _axis(a,b,pa[:,axis],pb[:,axis],.5/p,u,v)
        # Shape (primitive pair, Hermite index, cart i, cart j).
        key = (ia[:,axis,None,None],ib[None,:,axis,None],slice(None),h[None,None,:,axis])
        xyz.append(tuple(t[key].transpose(3,2,0,1) for t in (plain,di,dj)))
    prefactor = np.exp(-u*v/p*np.dot(A-B,A-B))/p
    centres = np.column_stack((A+pa,p,prefactor))
    ni,nj = ca.shape[1],cb.shape[1]
    # Preserve the primitive pair in the coefficients until after Coulomb evaluation.
    def expand(products):
        buf = products.reshape(len(alpha),len(beta),-1,len(ia),len(ib))
        weights = ca.reshape(len(alpha),len(ia),ni)
        other = cb.reshape(len(beta),len(ib),nj)
        tmp = weights.transpose(0,2,1)[:,None,None] @ buf
        return (tmp @ other[None,:,None]).reshape(-1,ni*nj).T
    normal = expand(xyz[0][0]*xyz[1][0]*xyz[2][0])
    cross = []
    for x,y,z in [(0,1,2),(1,2,0),(2,0,1)]:
        cross.append(expand(xyz[x][0]*(xyz[y][1]*xyz[z][2]-xyz[y][2]*xyz[z][1])))
    return centres, h, normal, cross

def _expansion(mol):
    """Block diagonal AO-to-Hermite transforms. Keep only populated columns."""
    shells = [_shell(mol, s) for s in range(mol.nbas)]
    loc = mol.ao_loc_nr()
    centres, bra, ket, ij, kl = [], [], [], [], []
    left, right = [], []
    offset = 0
    for i, si in enumerate(shells):
        for j in range(i+1):
            sj = shells[j]
            ni,nj = si[2].shape[1],sj[2].shape[1]
            p,h,prod,grad = _pair(si,sj)
            # For the same shell the two primitive orderings have exactly
            # the same product centre, exponent and Gaussian attenuation.
            # Combine their coefficients separately for each oriented AO pair.
            if i == j and len(si[3]) > 1:
                count = len(si[3])
                u,v = np.tril_indices(count)
                take = u*count+v
                swap = v*count+u
                def fold(block):
                    a = block.reshape(len(block),count**2,len(h))
                    out = a[:,take,:]
                    out[:,u!=v,:] += a[:,swap[u!=v],:]
                    return out.reshape(len(block),-1)
                p = p[take]
                prod = fold(prod)
                grad = [fold(x) for x in grad]
            idx = np.arange(ni*nj)
            a, b = idx//nj + loc[i], idx%nj + loc[j]
            info = np.column_stack((np.repeat(np.arange(len(p))+offset,len(h)),
                                    np.tile(h,(len(p),1)))).astype(np.int32)
            centres.append(p)
            offset += len(p)
            for arrays, mask, maps, labels, indices in [
                    (grad, a>b, left, bra, ij), ([prod], a>=b, right, ket, kl)]:
                if not mask.any():
                    continue
                block = sparse.vstack([sparse.csr_matrix(t[mask]) for t in arrays],format='csr')
                used = np.bincount(block.indices,minlength=block.shape[1]) > 0
                used &= np.repeat(p[:,4] != 0, len(h))
                maps.append(block[:,used])
                labels.append(info[used])
                indices.append(np.column_stack((a[mask],b[mask])))
    if not left or not any(len(x) for x in bra):
        return None
    return (np.vstack(centres), np.vstack(bra),np.vstack(ket),
            sparse.block_diag(left,format='csr'), sparse.block_diag(right,format='csr'),
            np.vstack(ij),np.vstack(kl),[len(x) for x in ij])


def _device_integrals(mol, dm):
    import cupy as cp
    import os
    pool = cp.get_default_memory_pool()
    free = cp.cuda.runtime.memGetInfo()[0] + pool.free_bytes()
    if pool.get_limit():
        free = min(free, pool.get_limit()-pool.used_bytes())
    limit = int(os.getenv('AIMP_SOC_MB','0')) * 2**20
    budget = min(free, limit or free)
    while budget >= 2**20:
        try:
            return _compute_soc(mol, dm, budget)
        except (cp.cuda.memory.OutOfMemoryError,cp.cuda.runtime.CUDARuntimeError) as exc:
            if getattr(exc,"status",2) != 2:
                raise
            budget //= 2
        except cp.cuda.runtime.CUDARuntimeError as exc:
            if exc.status != 2:
                raise
            budget //= 2
        print('SOC retry with',budget//2**20,'MiB',flush=True)
    raise MemoryError('Insufficient GPU memory for SOC working arrays')


def _compute_soc(mol, dm, budget):
    import cupy as cp
    from cupyx.scipy.sparse import csr_matrix
    from pathlib import Path
    start = perf_counter()
    if mol.nao == 1:
        return tuple(np.zeros((3,1,1)) for _ in range(3))
    data = _expansion(mol)
    if data is None:
        return tuple(np.zeros((3,mol.nao,mol.nao)) for _ in range(3))
    centres, bra, ket, left, right, ij, kl, sizes = data
    del data
    order = int(bra[:,1:].sum(1).max()+ket[:,1:].sum(1).max())
    if order > 18:
        raise ValueError('SOC CUDA supports combined Hermite order through 18')
    code = Path(__file__).with_suffix('.cu').read_text()
    module = cp.RawModule(code=code)
    boys = module.get_function('boys')
    coulomb = module.get_function('coulomb')
    contract_left = module.get_function('contract_left')
    contract_k = module.get_function('contract_k')
    centres = cp.asarray(centres)
    n = mol.nao
    k,l = cp.asarray(kl.T)
    # Convert compressed AO pairs back to full matrices only for a row tile.
    lookup = cp.empty((n,n),dtype=cp.int32)
    lookup[k,l] = lookup[l,k] = cp.arange(len(k),dtype=cp.int32)
    d = cp.asarray(dm)
    weight = d[k,l] + cp.where(k==l,0.,d[l,k])
    jmat = cp.zeros((3,n,n),dtype=cp.float64)
    kmat = cp.zeros_like(jmat)
    symmetric = np.array_equal(dm,dm.T)
    kt = kmat if symmetric else cp.zeros_like(jmat)
    stream = cp.cuda.get_current_stream()
    stream.synchronize()
    setup = perf_counter()
    # Shell-pair rows are stored as x,y,z groups. Reorder them for tiled J,K.
    perm = np.concatenate([np.arange(3*s).reshape(3,s).T.ravel()+3*pos
                           for s,pos in zip(sizes,np.cumsum(sizes)-sizes)])
    left = left[perm]
    # Keep the full ket transform resident when possible. Otherwise split
    # Hermite columns in RAM and transfer only participating AO pairs.
    rows = min(512, max(1, budget//(240*len(k))))
    step = rows
    resident = 12*right.nnz + ket.nbytes + 8*512*(len(ket)+(order+1)*len(centres)+len(k))
    panels = []
    if resident < budget*.55:
        panels.append((slice(None), cp.asarray(ket), csr_matrix(right)))
    else:
        matrix = right.tocsc()
        del right
        lo = 0
        while lo < len(ket):
            # Reserve space for sparse coefficients, labels and dense work arrays.
            hi = min(len(ket), lo+max(1,budget//16384),
                     int(np.searchsorted(matrix.indptr, int(matrix.indptr[lo])+budget//100, side='right'))-1)
            if hi <= lo:
                raise MemoryError('SOC budget too small for a Hermite column')
            block = matrix[:,lo:hi]
            active = np.unique(block.indices)
            if len(active):
                panels.append((active, ket[lo:hi], block[active].tocsr()))
            lo = hi
        del matrix
    print('SOC CUDA MiB',budget//2**20,'ket panels',len(panels),'rows',rows,'setup',setup-start,flush=True)

    width_limit = 2048

    def accumulate(coeff, panel, labels, transform):
        first,last = int(coeff.indices.min()),int(coeff.indices.max())+1
        if isinstance(labels,np.ndarray):
            base = int(labels[:,0].min())
            nk = int(labels[:,0].max())-base+1
            ket_gpu = cp.asarray(labels)
            right_gpu = csr_matrix(transform)
        else:
            base, nk = 0, len(centres)
            ket_gpu, right_gpu = labels, transform
        centre_ids = cp.arange(base,base+nk,dtype=cp.int32)
        nket = len(labels)
        def contract_tile(lo, hi):
            a = coeff[:,lo:hi]
            if a.nnz == 0:
                return
            bh = cp.asarray(bra[lo:hi])
            offset = int(bra[lo,0])
            nb = int(bra[hi-1,0])-offset+1
            table = cp.empty((order+1,nb,nk),dtype=cp.float64)
            boys(((nk+127)//128,nb),(128,),
                 (centres,cp.arange(offset,offset+nb,dtype=cp.int32),
                  centre_ids,np.int32(nb),np.int32(nk),
                  np.int32(order),table))
            r = cp.empty((hi-lo,nket),dtype=cp.float64)
            coulomb(((nket+31)//32,(hi-lo+3)//4),(32,4),
                    (centres,bh,ket_gpu,table,np.int32(nb),np.int32(nk),
                     np.int32(offset),np.int32(base),np.int32(nket),np.int32(hi-lo),r))
            del table
            tmp = right_gpu @ r.T
            del r
            active_rows = np.flatnonzero(np.diff(a.indptr)).astype(np.int32)
            block = csr_matrix(a[active_rows])
            buf = cp.ascontiguousarray(tmp.T)
            nc = panel.shape[1]
            contract_left(((nc+127)//128,len(active_rows)),(128,),
                          (block.indptr,block.indices,block.data,buf,np.int32(nc),
                           cp.asarray(active_rows),panel))
            del buf,block
            del tmp

        # Only the final kernel writes panel. A failed allocation before
        # that launch can safely replay the same columns at a smaller width.
        nonlocal width_limit
        lo = first
        while lo < last:
            hi = min(lo+width_limit,last)
            while hi > lo+1:
                span = int(bra[hi-1,0])-int(bra[lo,0])+1
                table_bytes = 8*(order+1)*nk*span
                dense_bytes = 8*(hi-lo)*(nket+2*transform.shape[0])
                if table_bytes+dense_bytes <= .36*budget:
                    break
                hi = lo+(hi-lo)//2
            try:
                contract_tile(lo,hi)
                lo = hi
            except (cp.cuda.memory.OutOfMemoryError, cp.cuda.runtime.CUDARuntimeError) as exc:
                if getattr(exc,'status',2) != 2 or hi-lo == 1:
                    raise
                width_limit = (hi-lo)//2
                print('SOC retry columns',lo,'width',width_limit,flush=True)

    for row in range(0,len(ij),rows):
        end = min(row+rows,len(ij))
        coeff = left[3*row:3*end]
        if not coeff.nnz:
            continue
        xp = np if panels and isinstance(panels[0][0],np.ndarray) else cp
        packed = xp.zeros((3*(end-row),len(k)),dtype=np.float64)
        for active, labels, transform in panels:
            if xp is np:
                panel = cp.zeros((len(packed),transform.shape[0]),dtype=cp.float64)
                accumulate(coeff, panel, labels, transform)
                packed[:,active] += panel.get()
                del panel
            else:
                accumulate(coeff, packed, labels, transform)
        for pos in range(row,end,step):
            stop = min(pos+step,end)
            stripe = cp.asarray(packed[3*(pos-row):3*(stop-row)],order='C')
            i,j = cp.asarray(ij[pos:stop].T)
            values = (stripe @ weight).reshape(-1,3).T
            jmat[:,i,j] = values
            jmat[:,j,i] = -values
            pairs = cp.asarray(ij[pos:stop],dtype=cp.int32,order='C')
            for density, out in [(d,kmat)] if symmetric else [(d,kmat),(d.T,kt)]:
                contract_k(((n+7)//8,stop-pos,3),(32,8),
                           (pairs, lookup, stripe,
                            cp.ascontiguousarray(density),np.int32(n),np.int32(len(k)),out))
            del stripe
        del packed
        if (row//rows+1)%16 == 0 or end == len(ij):
            stream.synchronize()
            print(f'SOC CUDA pairs {end}/{len(ij)} elapsed={perf_counter()-setup:.2f}s',flush=True)
    result = jmat.get(),kmat.get(),-kt.get().transpose(0,2,1)
    print(f'Full SOC CUDA integral+JK={perf_counter()-setup:.3f}s total={perf_counter()-start:.3f}s',flush=True)
    return result
