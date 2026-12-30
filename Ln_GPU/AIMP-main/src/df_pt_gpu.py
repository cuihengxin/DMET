"""Real FP64 DF-SC-NEVPT2. Each worker owns a disjoint set of auxiliary rows."""
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from time import perf_counter
import os
import numpy as np


def _stream_core(mc, factors, tile):
    """Contract (ir|js) immediately, using pair symmetry i,j <-> j,i."""
    import cupy as cp
    c = mc.ncore
    o = c + mc.ncas
    v = len(mc.mo_energy) - o
    gap = cp.asarray(mc.mo_energy[:c,None] - mc.mo_energy[None,o:])
    rows = max(1, tile//v)
    totals = cp.zeros(2, dtype=cp.float64)

    def panel(i):
        return cp.asarray(factors[:, i*v:(i+rows)*v])

    for i in range(0,c,rows):
        left = panel(i)
        for j in range(0,i+1,rows):
            right = left if i == j else panel(j)
            x = gap[i:i+rows]
            y = gap[j:j+rows]
            g = (left.T @ right).reshape(len(x),v,len(y),v)
            theta = 2*g - g.swapaxes(1,3)
            totals[0] += (1 if i == j else 2)*cp.sum(g*theta)
            g /= x[:, :, None, None] + y[None, None, :, :]
            totals[1] += (1 if i == j else 2)*cp.sum(g*theta)
            del g,theta,right
        del left
    return tuple(totals.get())


def gpu_eris(mc, mo, device=None):
    import cupy as cp
    import gc
    batch_limit = [256]
    while True:
        try:
            return _build_eris(mc, mo, device, batch_limit)
        except (cp.cuda.memory.OutOfMemoryError, cp.cuda.runtime.CUDARuntimeError) as exc:
            if getattr(exc, 'status', 2) != 2 or batch_limit[0] == 1:
                raise
        # Discard all partial accumulators before replaying the DF iterator.
        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()
        batch_limit[0] //= 2
        print('DF GPU retry with batch cap', batch_limit[0], flush=True)


def _build_eris(mc, mo, device, batch_limit):
    cap = batch_limit[0]
    from cupy.cublas import gemm
    import cupy as cp
    from gpu4pyscf.lib.cupy_helper import unpack_tril

    start = perf_counter()
    fitting = mc._scf.with_df
    c, a = mc.ncore, mc.ncas
    n = mo.shape[1]
    o = c+a
    v = n-o
    if mo.dtype != np.float64 or not c or not v:
        raise ValueError('DF GPU requires real FP64, occupied core and virtual orbitals')
    count = 1 if device is not None else int(os.getenv('AIMP_PT_GPUS','1'))
    if not 1 <= count <= cp.cuda.runtime.getDeviceCount():
        raise ValueError('Check AIMP_PT_GPUS against assigned CUDA devices')
    shapes = {'ppaa': (n,n,a,a), 'papa': (n,a,n,a),
              'pacv': (n,a,c,v), 'cvcv': (c*v,c*v)}
    from pyscf.df.df_jk import _DFHF
    from pyscf.df.df import DF
    mf = mc._scf
    # Only standard full DF-JK can use the same factors for both operators.
    fuse = ((getattr(mf.get_jk, "__func__", None) is _DFHF.get_jk
             or getattr(mf.get_jk, "full_df_jk", False))
            and type(fitting) is DF and not mf.only_dfj and fitting.mol is mc.mol)
    if fuse:
        shapes['vhf_c'] = (n,n)
    block = min(cap, (fitting.get_naoaux()+count-1)//count)
    devices = range(count) if device is None else [device]
    budgets = []
    for card in devices:
        with cp.cuda.Device(card):
            budgets.append(int(cp.cuda.runtime.memGetInfo()[0] * .85))
    budget = min(budgets)
    workspace = max(n, len(mo))**2 * 64
    required = 8 * sum(int(np.prod(shape)) for shape in shapes.values())
    factors = None
    # The full GEMM also creates a temporary as large as the accumulator.
    if required + max(block * workspace, 8*(c*v)**2 + 24*max(n,len(mo))**2) > budget:
        del shapes['cvcv']
        required -= 8*(c*v)**2
        naux = fitting.get_naoaux()
        tile = min(4096, c*v, max(v,16*cap))
        while tile and 8*(2*naux*tile + 4*tile**2) > budget:
            tile //= 2
        block = min(block, (budget-required)//workspace)
        if block < 1 or tile < 1:
            raise MemoryError(f'DF GPU needs {required/2**30:.2f} GiB plus workspace after cvcv offload')
        print('DF streamed cvcv avoided GiB', (c*v)**2*8/2**30, 'tile', tile, 'batch', block, flush=True)
        factor_bytes = 8*naux*c*v
        if cap == 256 and count == 1 and factor_bytes + max(required + block*workspace, 8*tile**2) <= budget:
            with cp.cuda.Device(devices[0]):
                try:
                    factors = cp.empty((naux, c*v), dtype=np.float64)
                except (cp.cuda.memory.OutOfMemoryError, cp.cuda.runtime.CUDARuntimeError) as exc:
                    if getattr(exc, 'status', 2) != 2:
                        raise
        if factors is None:
            factors = np.empty((naux, c*v), dtype=np.float64)

    batch_limit[0] = block

    def allocate(idx):
        with cp.cuda.Device(idx if device is None else device):
            coef = cp.asarray(mo)
            accum = {k:cp.zeros(shape) for k,shape in shapes.items()}
            cp.cuda.get_current_stream().synchronize()
            return coef,accum

    states = [allocate(idx) for idx in range(count)]

    def update(idx, packed, offset):
        with cp.cuda.Device(idx if device is None else device):
            coef, result = states[idx]
            l = coef.T @ unpack_tril(cp.asarray(packed)) @ coef
            if fuse:
                lc = cp.ascontiguousarray(l[:,:,:c]).reshape(-1,n,c)
                trace = cp.trace(l[:,:c,:c],axis1=1,axis2=2)
                result['vhf_c'] += 2*(trace @ l.reshape(len(l),-1)).reshape(n,n)
                x = lc.transpose(0,2,1).reshape(-1,n)
                result['vhf_c'] -= x.T @ x
            pa = cp.ascontiguousarray(l[:,:,c:o]).reshape(len(l),-1)
            cv = cp.ascontiguousarray(l[:,:c,o:]).reshape(len(l),-1)
            if factors is not None:
                target = factors[offset:offset+len(l)]
                if isinstance(factors, cp.ndarray):
                    target[:] = cv
                else:
                    cv.get(out=target)
            aa = cp.ascontiguousarray(l[:,c:o,c:o]).reshape(len(l),-1)
            for key,x,y in (('ppaa',l.reshape(len(l),-1),aa),
                            ('papa',pa,pa),('pacv',pa,cv),('cvcv',cv,cv)):
                if key not in result:
                    continue
                # Accumulate directly into the FP64 output. A separate pacv
                # product can exceed the remaining VRAM even for one DF row.
                out = result[key].reshape(x.shape[1],y.shape[1])
                gemm('T', 'N', x, y, out=out, beta=1.0)
            cp.cuda.get_current_stream().synchronize()

    # DF.loop can reuse its input buffer. Own each block until its worker finishes.
    iterator = fitting.loop(blksize=block)
    with ThreadPoolExecutor(max_workers=count) as pool:
        offset = 0
        while True:
            jobs = []
            for idx, buf in enumerate(islice(iterator, count)):
                jobs.append(pool.submit(update, idx, buf.copy(), offset))
                offset += len(buf)
            if not jobs:
                break
            for job in jobs:
                job.result()
    eris = {}
    for idx, (_,data) in enumerate(states):
        with cp.cuda.Device(idx if device is None else device):
            for key,arr in data.items():
                if key in ('cvcv', 'pacv') and count == 1:
                    eris[key] = arr
                elif idx == 0:
                    eris[key] = arr.get()
                else:
                    eris[key] += arr.get()
    if factors is not None:
        del states, data, arr
        if offset != naux:
            raise ValueError(f'Expected {naux} DF rows, got {offset}')
        with cp.cuda.Device(devices[0]):
            eris['cvcv'] = _stream_core(mc, factors, tile)
        del factors
    # Retain pacv for both external spaces if the largest contraction fits.
    free = cp.cuda.runtime.memGetInfo()[0] + cp.get_default_memory_pool().free_bytes()
    if isinstance(eris['pacv'], cp.ndarray) and free < 4*eris['pacv'].nbytes:
        eris['pacv'] = eris['pacv'].get()
    elif not isinstance(eris['pacv'], cp.ndarray) and 5*eris['pacv'].nbytes < free:
        eris['pacv'] = cp.asarray(eris['pacv'])
    split = perf_counter()
    # Keep the reference JK operator: DF, AIMP and embedded SCF can differ.
    if not fuse:
        core = mo[:,:c]
        j,k = mc._scf.get_jk(mc.mol,core @ core.T)
        eris['vhf_c'] = mo.T @ (2*j-k) @ mo
    eris['h1eff'] = mo.T @ mc.get_hcore() @ mo + eris['vhf_c']
    print('DF GPU cards',count,'AO2MO+ERI',split-start,'fused JK',fuse,'remaining JK+h1',perf_counter()-split)
    return eris


class ExternalOps:
    """Evaluate the large external-index contractions as FP64 matrix products."""
    def __getattr__(self, name):
        return getattr(np, name)

    def einsum(self, expr, *args, **kwargs):
        import cupy as cp
        if isinstance(args[0], cp.ndarray):
            left, right, weight = args
            labels, out = expr.split('->')
            a,b,w = labels.split(',')
            # Contract the active index once per row, including the exchange term.
            order = [a.index(k) for k in out+w[0]]
            reverse = [b.index(k) for k in out+w[1]]
            x = cp.ascontiguousarray(left.transpose(order))
            y = right.transpose(reverse)
            rows = x.reshape(-1, x.shape[-1])
            weighted = (rows @ cp.asarray(weight)).reshape(x.shape)
            return cp.asnumpy(cp.sum(weighted*y,axis=-1))
        if expr.endswith("->ir") and len(args) == 2:
            return cp.asnumpy(cp.einsum(expr, *[cp.asarray(x) for x in args]))
        if len(args) != 3 or kwargs or sum(x.nbytes for x in args)*4 > cp.cuda.runtime.memGetInfo()[0]:
            return np.einsum(expr, *args, **kwargs)
        left, right, weight = args
        if expr.endswith(('->ir','->rji','->rsi')):
            # Group all (r,i) rows. Contract the active indices of the
            # right tensor with the density before the rowwise dot.
            labels, output = expr.split('->')
            first, second, active = labels.split(',')
            left_axes = ''.join(x for x in first if x not in output)
            right_axes = ''.join(x for x in second if x not in output)
            def matrix(x, labels, axes):
                order = [labels.index(k) for k in output] + [i for i,k in enumerate(labels) if k in axes]
                return cp.asarray(np.ascontiguousarray(x.transpose(order))).reshape(rows,-1)
            shape = tuple(left.shape[first.index(k)] for k in output)
            rows = int(np.prod(shape))
            x = matrix(left, first, left_axes)
            y = matrix(right, second, right_axes)
            # Repeated active indices (raai) select the trace on the right.
            if len(set(right_axes)) < len(right_axes):
                y = cp.trace(y.reshape(rows,len(weight),len(weight)),axis1=1,axis2=2)[:,None]
                right_axes = ''
            axes = left_axes + right_axes
            if len(set(axes)) == len(axes) and sorted(axes) == sorted(active):
                w = cp.asarray(weight.transpose([active.index(k) for k in axes]))
                x = x @ w.reshape(x.shape[1], y.shape[1])
                return cp.asnumpy(cp.sum(x*y, axis=1).reshape(shape))
        arrays = [cp.asarray(x) for x in args]
        result = cp.einsum(expr, *arrays, optimize=('einsum_path',(0,2),(0,1)))
        return cp.asnumpy(result)


def core_virtual(mc, eris, verbose=None):
    """FP64 Sijrs. Stream complete i rows for host-backed large systems."""
    import cupy as cp
    from pyscf.mrpt import nevpt2
    c = mc.ncore
    o = c + mc.ncas
    v = len(mc.mo_energy) - o
    if eris is None or c*v == 0:
        return nevpt2.Sijrs(mc, eris, verbose)
    cv = eris['cvcv']
    if isinstance(cv, tuple):
        return cv
    gap = cp.asarray(mc.mo_energy[:c,None] - mc.mo_energy[None,o:])
    rows = min(c, int(cp.cuda.runtime.memGetInfo()[0]*.4)//(8*c*v*v*5))
    if isinstance(cv, cp.ndarray) and not rows:
        cv = cv.get()
        return nevpt2.Sijrs(mc, dict(eris,cvcv=cv), verbose)
    if not rows:
        return nevpt2.Sijrs(mc, eris, verbose)
    norm = energy = 0.
    for start in range(0,c,rows):
        stop = min(start+rows,c)
        g = cp.asarray(cv[start*v:stop*v]).reshape(stop-start,v,c,v).transpose(0,2,3,1)
        theta = 2*g - g.swapaxes(2,3)
        den = gap[None,:,:,None] + gap[start:stop,None,None,:]
        norm += cp.sum(g*theta)
        energy += cp.sum((g/den)*theta)
        del g, theta, den
    return float(norm), float(energy)


def kernel(solver, original, device=None):
    from functools import partial
    from src.nevpt_gpu import _bind, active_contraction, PerturberOps
    from pyscf.mrpt import nevpt2
    parts = {"_ERIS": partial(gpu_eris, device=device)}
    for name, tensor in [('Sr','make_a16'),('Si','make_a22'),('Srs',None),('Sij',None)]:
        ops = dict(numpy=PerturberOps())
        if tensor:
            ops[tensor] = active_contraction(getattr(nevpt2,tensor),'gpu')
        parts[name] = _bind(original.__globals__[name],**ops)
    for name in ('Sir', 'Sijr', 'Srsi'):
        parts[name] = _bind(original.__globals__[name], numpy=ExternalOps())
    import cupy as cp
    def active_matrix(fn):
        # Keep all intermediates inside each active-space builder on the device.
        cuda_fn = _bind(fn, numpy=cp)
        def build(*args):
            if 8*solver.ncas**6*10 > cp.cuda.runtime.memGetInfo()[0]:
                return fn(*args)
            value = cuda_fn(*[cp.asarray(x) for x in args])
            if isinstance(value, tuple):
                return tuple(cp.asnumpy(x) for x in value)
            return cp.asnumpy(value)
        return build

    for name, builders in [('Sir', ('make_a12','make_a13')),
                           ('Sij', ('make_hdm3','make_a9')),
                           ('Srs', ('make_a7',))]:
        parts[name] = _bind(parts[name], **{
            key:active_matrix(getattr(nevpt2,key)) for key in builders})
    parts['Sijrs'] = core_virtual
    if np.sum(solver.nelecas) == 1 and not getattr(solver.fcisolver, 'nevpt_intermediate', None):
        from types import SimpleNamespace
        def single_dm(kernel, bra, ket, norb, nelec, *args, **kwargs):
            if kernel != 'FCI3pdm_kern_sf' or np.iscomplexobj(bra) or np.iscomplexobj(ket):
                return original.__globals__['fci'].rdm.make_dm123(
                    kernel,bra,ket,norb,nelec,*args,**kwargs)
            # E_pq E_rs E_tu on the one-electron space = delta_qr delta_st E_pu.
            dm = np.outer(bra,ket)
            eye = np.eye(norb)
            return dm, np.einsum('il,jk->ijkl',dm,eye), np.einsum('in,jk,lm->ijklmn',dm,eye,eye)
        fci = SimpleNamespace(**vars(original.__globals__['fci']))
        fci.rdm = SimpleNamespace(**vars(fci.rdm))
        fci.rdm.make_dm123 = single_dm
        parts['fci'] = fci
        # Srs removes two active electrons.
        parts['Srs'] = lambda *args: (0.,0.)
    if os.getenv('AIMP_PT_PROFILE') == '1':
        from pyscf.lib import logger
        solver.verbose = logger.DEBUG
    return _bind(original,**parts)(solver)
