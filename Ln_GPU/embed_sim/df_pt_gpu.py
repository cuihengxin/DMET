"""Real FP64 DF-SC-NEVPT2. Each worker owns a disjoint set of auxiliary rows."""
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from time import perf_counter
import os
import numpy as np


def _available(cp):
    pool = cp.get_default_memory_pool()
    free = cp.cuda.runtime.memGetInfo()[0] + pool.free_bytes()
    if pool.get_limit():
        free = min(free, pool.get_limit() - pool.used_bytes())
    return free


def _pacv_panels(active, factors, n, a, c, v):
    """Form only a panel of (pa|cv) on device when the output exceeds VRAM."""
    import cupy as cp
    out = np.empty((n*a, c*v))
    step = max(1, min(256, _available(cp)//(32*(len(active)+c*v))))
    resident = isinstance(factors, cp.ndarray)

    def product(i, end, j, stop):
        x = cp.asarray(active[:, i:end])
        y = factors[:, j:stop] if resident else cp.asarray(factors[:, j:stop])
        out[i:end, j:stop] = (x.T @ y).get()

    i = 0
    while i < n*a:
        end = min(i+step, n*a)
        budget = max(0, _available(cp)//32 - len(active)*(end-i))
        width = max(1, budget//(end-i + (0 if resident else len(active))))
        j = 0
        while j < c*v:
            stop = min(j+width, c*v)
            try:
                product(i, end, j, stop)
            except (cp.cuda.memory.OutOfMemoryError, cp.cuda.runtime.CUDARuntimeError) as exc:
                if getattr(exc, 'status', 2) != 2 or (end-i == 1 and stop-j == 1):
                    raise
            else:
                j = stop
                continue
            # The exception and its temporaries are now out of scope.
            cp.get_default_memory_pool().free_all_blocks()
            if stop-j > 1:
                width = (stop-j)//2
            else:
                step = (end-i)//2
                end = i+step
                j = 0
        i = end
    return out.reshape(n, a, c, v)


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
            budgets.append(int(_available(cp) * .85))
    budget = min(budgets)
    workspace = max(n, len(mo))**2 * 64
    required = 8 * sum(int(np.prod(shape)) for shape in shapes.values())
    factors = None
    split_pacv = False
    # The full GEMM also creates a temporary as large as the accumulator.
    if required + max(block * workspace, 8*(c*v)**2 + 24*max(n,len(mo))**2) > budget:
        del shapes['cvcv']
        required -= 8*(c*v)**2
        naux = fitting.get_naoaux()
        tile = min(4096, c*v, max(v,16*cap))
        while tile and 8*(2*naux*tile + 4*tile**2) > budget:
            tile //= 2
        # If the entire pacv output cannot fit, retain its two DF operands
        # and materialize the product by rows after the core contraction.
        if count == 1 and required + workspace > budget:
            split_pacv = True
            required -= 8 * int(np.prod(shapes.pop('pacv')))
            active = np.empty((naux, n*a), dtype=np.float64)
        block = min(block, (budget-required)//workspace)
        if block < 1 or tile < 1:
            raise MemoryError(f'DF GPU needs {required/2**30:.2f} GiB plus workspace after cvcv offload')
        print('DF streamed cvcv avoided GiB', (c*v)**2*8/2**30, 'tile', tile, 'batch', block, flush=True)
        factor_bytes = 8*naux*c*v
        # Prefer a smaller DF block over uploading the same panels for every core pair.
        resident_block = min(block, (budget - required - factor_bytes)//workspace)
        if cap == 256 and count == 1 and resident_block >= min(16, block):
            with cp.cuda.Device(devices[0]):
                try:
                    factors = cp.empty((naux, c*v), dtype=np.float64)
                    block = resident_block
                except (cp.cuda.memory.OutOfMemoryError, cp.cuda.runtime.CUDARuntimeError) as exc:
                    if getattr(exc, 'status', 2) != 2:
                        raise
        if factors is None:
            factors = np.empty((naux, c*v), dtype=np.float64)

        print('DF factors', 'host' if isinstance(factors, np.ndarray) else 'GPU',
              'aux', naux, 'block', block, flush=True)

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
            if split_pacv:
                pa.get(out=active[offset:offset+len(l)])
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
        print('DF transform seconds', perf_counter()-start, flush=True)
        del states, data, arr
        if offset != naux:
            raise ValueError(f'Expected {naux} DF rows, got {offset}')
        with cp.cuda.Device(devices[0]):
            if isinstance(factors, np.ndarray) and factors.nbytes + 4*2**30 < _available(cp):
                cp.get_default_memory_pool().free_all_blocks()
                factors = cp.asarray(factors)
            eris['cvcv'] = _stream_core(mc, factors, tile)
            if split_pacv:
                eris['pacv'] = _pacv_panels(active, factors, n, a, c, v)
                del active
        del factors
    # The two large external contractions now require only tile-sized scratch.
    free = _available(cp)
    if isinstance(eris['pacv'], cp.ndarray) and free < min(2**30, eris['pacv'].nbytes*3):
        eris['pacv'] = eris['pacv'].get()
    elif not split_pacv and not isinstance(eris['pacv'], cp.ndarray) and eris['pacv'].nbytes + 2**30 < free:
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


def _external_tiles(xp, expr, left, right, weight, limit):
    """Bound the active-index GEMM and exchange scratch by tiling the first output axis."""
    labels, output = expr.split('->')
    a, b, w = labels.split(',')
    x = left.transpose([a.index(k) for k in output + w[0]])
    y = right.transpose([b.index(k) for k in output + w[1]])
    result = np.empty(x.shape[:-1], dtype=np.result_type(left, right, weight))
    rows = max(1, limit // (6 * x[0].nbytes))
    matrix = xp.asarray(weight)

    def contract(start, stop):
        block = xp.ascontiguousarray(xp.asarray(x[start:stop]))
        other = xp.asarray(y[start:stop])
        weighted = (block.reshape(-1, block.shape[-1]) @ matrix).reshape(block.shape)
        weighted *= other
        value = xp.sum(weighted, axis=-1)
        result[start:stop] = value if xp is np else value.get()

    start = 0
    while start < len(x):
        stop = min(len(x), start + rows)
        try:
            contract(start, stop)
        except (xp.cuda.memory.OutOfMemoryError, xp.cuda.runtime.CUDARuntimeError) as exc:
            if getattr(exc, 'status', 2) != 2 or stop-start == 1:
                raise
            rows = (stop-start)//2
        else:
            start = stop
            continue
        xp.get_default_memory_pool().free_all_blocks()
    return result


class ExternalOps:
    def __init__(self):
        self.panel = None
        self.source = None

    """Evaluate the large external-index contractions as FP64 matrix products."""
    def __getattr__(self, name):
        return getattr(np, name)

    def einsum(self, expr, *args, **kwargs):
        import cupy as cp
        if len(args) == 3 and expr.endswith(('->rji', '->rsi')):
            free = _available(cp)
            left, right, weight = args
            if self.source is not left:
                self.panel = self.source = None
                free = _available(cp)
            if isinstance(left, np.ndarray) and left is right and (self.panel is not None or left.nbytes + 2**30 < free):
                # Sijr and Srsi each reuse one strided view four times. Upload
                # the underlying contiguous orbital range only once per space.
                if self.panel is None:
                    order = tuple(np.argsort(left.strides)[::-1])
                    packed = left.transpose(order)
                    if packed.flags.c_contiguous:
                        try:
                            self.panel = cp.asarray(packed).transpose(tuple(np.argsort(order)))
                            self.source = left
                        except (cp.cuda.memory.OutOfMemoryError, cp.cuda.runtime.CUDARuntimeError) as exc:
                            if getattr(exc, 'status', 2) != 2:
                                raise
                if self.panel is not None:
                    left = right = self.panel
                    free = _available(cp)
            return _external_tiles(cp, expr, left, right, weight, limit=min(2**30, free//2))
        if expr.endswith("->ir") and len(args) == 2:
            return cp.asnumpy(cp.einsum(expr, *[cp.asarray(x) for x in args]))
        if len(args) != 3 or kwargs or sum(x.nbytes for x in args)*4 > _available(cp):
            host = [x.get() if isinstance(x, cp.ndarray) else x for x in args]
            return np.einsum(expr, *host, **kwargs)
        left, right, weight = args
        if expr.endswith('->ir'):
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
    rows = min(c, int(_available(cp)*.4)//(8*c*v*v*5))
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
    from .nevpt_gpu import _bind, active_contraction, PerturberOps
    from pyscf.mrpt import nevpt2
    parts = {"_ERIS": partial(gpu_eris, device=device)}
    for name, tensor in [('Sr','make_a16'),('Si','make_a22'),('Srs',None),('Sij',None)]:
        ops = dict(numpy=PerturberOps())
        if tensor:
            ops[tensor] = active_contraction(getattr(nevpt2,tensor),'gpu')
        parts[name] = _bind(original.__globals__[name],**ops)
    parts['Sir'] = _bind(original.__globals__['Sir'], numpy=ExternalOps())

    def external(fn, *args, **kwargs):
        return _bind(fn, numpy=ExternalOps())(*args, **kwargs)

    for name in ('Sijr', 'Srsi'):
        parts[name] = partial(external, original.__globals__[name])
    import cupy as cp
    def active_matrix(fn):
        # Keep all intermediates inside each active-space builder on the device.
        cuda_fn = _bind(fn, numpy=cp)
        def build(*args):
            if 8*solver.ncas**6*10 > _available(cp):
                return fn(*(x.get() if isinstance(x, cp.ndarray) else x for x in args))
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
    elif (solver.nelecas[1] == 0 and solver.nelecas[0] > 1
          and not getattr(solver.fcisolver, 'nevpt_intermediate', None)):
        from types import SimpleNamespace
        from .polarized_rdm import PolarizedRDM
        base = original.__globals__
        products = None

        def polarized_dm(kernel, bra, ket, norb, nelec, *args, **kwargs):
            nonlocal products
            if (kernel == 'FCI3pdm_kern_sf' and bra.dtype == np.float64
                    and np.array_equal(bra, ket)
                    and PolarizedRDM.fits(norb, nelec[0], _available(cp))):
                try:
                    products = PolarizedRDM(ket, norb, nelec[0], cp)
                    return products.densities()
                except (cp.cuda.memory.OutOfMemoryError, cp.cuda.runtime.CUDARuntimeError) as exc:
                    if getattr(exc, 'status', 2) != 2:
                        raise
                    products = None
                cp.get_default_memory_pool().free_all_blocks()
            return base['fci'].rdm.make_dm123(kernel, bra, ket, norb, nelec, *args, **kwargs)

        def contracted(name, eri, ci, norb, nelec, links):
            nonlocal products
            if products is not None and name in ('NEVPTkern_cedf_aedf', 'NEVPTkern_aedf_ecdf'):
                try:
                    result = products.contracted(name, eri)
                    if name == 'NEVPTkern_aedf_ecdf':
                        products = None
                    return result
                except (cp.cuda.memory.OutOfMemoryError, cp.cuda.runtime.CUDARuntimeError) as exc:
                    if getattr(exc, 'status', 2) != 2:
                        raise
                    products = None
                cp.get_default_memory_pool().free_all_blocks()
            return base['_contract4pdm'](name, eri, ci, norb, nelec, links)

        fci = SimpleNamespace(**vars(base['fci']))
        fci.rdm = SimpleNamespace(**vars(fci.rdm))
        fci.rdm.make_dm123 = polarized_dm
        parts['fci'] = fci
        parts['_contract4pdm'] = contracted
    if os.getenv('AIMP_PT_PROFILE') == '1':
        from pyscf.lib import logger
        solver.verbose = logger.DEBUG
    return _bind(original,**parts)(solver)
