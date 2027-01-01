"""Check high angular momentum blocks against direct Cartesian integration."""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
from pyscf import gto


def blocks(lmax=4, minimum=8, *, limit=96 << 20, distance=1.):
    """Two contracted functions per Cartesian component, including coincident pair centers."""
    import cupy as cp
    from gpu4pyscf.scf import int4c2e
    from electrolites import _eri_md, _eri_sp

    basis = {'He': [[l, [.86, 1.], [.34, -.2]] for l in range(lmax+1)]}
    mol = gto.M(atom=[('He', (0, 0, 0)), ('He', distance*np.array([.2, 1., -.28]))],
                basis=basis, cart=True, unit='bohr', verbose=0)
    opt = int4c2e._VHFOpt(mol, 'int2e').build(1.e-13)
    m = opt.mol
    engine = _eri_md.Coulomb(_eri_sp.Coulomb(opt), limit=limit)
    loc = opt.l_ctr_offsets
    ao = m.ao_loc_nr(cart=True)
    pairs = [(i, j) for i in range(len(loc)-1) for j in range(i+1)]

    def weight(index):
        i, j = pairs[index]
        x, y = opt.pair2bra[index], opt.pair2ket[index]
        out = np.zeros((ao[loc[i+1]]-ao[loc[i]], ao[loc[j+1]]-ao[loc[j]]))
        for u, v in zip(x, y, strict=True):
            i0, i1 = ao[u:u+2]-ao[loc[i]]
            j0, j1 = ao[v:v+2]-ao[loc[j]]
            out[i0:i1, j0:j1] = .5 if u == v else 1.
        return out

    weights = [weight(k) for k in range(len(pairs))]
    errors = []
    for a, (i, j) in enumerate(pairs):
        for b, (k, l) in enumerate(pairs[:a+1]):
            if i+j+k+l < minimum:
                continue
            shells = tuple(v for g in [i, j, k, l] for v in loc[g:g+2])
            ref = m.intor('int2e_cart', shls_slice=shells)*weights[a][:, :, None, None]*weights[b]
            if a == b:
                ref *= .5
            raw = cp.zeros(ref.T.shape)
            engine.fill(raw, i, j, k, l)
            error = np.max(abs(cp.asnumpy(raw).T-ref))
            errors.append(error)
            if not error < 2.e-11:
                raise AssertionError((i, j, k, l, error))
    return dict(blocks=len(errors), maximum=float(max(errors)), lmax=lmax,
                minimum=minimum, limit=limit, distance=distance)


def profile(name, repeat=3):
    """Observe stack limits at block boundaries. Time separate uninstrumented calls."""
    import cupy as cp
    from gpu4pyscf.scf import int4c2e
    from electrolites import _eri_md, _eri_sp, fastmp2, gpu4pyscf_version, TESTED_GPU4PYSCF

    if name == 'glycine':
        filename = str(Path(__file__).parent/'molecules'/'glycine.xyz')
        m = gto.M(atom=filename, basis='def2-tzvp', verbose=0)
    else:
        m = gto.M(atom='O .1 .1 0; H 0 .76 .51; H 0 -.76 .51', basis=name, verbose=0)
    runtime = cp.cuda.runtime
    mode = os.environ.get('FASTMP2_MD_MIN_L', '6')
    opt = int4c2e._VHFOpt(m, 'int2e').build(1.e-13)
    sp = _eri_sp.Coulomb(opt)
    if mode not in ('6', '8', 'off') or repeat < 1:
        raise ValueError('mode must be 6, 8 or off and repeat must be positive')
    if mode != 'off' and gpu4pyscf_version() not in TESTED_GPU4PYSCF:
        raise RuntimeError('this GPU4PySCF build has no verified GINT interface')
    if mode == 'off':
        it = int4c2e.loop_int4c2e_general(opt)
    else:
        it = _eri_md.integrals(int4c2e, sp, _eri_md.Coulomb(sp, threshold=int(mode)), 1.e-13)
    limit = runtime.cudaLimitStackSize
    initial = stack = runtime.deviceGetLimit(limit)
    free = runtime.memGetInfo()[0]
    events, count, least = [], 0, free
    try:
        for *axes, data in it:
            runtime.deviceSynchronize()
            size = runtime.deviceGetLimit(limit)
            least = min(least, runtime.memGetInfo()[0])
            if size > stack:
                stack = size
                events.append([size, [sp.angular[sp.index[t]] for t in axes[::2]]])
            count += 1
            del data
    finally:
        runtime.deviceSetLimit(limit, initial)
    rng = np.random.default_rng(443)
    co = cp.asarray(rng.normal(size=(m.nao, m.nelectron//2))*.1)
    cv = cp.asarray(rng.normal(size=(m.nao, m.nao-co.shape[1]))*.1)
    vals = []
    for _ in range(repeat+1):
        runtime.deviceSynchronize()
        start = time.perf_counter()
        y = fastmp2.get_int4c2e_ovov(m, co, cv, vhfopt=opt)
        runtime.deviceSynchronize()
        vals.append(time.perf_counter()-start)
        norm = float(cp.linalg.norm(cp.asarray(y)))
        del y
    return dict(molecule=name, nao=m.nao, mode=mode, count=count, initial=initial, stack=stack,
                events=events, decrease_MiB=(free-least)/2**20, norm=norm,
                median=float(np.median(vals[1:])), seconds=vals)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', choices=['glycine', 'cc-pvdz', 'cc-pvtz', 'cc-pvqz'])
    parser.add_argument('--repeat', type=int, default=3)
    args = parser.parse_args()
    if args.profile:
        print(json.dumps(profile(args.profile, args.repeat)))
    else:
        for lmax, minimum in ((3, 0), (4, 8)):
            print(json.dumps(blocks(lmax, minimum)))
