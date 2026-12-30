"""CIM benchmark: error against threshold, timings and the comparison with
ORCA 7.0.0 (docs/M5_CIM.md).

    python -m benchmarks.cim scan --system ice3 --distance 2.5 3.5 5.5
    python -m benchmarks.cim scan --system ice3 --method 'ccsd(t)' --gpu
    python -m benchmarks.cim orca                 # stored energies
    python -m benchmarks.cim reference --gpu      # refresh Electrolites
    python -m benchmarks.cim cc                   # four-centre vs fitted
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np

DATA = Path(__file__).parent/'data'/'cim.json'


def alkane(n):
    """All-trans C_n H_2n+2 with ideal tetrahedral angles."""
    cc, ch, half = 1.53, 1.09, np.arccos(-1/3)/2
    up, step = cc*np.cos(half), cc*np.sin(half)
    carbon = np.array([(k*step, 0, (k % 2)*up) for k in range(n)])
    atoms = [('C', x) for x in carbon]
    for k, x in enumerate(carbon):
        s = 1 if k % 2 else -1
        for y in (1, -1):
            atoms.append(('H', x+ch*np.array((0, y*np.sin(half), s*np.cos(half)))))
        if k in (0, n-1):
            d = -1 if k == 0 else 1
            atoms.append(('H', x+ch*np.array((d*np.sin(half), 0, -s*np.cos(half)))))
    return atoms


def ice(n):
    """The n molecules of proton-ordered cubic ice nearest to a bond centre."""
    bond, oh = 2.76, .96
    d = np.array(((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)))/3**.5
    a = bond*4/3**.5
    grid = np.array(np.meshgrid(*[np.arange(-3, 4)]*3)).reshape(3, -1).T
    shift = np.array(((0, 0, 0), (0, .5, .5), (.5, 0, .5), (.5, .5, 0)))
    sites = a*(grid[:, None]+shift).reshape(-1, 3)
    mols = [(x, x+oh*d[0], x+oh*d[1]) for x in sites]
    mols += [(x, x-oh*d[2], x-oh*d[3]) for x in sites+bond*d[0]]
    centre = bond*d[0]/2+np.array((.013, .007, .003))       # no ties
    mols.sort(key=lambda m: np.linalg.norm(m[0]-centre))
    return [(s, x) for m in mols[:n] for s, x in zip('OHH', m)]


def system(name):
    if name.startswith('he'):
        return [('He', (0., 0., 0.)), ('He', (0., 0., float(name[2:])))]
    kind = name.rstrip('0123456789')
    return {'alkane': alkane, 'ice': ice}[kind](int(name[len(kind):]))


def reference(name, gpu, basis='cc-pvdz', conv_tol=1e-10, fitted=True):
    from pyscf import gto, scf
    mol = gto.M(atom=system(name), basis=basis, verbose=0, max_memory=100000)
    if gpu:
        from gpu4pyscf import scf
    mf = scf.RHF(mol)
    return (mf.density_fit() if fitted else mf).run(conv_tol=conv_tol)


def _timed(gpu, f, *args, **kwargs):
    t0 = time.perf_counter()
    result = f(*args, **kwargs)
    if gpu:
        import cupy
        cupy.cuda.get_current_stream().synchronize()
        cupy.get_default_memory_pool().free_all_blocks()
    return result, round(time.perf_counter()-t0, 3)


def scan(name, methods, domains, gpu, virtual_threshold=None):
    """Sizes and errors against the corresponding complete-cluster limit."""
    from electrolites.cim import CIM
    mf = reference(name, gpu)
    for method in methods:
        full = CIM(mf, method, doi_threshold=0.)
        limit, elapsed = _timed(gpu, full.kernel)
        yield dict(system=name, method=method, full=limit.e_corr, seconds=elapsed)
        for kw in domains:
            x = CIM(mf, method, c_lmo=full.orb.C_lmo, virtual_threshold=virtual_threshold, **kw)
            r, elapsed = _timed(gpu, x.kernel)
            row = dict(system=name, method=method, seconds=elapsed, **kw,
                       e=r.e_corr, parts=r.parts, error=r.e_corr-limit.e_corr,
                       clusters=len(r.clusters), nocc_max=max(len(k.orbitals) for k in r.clusters))
            if not x.dlpno:
                row['nvir_max'] = max(j.c.shape[1]-j.nocc for j in x.jobs())
            yield row


def reference_rows(gpu=False):
    """Use conventional RHF, the MP2 fitting set and a chemical frozen core."""
    from electrolites.cim import CIM
    for name in ('ice2', 'ice6', 'alkane8'):
        mf = reference(name, gpu, conv_tol=1e-11, fitted=False)
        lmo = CIM(mf, auxbasis='cc-pvdz-ri').build().orb.C_lmo
        for mode, kw in (
                ('full', dict(doi_threshold=0.)),
                ('distance5.5', dict(distance=5.5)),
                ('distance5.5-none', dict(distance=5.5, distant='none')),
                ('doi.001', dict(doi_threshold=.001)),
                ('distance.001', dict(distance=.001))):
            x = CIM(mf, auxbasis='cc-pvdz-ri', c_lmo=lmo, **kw)
            r, _ = _timed(gpu, x.kernel)
            yield dict(system=name, mode=mode, hf=float(mf.e_tot), corr=r.e_corr, parts=r.parts,
                       pairs=len(r.outside_pairs), clusters=len(r.clusters),
                       nocc_max=max(len(a.orbitals) for a in r.clusters), nocc=len(x.near),
                       central_full=int(np.sum(x.near.all(1))))


def cc_controls(gpu=False):
    """Separate the effect of density fitting from the CIM partition.
    Conventional or fitted PySCF on the same host reference provides the
    controls. Optionally run the CIM correlation solver on device."""
    from pyscf import cc, df
    from pyscf.cc.dfccsd import RCCSD
    from electrolites.cim import CIM
    ref = reference('ice2', False, conv_tol=1e-11, fitted=False)
    mf = ref.to_gpu() if gpu else ref
    for aux in (None, 'cc-pvdz-ri', 'cc-pvqz-ri'):
        if aux is None:
            ctrl = cc.CCSD(ref, frozen=2)
            x = CIM(mf, 'ccsd(t)', integrals='exact')
        else:
            ctrl = RCCSD(ref, frozen=2)
            ctrl.with_df = df.DF(ref.mol, aux)
            x = CIM(mf, 'ccsd(t)', auxbasis=aux)
        ctrl.conv_tol = x.conv_tol = 1.e-10
        ctrl.conv_tol_normt = x.conv_tol_normt = 1.e-8
        ctrl.kernel()
        if not ctrl.converged:
            raise RuntimeError('reference CCSD did not converge')
        t = ctrl.ccsd_t()
        r = x.kernel()
        yield dict(aux=aux, reference=ctrl.e_corr+t, t_reference=t, cim=r.e_corr, parts=r.parts,
                   ranks=r.eri_ranks)
    for method in ('dlpno-mp2', 'dlpno-ccsd(t)'):
        r = CIM(mf, method, auxbasis='cc-pvdz-ri').kernel()
        yield dict(method=method, cim=r.e_corr, parts=r.parts)
    if gpu:
        # A separately converged GPU determinant is a different control.
        for tol in (1.e-11, 1.e-13):
            fresh = reference('ice2', True, conv_tol=tol, fitted=False)
            x = CIM(fresh, 'ccsd(t)', integrals='exact')
            x.conv_tol, x.conv_tol_normt = 1.e-10, 1.e-8
            r = x.kernel()
            yield dict(independent_gpu_scf=tol, hf=r.e_hf, cim=r.e_corr, parts=r.parts,
                       ranks=r.eri_ranks)


def compare(run=False, gpu=False, path=DATA):
    """Match each explicit model to the ORCA input used for its diagnostic.
    Only the full-space, fixed-method comparison is an equivalence check."""
    orca = json.loads(Path(path).with_name('cim_orca7.json').read_text())
    lookup = {(r['system'], r['cimthresh']): r['corr'] for r in orca}
    controls = list(reference_rows(gpu)) if run else json.loads(Path(path).read_text())
    options = {'full': 'off', 'distance5.5': 'default', 'distance5.5-none': 'default',
               'doi.001': '0.001', 'distance.001': '0.001'}
    full = {r['system']: r['corr'] for r in controls if r['mode'] == 'full'}
    for r in controls:
        name, mode = r['system'], r['mode']
        setting = options[mode]
        yield dict(r, orca=lookup[name, setting], cimthresh=setting,
                   error=r['corr']-lookup[name, setting],
                   # Diagnostic only. If any occupied neighbourhood covers
                   # the molecule, replacing all smaller ones by this largest
                   # one must recover the full result with full virtuals.
                   maximal_domain=full[name] if r['central_full'] else None)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument('mode', choices=('scan', 'orca', 'reference', 'cc'))
    p.add_argument('--system', nargs='+', default=['ice3'])
    p.add_argument('--method', nargs='+', default=['mp2'])
    domain = p.add_mutually_exclusive_group()
    domain.add_argument('--distance', nargs='+', type=float)
    domain.add_argument('--doi-threshold', '--threshold', nargs='+', type=float)
    p.add_argument('--virtual-threshold', type=float)
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--run', action='store_true', help='orca mode recomputes Electrolites energies')
    a = p.parse_args()
    if a.mode == 'cc':
        for row in cc_controls(a.gpu):
            print(json.dumps(row), flush=True)
        return
    if a.mode == 'reference':
        print(json.dumps(list(reference_rows(a.gpu)), indent=2))
        return
    if a.mode == 'orca':
        for row in compare(a.run, a.gpu):
            print(json.dumps(row))
        return
    if a.doi_threshold:
        domains = [dict(doi_threshold=v) for v in a.doi_threshold]
    else:
        domains = [dict(distance=v) for v in a.distance or [2.5, 3.5, 5.5]]
    for name in a.system:
        for row in scan(name, a.method, domains, a.gpu, a.virtual_threshold):
            print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
