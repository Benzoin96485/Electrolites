"""CIM benchmark: error against threshold, timings and the comparison with
ORCA 7.0.0 (docs/M5_CIM.md).

    python benchmarks/cim.py scan --system alkane12 --method mp2
    python benchmarks/cim.py scan --system ice8 --method 'ccsd(t)' --gpu
    python benchmarks/cim.py orca                 # needs no ORCA: stored energies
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
    kind = name.rstrip('0123456789')
    return {'alkane': alkane, 'ice': ice}[kind](int(name[len(kind):]))


def reference(name, gpu, basis='cc-pvdz', conv_tol=1e-10, fitted=True):
    from pyscf import gto, scf
    mol = gto.M(atom=system(name), basis=basis, verbose=0, max_memory=100000)
    if gpu:
        from gpu4pyscf import scf
    mf = scf.RHF(mol)
    return (mf.density_fit() if fitted else mf).run(conv_tol=conv_tol)


def canonical(mf, method, frozen, gpu):
    """E_corr parts of the canonical DF calculation."""
    from pyscf import df
    aux = df.addons.make_auxbasis(mf.mol, mp2fit=True)
    if gpu and method == 'mp2':
        from electrolites import patch
        from gpu4pyscf.mp.dfmp2 import DFMP2
        patch('fastdfmp2')
        pt = DFMP2(mf, frozen=frozen, auxbasis=aux)
        pt.fp_type = 'FP64'
        return {'mp2': float(pt.kernel()[0])}
    if gpu:
        from electrolites.dfccsd import DFCCSD
        cc = DFCCSD(mf, frozen=frozen, auxbasis=aux)
        cc.conv_tol, cc.conv_tol_normt = 1e-8, 1e-6
        cc.kernel()
    else:
        from pyscf.cc.dfccsd import RCCSD
        from pyscf.mp.dfmp2 import DFMP2
        cls = DFMP2 if method == 'mp2' else RCCSD
        cc = cls(mf, frozen=frozen)
        cc.with_df = df.DF(mf.mol, aux)
        cc.kernel()
        if method == 'mp2':
            return {'mp2': float(cc.e_corr)}
    out = {'ccsd': float(cc.e_corr)}
    if method == 'ccsd(t)':
        out['t'] = float(cc.ccsd_t())
    return out


def _timed(gpu, f, *args, **kw):
    t = time.perf_counter()
    r = f(*args, **kw)
    if gpu:
        import cupy
        cupy.cuda.Stream.null.synchronize()
        cupy.get_default_memory_pool().free_all_blocks()
    return r, round(time.perf_counter()-t, 2)


def dlpno(mf, method, c_lmo):
    from electrolites.dlpno.rhf import DLPNO
    s = DLPNO(mf.to_cpu(), pno='normal', triples='t0' if '(t)' in method else None, c_lmo=c_lmo,
              verbose=0)
    if method == 'mp2':
        s.stop_after = 'mp2'
    s.kernel()
    return s.e


def scan(name, methods, thresholds, gpu, skip=()):
    from electrolites.cim import CIM
    from electrolites.dlpno.setup import count_frozen_core
    mf, t = _timed(gpu, reference, name, gpu)
    mol, rows = mf.mol, []
    frozen = count_frozen_core(mol)

    def add(**row):
        rows.append(dict(system=name, nao=mol.nao, nocc=mol.nelectron//2-frozen, gpu=gpu, **row))
        print(json.dumps(rows[-1]), flush=True)

    add(kind='scf', seconds=t, e=float(mf.e_tot))
    lmo = None
    for method in methods:
        base = method.replace('dlpno-', '')
        exact = None
        if method not in skip and method == base:
            try:
                e, t = _timed(gpu, canonical, mf, method, frozen, gpu)
            except (MemoryError, RuntimeError) as err:      # CuPy: OutOfMemoryError
                add(kind='failed', method=method, error_type=type(err).__name__)
            else:
                exact = sum(e.values())
        elif method not in skip:
            lmo = lmo if lmo is not None else CIM(mf, base).build().orb.C_lmo
            e, t = _timed(gpu, dlpno, mf, base, lmo)
            exact = float(e['corr'])
        if exact is not None:
            add(kind='full', method=method, seconds=t, e=exact)
        for threshold in thresholds:
            solver = CIM(mf, method, threshold=threshold, c_lmo=lmo)
            _, setup = _timed(gpu, solver.build)
            lmo = solver.orb.C_lmo
            r, t = _timed(gpu, solver.kernel)
            row = dict(kind='cim', method=method, threshold=threshold, setup=setup, seconds=t,
                       longest=round(max(r.timings['each']), 2), e=r.e_corr, parts=r.parts,
                       clusters=len(r.clusters), nocc_max=max(len(x.orbitals) for x in r.clusters))
            if exact is not None:
                row['error'] = r.e_corr-exact
            if not solver.dlpno:
                row['nvir_max'] = max(j.c.shape[1]-j.nocc for j in solver.jobs())
            add(**row)
    return rows


def compare(run=False, gpu=False, path=DATA):
    """Correlation energies stored for ORCA 7.0.0 and this module. ``run``
    computes the latter again, with the conventional SCF used in ORCA."""
    data = json.loads(Path(path).read_text())
    if run:
        from electrolites.cim import CIM
        frozen, done = {'ice6': 6, 'alkane8': 8}, {}
        for row in data['rows']:
            name, method, threshold = (row[k] for k in ('system', 'method', 'threshold'))
            if name not in done:
                done[name] = mf = reference(name, gpu, conv_tol=1e-11, fitted=False)
                lmo = CIM(mf).build().orb.C_lmo
            mf = done[name]
            if threshold is not None and not 1e-4 <= threshold <= 1e-2:
                continue
            if threshold is not None:
                e = CIM(mf, method, threshold=threshold, c_lmo=lmo).kernel().e_corr
            elif method.startswith('dlpno'):
                e = dlpno(mf, method[6:], lmo)['corr']
            else:
                e = sum(canonical(mf, method, frozen[name], gpu).values())
            row['electrolites'] = round(float(e), 9)
            print(json.dumps(row), flush=True)
    return data['rows']


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument('mode', choices=('scan', 'orca'))
    p.add_argument('--system', nargs='+', default=['alkane8'])
    p.add_argument('--method', nargs='+', default=['mp2'])
    p.add_argument('--threshold', nargs='+', type=float, default=[3e-3, 1e-3, 3e-4])
    p.add_argument('--skip', nargs='*', default=[], help='methods without the full calculation')
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--run', action='store_true', help='orca: compute our energies again')
    a = p.parse_args()
    if a.mode == 'orca':
        for row in compare(a.run, a.gpu):
            print(json.dumps(row))
        return
    if a.gpu:                                   # compile the kernels first
        print('# warm-up')
        scan('alkane3', a.method, a.threshold[:1], True)
        print('# results')
    for name in a.system:
        scan(name, a.method, a.threshold, a.gpu, a.skip)


if __name__ == '__main__':
    main()
