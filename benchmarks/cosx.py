"""RIJCOSX (electrolites.cosx) checks and timings, docs/M6_COSX.md.

    python benchmarks/cosx.py orca                       # CPU, with stored ORCA 7 data
    python benchmarks/cosx.py time --xyz F --basis B     # GPU: K builds against exact and DF K
    python benchmarks/cosx.py scf --xyz F --basis B      # GPU: whole SCF and gradient
    python benchmarks/cosx.py chain --basis B            # GPU: alkane chains, scaling
"""
import argparse
import json
import os
import time

import numpy as np
from pyscf import gto

HERE = os.path.dirname(os.path.abspath(__file__))


def sync():
    import cupy as cp
    cp.cuda.Stream.null.synchronize()
    return time.perf_counter()


def orca():
    """COSX minus exact-exchange energies, both with def2/J RI-J."""
    from electrolites.cosx import cosx
    with open(os.path.join(HERE, 'data', 'cosx_orca7.json')) as f:
        data = json.load(f)
    ref = {(r['mol'], r['method'], r['basis'], r['ri']): r for r in data['runs']}
    grids = {0: 'DEFGRID1', 2: 'DEFGRID2', 3: 'DEFGRID3'}
    print('E(RIJCOSX) - E(RI-J, exact K) in uEh, and max |gradient difference| '
          'in uEh/bohr')
    for key in ref:
        if key[3] != 'RIJONX' or key[1] == 'RI-MP2':
            continue
        name, xc, basis, _ = key
        charge, mult, atom = data['geometry'][name]
        mol = gto.M(atom=atom, charge=charge, spin=mult - 1, basis=basis,
                    verbose=0)

        def new():
            if xc == 'HF':
                return mol.UHF() if mol.spin else mol.RHF()
            return (mol.UKS if mol.spin else mol.RKS)(xc=xc)
        ex = new().density_fit('def2-universal-jfit', only_dfj=True)
        ex.run(conv_tol=1e-11)
        gx = ex.nuc_grad_method().kernel()
        out = []
        for level, tag in grids.items():
            r = ref.get((name, xc, basis, 'RIJCOSX ' + tag))
            if r is None or level == 0:
                continue
            mf = cosx(new(), level=1, final_level=level).run(conv_tol=1e-11)
            g = mf.nuc_grad_method().kernel()
            de = (r['e'] - ref[key]['e']) * 1e6
            dg = abs(np.array(r['grad']) - np.array(ref[key]['grad'])).max() * 1e6
            out.append(f'{tag}/level {level}: ORCA {de:7.2f} {dg:6.1f}  here '
                       f'{(mf.e_tot - ex.e_tot) * 1e6:7.2f} {abs(g - gx).max() * 1e6:6.1f}')
        print(f'{name:8s} {xc:6s} {basis:10s} ' + '   '.join(out), flush=True)


def load(a):
    return gto.M(atom=a.xyz, basis=a.basis, charge=a.charge, spin=a.spin,
                 verbose=0, max_memory=100000)


def time_k(mol, tag, levels=(1, 2), exact=True):
    import cupy as cp
    from gpu4pyscf import scf
    from electrolites.cosx import Exchange
    mf = (scf.UHF if mol.spin else scf.RHF)(mol).density_fit()
    mf.conv_tol = 1e-7
    mf.kernel()
    dm0 = mf.make_rdm1()
    dm = dm0.view(cp.ndarray)
    fac = .5 if mol.spin else .25
    rec = dict(system=tag, nao=int(mol.nao), natm=mol.natm)
    try:
        mf.get_k(mol, dm0)
        t = sync()
        mf.get_k(mol, dm0)
        rec['df_k'] = sync() - t
    except Exception as err:
        rec['df_k'] = type(err).__name__
    mf.with_df.reset()
    cp.get_default_memory_pool().free_all_blocks()
    if exact:
        ex = (scf.UHF if mol.spin else scf.RHF)(mol)
        ex.get_k(mol, dm)
        t = sync()
        k0 = ex.get_k(mol, dm)
        rec['exact_k'] = sync() - t
        ex = None
    for level in levels:
        t = sync()
        e = Exchange(mol, level, 1e-10)
        e.get_k(dm)
        setup = sync() - t
        t = sync()
        k = e.get_k(dm)
        tk = sync() - t
        inner, run = [0.], e._run

        def timed(*args):
            t = sync()
            run(*args)
            inner[0] += sync() - t
        e._run = timed
        e.get_k(dm)
        rec[f'level{level}'] = r = dict(
            npts=e.npts, setup_and_first=setup, k=tk, integrals=inner[0])
        if exact:
            r['dE'] = -fac * float(((k - k0) * dm).sum())
            r['max_dK'] = float(abs(k - k0).max())
        e = k = None
    print(json.dumps(rec, default=lambda x: round(x, 6)), flush=True)
    return rec


def time_scf(mol, tag, xc):
    from gpu4pyscf import dft, scf
    from electrolites.cosx import cosx

    def new():
        if xc == 'hf':
            return (scf.UHF if mol.spin else scf.RHF)(mol)
        return (dft.UKS if mol.spin else dft.RKS)(mol, xc=xc)
    for name in ('exact', 'df', 'cosx', 'cosx'):
        mf = new()
        if name == 'df':
            mf = mf.density_fit()
        elif name == 'cosx':
            mf = cosx(mf)
        mf.conv_tol = 1e-8
        try:
            t = sync()
            mf.kernel()
            t1 = sync()
            g = mf.nuc_grad_method().kernel()
            print(tag, xc, name, f'scf {t1 - t:.2f} s ({mf.cycles} cycles, '
                  f'{mf.converged}) grad {sync() - t1:.2f} s E {mf.e_tot:.8f} '
                  f'|g| {np.linalg.norm(g):.7f}', flush=True)
        except Exception as err:
            print(tag, xc, name, 'failed:', repr(err)[:100], flush=True)


def alkane(n):
    """All-trans C_n H_2n+2 (1.53 and 1.09 Angstrom, tetrahedral angles)."""
    h = np.arccos(-1 / 3) / 2
    s, c = 1.53 * np.sin(h), 1.53 * np.cos(h)
    x = np.array([[i * s, (i % 2) * c, 0.] for i in range(n)])
    out = [('C', r) for r in x]
    for i, r in enumerate(x):
        up = 1 if i % 2 else -1
        for z in (1, -1):
            out.append(('H', r + 1.09 * np.array([0, up * np.cos(h), z * np.sin(h)])))
    for i, k in ((0, -1), (n - 1, 1)):
        up = 1 if i % 2 else -1
        out.append(('H', x[i] + 1.09 * np.array([k * np.sin(h), -up * np.cos(h), 0])))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('mode', choices=('orca', 'time', 'scf', 'chain'))
    ap.add_argument('--xyz')
    ap.add_argument('--basis', default='def2-tzvp')
    ap.add_argument('--charge', type=int, default=0)
    ap.add_argument('--spin', type=int, default=0)
    ap.add_argument('--xc', default='hf')
    ap.add_argument('--no-patch', action='store_true')
    a = ap.parse_args()
    if a.mode == 'orca':
        return orca()
    import electrolites
    if not a.no_patch:
        electrolites.patch_all()
    if a.mode == 'chain':
        for n in (10, 20, 40, 80, 160):
            mol = gto.M(atom=alkane(n), basis=a.basis, verbose=0)
            time_k(mol, f'C{n}H{2 * n + 2} {a.basis}', (1,))
        return None
    mol = load(a)
    tag = f'{os.path.basename(a.xyz)[:-4]} {a.basis}'
    return time_k(mol, tag) if a.mode == 'time' else time_scf(mol, tag, a.xc)


if __name__ == '__main__':
    main()
