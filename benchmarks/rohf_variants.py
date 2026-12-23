"""Compare ROHF operators and averaged open shells with stored ORCA 7.0.0 data.

    python benchmarks/rohf_variants.py

The script does not need ORCA.
"""
import json
from pathlib import Path

import numpy as np

from pyscf import gto, scf
from pyscf.scf import atom_hf

from electrolites import rohf_variants as rv

DATA = json.loads((Path(__file__).parent/'data/rohf_variants_orca7.json').read_text())


def molecule(name, **kwargs):
    m = DATA['molecules'][name]
    return gto.M(**(dict(atom=m['atom'], charge=m['charge'], spin=m['multiplicity']-1,
                         basis=DATA['basis'], verbose=0) | kwargs))


def start(mol, name):
    """Orbitals ordered closed, open, virtual; spherical for an atom."""
    if mol.natm > 1:
        return scf.ROHF(mol).run(conv_tol=1.e-12).mo_coeff
    e, c, occ = next(iter(atom_hf.get_atm_nrhf(
        gto.M(atom=mol.atom, basis=mol.basis, spin=None, verbose=0)).values()))[1:]
    key = np.where(occ > 1.99, e-1000, np.where(occ > 0, e-500, e))
    if name.startswith('Ti'):                               # 3d^2, 4s empty
        key[(occ > 1.99) & (e > -1)] = 1000
    return c[:, np.argsort(key, kind='stable')]


def last_open_operator(mf, r):
    """Virtual block of F_o/n_o for the last open shell."""
    n, a, b, c = r['occupation'], r['a'], r['b'], r['mo_coeff']
    dm = np.array([c[:, p] @ c[:, p].T for p in r['shells'][:-1]])
    j, k = mf.get_jk(mf.mol, dm)
    f = n[-1]*mf.get_hcore()+np.einsum('b,bpq->pq', a[-1], j)-np.einsum('b,bpq->pq', b[-1], k)
    v = c[:, r['shells'][-1]]
    return np.trace(v.T @ f @ v)/n[-1]


def main():
    print('High spin: maximum orbital-energy difference from the Davidson scheme (Hartree)')
    print('molecule mode   E(ORCA)-E    closed      open   virtual  sum(virtual)')
    for row in DATA['high_spin']:
        mf = scf.ROHF(molecule(row['molecule'])).run(conv_tol=1.e-13, conv_tol_grad=1.e-8)
        r = rv.canonicalize(mf, 'davidson')
        d, occ = r['mo_energy']-row['mo_energy'], r['mo_occ']
        print(f"{row['molecule']:8} {row['mode']:4} {row['energy']-mf.e_tot:11.1e}",
              *(f'{abs(d[occ == k]).max():9.1e}' for k in (2, 1, 0)),
              f'{d[occ == 0].sum():12.1e}')
    print('\nAverages: ORCA minus this module (Hartree) and intra-shell a, b of the last shell')
    print('system    ORCA kind   E(cahf)   E(sahf)  E(high_spin)  occupied  sum(virtual)'
          '   ORCA a, b      cahf a, b      sahf a, b')
    for row in DATA['averages']:
        mol = molecule(row['molecule'])
        mf = scf.ROHF(mol)
        c = start(mol, row['name'])
        out = {k: rv.average_scf(mf, row['shells'], k, mo_coeff=c, min_gap=1.)
               for k in ('cahf', 'sahf', 'high_spin')}
        r = out[row['kind']]
        no = r['shells'][-1].start
        vc = []
        for k in ('cahf', 'sahf'):
            n, a, b = rv.coupling(row['shells'], k)
            vc.append((a[-1, -1]/n[-1]**2, 2*b[-1, -1]/n[-1]**2))
        print(f"{row['name']:9} {row['kind']:8}",
              *(f"{row['energy']-x['e_tot']:11.2e}" for x in out.values()),
              f"{abs(r['mo_energy'][:no]-row['mo_energy'][:no]).max():10.1e}",
              f"{last_open_operator(mf, r)-sum(row['mo_energy'][no:]):10.1e}",
              *(f'   {x:6.3f} {y:6.3f}' for x, y in ((row['a'][-1][-1], row['b'][-1][-1]), *vc)))


if __name__ == '__main__':
    main()
