"""Validate projected fixed and relaxed densities and analytic forces.

SCF and amplitudes are recomputed at each finite displacement. Full-space
transition densities use independent CI matrices and spin-string operators.
"""
import argparse
import json

import numpy as np
from pyscf import scf
from pyscf.fci import direct_spin1
from scipy.linalg import expm
from scipy.sparse import csr_matrix

from benchmarks import cc2_grad as fd
from benchmarks import projected_properties_orca as native
from benchmarks import projected_response as fixed
from benchmarks.ccsdtq_orca import CASES, molecule
from electrolites import projected_grad as grad

METHODS = ('cisdt', 'ccsdt', 'ccsdtq')
APPROX = ('cc3', 'ccsdt-1a', 'ccsdt-1b', 'ccsdt-2', 'ccsdt-3', 'ccsdt-4')


def active_densities(calc):
    """Independent CI eigensystem or transformed CC Hamiltonian and left state."""
    full = fixed.Full(calc.mf, calc.frozen or 0, calc.auxbasis)
    ref = full.ref
    if getattr(calc, 'method', '') == 'cisdt':
        rows = ref.rank <= 3
        v = np.linalg.eigh(full.h[rows][:, rows])[1][:, 0]
        ket = np.zeros_like(ref.ref)
        ket[rows] = v
        bra = ket
    else:
        idx, (r, c, k, sign) = full._cluster_data(calc._order)
        op = csr_matrix((calc.amplitudes[k]*sign, (r, c)), shape=full.h.shape)
        em, ep = expm(-op.toarray()), expm(op.toarray())
        bar = em @ full.h @ ep
        # At a root, the commutator subtracts the energy on the diagonal.
        j = bar[np.ix_(idx, idx)]-bar[0, 0]*np.eye(len(idx))
        lam = np.linalg.solve(j.T, -bar[0, idx])
        bra = em[0]+lam @ em[idx]
        ket = ep[:, 0]
    d, (aa, ab, _, bb) = direct_spin1.trans_rdm12s(bra, ket, ref.n, ref.nelec)
    return tuple(.5*(x+x.T) for x in d), tuple(.5*(x+x.transpose(1, 0, 3, 2))
                                               for x in (aa, ab, bb))


def check_density(calc):
    d, p = grad.make_rdm12s(calc, with_frozen=False)
    a, b = active_densities(calc)
    return max(abs(x-y).max() for x, y in zip(d, a)), max(abs(x-y).max() for x, y in zip(p, b))


def reference(mol, rohf=False, *, jfit=False, field=None, one=None):
    if not rohf:
        return fd.reference(mol, jfit=jfit, field=field, one=one)
    mf = scf.ROHF(mol)
    if jfit:
        mf = mf.density_fit(auxbasis=fd.JKFIT)
    if field is not None:
        h = mf.get_hcore()+np.einsum('x,xmn->mn', field, mol.intor('int1e_r'))
        nuc = mol.energy_nuc()-mol.atom_charges() @ mol.atom_coords() @ field
        mf.energy_nuc = lambda *args, **kw: nuc
        mf.get_hcore = lambda *args, **kw: h
    if one is not None:
        h = mf.get_hcore()+one
        mf.get_hcore = lambda *args, **kw: h
    mf.run(conv_tol=1.e-13, conv_tol_grad=1.e-9, max_cycle=180)
    if not mf.converged:
        raise RuntimeError('ROHF did not converge')
    return mf


def directions(mol, full):
    if full:
        return np.eye(mol.natm*3).reshape(-1, mol.natm, 3), np.eye(3)
    return fd.displacement(mol)[None], fd.FIELD[None]


def finite(name, methods=METHODS, *, auxbasis=None, jfit=False, full=False, device='cpu'):
    bare = name.removesuffix('_rohf')
    m = molecule(bare)
    nf = CASES[bare][3]
    geom, elec = directions(m, full)
    ref = dict(rohf=name.endswith('_rohf'), jfit=jfit)

    def slopes(step, *, move=None, field=None, one=None):
        values = []
        for h in (-2*step, -step, step, 2*step):
            mol = m if move is None else m.set_geom_(m.atom_coords()+h*move, unit='Bohr', inplace=False)
            f = None if field is None else h*field
            mf = reference(mol, **ref, field=f, one=None if one is None else h*one)
            values.append([fixed.solve(mf, nf, method, auxbasis, device).e_tot for method in methods])
        return fd.slope(np.array(values), step)

    g = np.array([slopes(2*fd.STEP, move=u) for u in geom])
    dip = -np.array([slopes(fd.STEP, field=u) for u in elec])
    probe = fd.probe(m)
    if ref['rohf']:
        probe = probe[0]
    return g, dip, probe, slopes(fd.STEP, one=probe)


def check(name, methods=METHODS, *, fit=False, jfit=False, full=False, differences=False,
          device='cpu'):
    bare = name.removesuffix('_rohf')
    m = molecule(bare)
    mf = reference(m, name.endswith('_rohf'), jfit=jfit)
    nf, aux = CASES[bare][3], fd.AUX if fit else None
    geom, elec = directions(m, full)
    if differences:
        g, dip, probe, slope = finite(name, methods, auxbasis=aux, jfit=jfit, full=full, device=device)
    data = json.loads(native.DATA.read_text())['runs']
    for j, method in enumerate(methods):
        calc = fixed.solve(mf, nf, method, aux, device)
        r = grad.kernel(calc, tol=1.e-10, ground_tol=1.e-10, z_tol=1.e-11)
        err = {'energy': abs(r.e_density-r.e_corr),
               'net': abs(r.de.sum(axis=0)).max()}
        if method in METHODS and calc.estimate().amplitudes < 8000:
            err['fixed'] = abs(r.fixed_dipole-fixed.Response(calc).dipole).max()
        if method in METHODS and not jfit and calc.estimate().fci_size <= 800:
            err['one'], err['two'] = check_density(calc)
        if not (fit or jfit) and bare == name and bare in native.SYSTEMS and method in (
                'cisdt', 'ccsdt', 'cc3'):
            ref = 'UHF' if m.spin or method == 'cisdt' else 'RHF'
            row = data[native.key(name, method, ref, True)]
            err['native_fixed'] = abs(r.fixed_dipole-native.dipole(row)).max()
            err['native_grad'] = abs(r.de-row['gradient']).max()
            err['native_dipole'] = abs(r.dipole-native.dipole(row, 'relaxed')).max()
        if differences:
            err['density'] = abs(slope[-1, j]-(probe*r.dm1).sum())
            err['gradient'] = abs(g[:, -1, j]-np.einsum('ij,nij->n', r.de, geom)).max()
            err['dipole'] = abs(dip[:, -1, j]-elec @ r.dipole).max()
        print(name, method, aux, jfit, r.backend,
              json.dumps({k: float(v) for k, v in err.items()}), flush=True)
        if not all(val < 5.e-7 for val in err.values()):
            raise AssertionError((name, method))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--finite', action='store_true')
    parser.add_argument('--full', action='store_true')
    parser.add_argument('--fit', action='store_true')
    parser.add_argument('--jfit', action='store_true')
    parser.add_argument('--cases', nargs='+', default=[*native.SYSTEMS, 'nh2_rohf', 'ch2_rohf'])
    parser.add_argument('--methods', nargs='+', choices=METHODS+APPROX, default=METHODS)
    parser.add_argument('--approx', action='store_true', help='all six approximate triples models')
    a = parser.parse_args()
    if a.approx:
        a.methods = APPROX
    for name in a.cases:
        check(name, a.methods, fit=a.fit, jfit=a.jfit, full=a.full,
              differences=a.finite or a.full, device='cuda' if a.gpu else 'cpu')
