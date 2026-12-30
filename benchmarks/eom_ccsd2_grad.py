"""Independent determinant and PySCF energy differences for CCSD(2)."""
import argparse

import numpy as np
from numpy.testing import assert_allclose
from pyscf import gto, scf
from pyscf.cc import ccsd

from .eom_ccsd2_h4 import AUX, SECTORS, explicit_h4, hydrogen, reference
from .eom_ccsd2_grad_orca import water
from electrolites import eom_ccsd2_grad as grad

FIELD = np.array([.3, -.4, .5])


def direction(mol):
    d = np.random.default_rng(103).normal(size=(mol.natm, 3))
    return d/np.linalg.norm(d)


def perturbation(mol):
    x = np.random.default_rng(24).normal(size=(mol.nao, mol.nao))
    return .5*(x+x.T)


def displaced(mol, kind, step, *, df_scf=False):
    """Rebuild the reference after each displacement, returning E_nuc(field)."""
    if kind == 'coordinate':
        mol = mol.set_geom_(mol.atom_coords()+step*direction(mol), unit='Bohr', inplace=False)
    mf = scf.RHF(mol)
    if df_scf:
        mf = mf.density_fit(auxbasis='def2-universal-jkfit')
    nuc = 0.
    if kind != 'coordinate':
        if kind == 'field':
            op = np.einsum('x,xpq->pq', FIELD, mol.intor_symmetric('int1e_r', comp=3))
            nuc = -step*(mol.atom_charges() @ mol.atom_coords()) @ FIELD
        elif kind == 'ao':
            op = perturbation(mol)
        else:
            raise ValueError(kind)
        h = mf.get_hcore()+step*op
        mf.get_hcore = lambda *args, **kwargs: h
    mf.run(conv_tol=1.e-14, conv_tol_grad=1.e-11, max_cycle=150)
    if not mf.converged:
        raise RuntimeError(f'unconverged {kind} reference')
    return mf, nuc


def analytical(results, kind):
    """Project both state and reference derivatives onto one tangent."""
    def project(r, prefix):
        if kind == 'coordinate':
            return np.sum(getattr(r, prefix+'gradient')*direction(r.mol))
        if kind == 'field':
            return -getattr(r, prefix+'dipole') @ FIELD
        return np.sum(getattr(r, prefix+'dm1')*perturbation(r.mol))
    return np.array([project(results[0], 'reference_')] + [project(r, '') for r in results])


def _roots(m, index):
    w = np.linalg.eigvals(m)
    low = w[np.argsort(w.real)[:index+2]]
    if np.max(abs(low.imag)) > 1.e-10 or np.min(np.diff(low.real)) < 1.e-5:
        raise RuntimeError('control requires distinct real low roots')
    return low[index].real


def determinant(mol, fitted, kind, step):
    mf, nuc = displaced(mol, kind, step)
    _, corr, jac, _, shifted = explicit_h4(mf, fitted)
    return float(mf.e_tot+nuc+corr) + np.array([
        [0.] + [_roots(m[s], 0) for s in SECTORS] for m in (jac, shifted)])


def spectrum(mf, fitted, frozen):
    """PySCF right-only Jacobian with first-order doubles, no left solve."""
    if getattr(mf, 'with_df', None) is not None and not fitted:
        # Supply exact ERIs without changing the Fock build of the DF SCF.
        cc = ccsd.CCSD(mf, frozen=frozen)
        eri = ccsd._make_eris_outcore(cc)
        cc.e_corr, cc.t1, cc.t2 = cc.init_amps(eri)
        cc.t1.fill(0.)
    else:
        cc, eri = reference(mf, fitted, frozen)
    roots = {}
    for name, cls in SECTORS.items():
        eom = cls(cc)
        imds = eom.make_imds(eri)
        roots[name] = np.column_stack([eom.matvec(x, imds)
                                       for x in np.eye(eom.vector_size())])
    return mf.e_tot+cc.e_corr, roots


def water_energy(mol, fitted, frozen, df_scf, kind, step):
    mf, nuc = displaced(mol, kind, step, df_scf=df_scf)
    ref, jac = spectrum(mf, fitted, frozen)
    return ref+nuc + np.array([0.] + [_roots(jac[s], 0) for s in SECTORS])


def check(label, mf, options, energy, backend, kinds=('coordinate', 'field', 'ao')):
    results = [grad.kernel(mf, s, backend=backend, **options) for s in SECTORS]
    for r in results:
        assert_allclose(r.gradient.sum(axis=0), 0., atol=2.e-8)
    print(label, backend, 'columns are MP2, IP, EA, EE')
    for kind in kinds:
        step = .001 if kind == 'coordinate' else .0001
        exact = analytical(results, kind)
        d = [(energy(kind, h)-energy(kind, -h))/(2*h) for h in (step, step/2)]
        extrap = (4*d[1]-d[0])/3
        if extrap.ndim == 2:
            print(kind, 'shifted projection minus commutator', extrap[1]-extrap[0])
            assert np.min(abs(extrap[1, 1:]-extrap[0, 1:])) > 1.e-6
            d = [x[0] for x in d]
            extrap = extrap[0]
        print(kind, 'analytic', exact)
        print('central errors', np.array(d)-exact, 'Richardson errors', extrap-exact)
        assert_allclose(extrap, exact, atol=2.e-7, rtol=0.)


def h4(fitted, backend='cpu', **kwargs):
    mf = hydrogen()

    def energy(kind, step):
        return determinant(mf.mol, fitted, kind, step)

    opts = dict(density_fit=fitted, auxbasis=AUX if fitted else None)
    check(f'H4 fit={fitted}', mf, opts, energy, backend, **kwargs)


def h2o(fitted, frozen, df_scf, backend='cpu', **kwargs):
    mol = gto.M(atom=water(0.), basis='sto-3g', verbose=0)
    mf = displaced(mol, 'coordinate', 0., df_scf=df_scf)[0]

    def energy(kind, step):
        return water_energy(mol, fitted, frozen, df_scf, kind, step)

    opts = dict(density_fit=fitted, auxbasis=AUX if fitted else None, frozen=frozen)
    check(f'water fit={fitted} frozen={frozen} df_scf={df_scf}', mf, opts, energy,
          backend, **kwargs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    backend = 'gpu' if args.gpu else 'cpu'
    for fitted in (False, True):
        h4(fitted, backend)
    for fit, frozen, df_scf in [(False, [1, 6], False), (True, 1, False),
                                (False, 1, True), (True, [0, 5], True)]:
        h2o(fit, frozen, df_scf, backend)
