"""Delta-SCF saddle points: Hessian order, mode following, freeze-and-release, ORCA."""
import json

import numpy as np
from pyscf import dft, gto, scf
import pytest
from scipy.linalg import expm

from benchmarks.dscf_saddle import DATA, compare
from electrolites import auto_dscf as auto
from electrolites import dscf_saddle as ds
from electrolites import trah

WATER = 'O 0 0 0.1173; H 0 0.7572 -0.4692; H 0.1 -0.7572 -0.4692'
H2CO = 'C 0 0 0; O 0 0 1.2; H 0 .94 -.55; H 0 -.94 -.55'
METHANOL = ('C -0.047 0.664 0; O -0.047 -0.758 0; H -1.093 0.97 0; '
            'H 0.438 1.071 0.891; H 0.438 1.071 -0.891; H 0.862 -1.056 0')


def ground(atom, basis, xc=None, **kwargs):
    mol = gto.M(atom=atom, basis=basis, verbose=0, **kwargs)
    if xc is None:
        mf = scf.UHF(mol) if mol.spin else scf.RHF(mol)
    else:
        mf = dft.KS(mol, xc=xc)
        mf.grids.level = 1
    return mf.run(conv_tol=1e-13, conv_tol_grad=1e-9)


@pytest.fixture(scope='module')
def h2co():
    return ground(H2CO, '6-31g')


# ------------------------------------------------------------ order of a solution
def numerical_hessian(mf, h=1e-3):
    """d2E/dx2 from central differences of PySCF's orbital gradient, which is
    half of dE/dx for rotations between occupied and virtual orbitals."""
    c, occ = np.atleast_3d(mf.mo_coeff), np.atleast_2d(mf.mo_occ)
    c = c if mf.mo_coeff.ndim == 3 else c.reshape(1, *mf.mo_coeff.shape)
    n = c.shape[-1]
    pairs = [(s, a, i) for s in range(len(c)) for a in np.flatnonzero(occ[s] == 0)
             for i in np.flatnonzero(occ[s] > 0)]

    def gradient(k, step):
        s, a, i = pairs[k]
        x = np.zeros((n, n))
        x[a, i], x[i, a] = step, -step
        new = c.copy()
        new[s] = c[s] @ expm(x)
        new = new if len(c) == 2 else new[0]
        return 2*mf.get_grad(new, mf.mo_occ)

    return np.array([(gradient(k, h)-gradient(k, -h))/(2*h) for k in range(len(pairs))])


CASES = [('6-31g', None, [('a', 3, 5)], {}), ('sto-3g', 'pbe0', [('a', 3, 5)], {}),
         ('6-31g', None, [(4, 5)], {}), ('sto-3g', 'pbe', [(3, 5)], {}),
         ('sto-3g', None, [('b', 2, 5)], dict(charge=1, spin=1))]


@pytest.mark.parametrize('basis, xc, excitation, kwargs', CASES)
def test_order_against_numerical_and_dense_hessian(basis, xc, excitation, kwargs):
    r = ds.excite(ground(WATER, basis, xc, **kwargs), excitation, 'newton', conv_tol_grad=1e-9)
    assert r['converged']
    mf = r['mf']
    w = np.linalg.eigvalsh((lambda h: .5*(h+h.T))(numerical_hessian(mf)))
    n = int(np.sum(w < -1e-5))
    assert r['order'] == n > 0 and r['resolved'] and max(r['residuals']) < 1e-4
    assert len(r['eigenvalues']) > n or n == len(w)
    assert np.allclose(r['eigenvalues'], w[:len(r['eigenvalues'])], atol=2e-5)
    # The same from the full matrix of the analytic products.
    product = trah.gradient_hessian(mf)[2]
    full = 2*np.linalg.eigvalsh(product(np.eye(len(w))))
    assert np.allclose(r['eigenvalues'], full[:len(r['eigenvalues'])], atol=1e-7)


@pytest.mark.parametrize('xc', [None, 'pbe'])
def test_ground_state_has_order_zero(xc):
    mf = ground(H2CO, 'sto-3g', xc)
    r = ds.saddle_order(mf)
    assert r['order'] == 0 and r['eigenvalues'][0] > .1 and r['gradient_norm'] < 1e-7
    # Order 0 is a minimization. It returns to the ground state.
    new = mf.copy()
    c = mf.mo_coeff @ expm(.1*np.tri(len(mf.mo_occ), k=-1)-.1*np.tri(len(mf.mo_occ), k=-1).T)
    assert ds.gmf(new, c, mf.mo_occ, 0)['converged']
    assert new.e_tot == pytest.approx(mf.e_tot, abs=1e-9)


# ------------------------------------------------------------------- searches
def test_same_points_as_imom_and_newton(h2co):
    for pair, order in (((7, 8), 1), ((7, 9), 2), ((4, 8), 4)):
        r = {m: ds.excite(h2co, [('a', *pair)], m) for m in ds.METHODS}
        for m, x in r.items():
            assert x['converged'] and x['order'] == order, m
            assert x['e_tot'] == pytest.approx(r['newton']['e_tot'], abs=1e-8)
        assert r['gmf']['target'] == r['freeze-gmf']['target'] == order
        # An independent gradient of the final orbitals.
        mf = r['gmf']['mf']
        assert np.linalg.norm(mf.get_grad(mf.mo_coeff, mf.mo_occ)) < 1.1e-6


def test_collapse_is_cured():
    """IMOM does not converge and Newton steps collapse to a lower excitation."""
    mf = ground(METHANOL, '6-31g')

    def record(solvers):
        return auto.spectrum(mf, pairs=[(7, 13)], scheme='mixed', solvers=solvers,
                             orders=True)['records'][0]
    assert record('imom')['status'] == 'not converged'
    with pytest.warns(UserWarning, match='another dominant'):
        lost = record('newton')
    assert lost['dominant'] == (7, 10) and lost['order'] == 3
    for solvers in ('gmf', ('imom', 'newton', 'freeze-gmf')):
        found = record(solvers)
        assert found['status'] == 'accepted' and not found['changed']
        assert found['dominant'] == (7, 13) and found['order'] == 6
        assert found['solver'] in ('gmf', 'freeze-gmf')
        assert found['e_mixed'] > lost['e_mixed']+.04
        assert found['e_mixed'] == pytest.approx(mf.e_tot+13.656038/auto.HARTREE2EV, abs=1e-6)


def test_leaves_a_stationary_point_of_another_order(h2co):
    start = ds.excite(h2co, [('a', 7, 9)], 'newton', conv_tol_grad=1e-8)['mf']
    for target in (1, 3):
        new = start.copy()
        r = ds.gmf(new, start.mo_coeff, start.mo_occ, target)
        assert r['converged'] and r['kicks'] > 0
        assert ds.saddle_order(new)['order'] == r['order'] == target
        assert (r['e_tot'] > start.e_tot) == (target == 3)


def test_failure_is_reported(h2co):
    r = ds.excite(h2co, [('a', 4, 8)], 'gmf', max_cycle=2)
    assert not r['converged'] and r['status'] == 'cycle limit' and not r['mf'].converged
    assert r['omega_ev'] is None and r['order'] is None
    for method in ('imom', 'newton', 'freeze-newton', 'freeze-gmf'):
        r = ds.excite(h2co, [('a', 6, 8)], method, max_cycle=1)
        assert not r['converged'] and not r['mf'].converged and r['omega_ev'] is None
    r = auto.spectrum(h2co, pairs=[(4, 8)], scheme='mixed', solvers='gmf', max_cycle=2)
    assert not r['states'] and r['records'][0]['status'] == 'not converged'
    # A stationary point whose order cannot be resolved is not accepted either.
    point = trah._Point(*(lambda m: (m, m.start))(ds._model(h2co)))
    assert ds._report(1, np.array([-2e-5]), np.array([1e-4]), False)['order'] is None
    assert ds._full_order(point, np.random.default_rng(0))[3]


# --------------------------------------------------------- freeze and estimates
def test_constrained_minimum(h2co):
    work = auto._Determinants(h2co, conv_tol=1e-10, conv_tol_grad=1e-6, max_cycle=50,
                              level_shift=0.)
    occ = work.occ.astype(float)
    occ[0, [5, 9]] = 0, 1
    frozen = ds.aufbau_changes(work.energy, occ)
    assert frozen == ([5, 9], [])
    mf = work.empty(occ)
    start = mf.energy_tot(mf.make_rdm1(work.mo, occ))
    r = ds.freeze(mf, work.mo, occ, frozen, conv_tol_grad=1e-7)
    assert r['converged'] and not mf.converged and r['e_tot'] < start-1e-3
    c = mf.mo_coeff
    assert abs(c[0][:, [5, 9]]-work.mo[0][:, [5, 9]]).max() < 1e-12
    f = mf.get_fock(dm=mf.make_rdm1(c, occ))
    f = [x.T @ y @ x for x, y in zip(c, f)]
    o, v = [0, 1, 2, 3, 4, 6, 7], [8, *range(10, c.shape[-1])]
    assert abs(f[0][np.ix_(v, o)]).max() < 1e-6 and abs(f[1][8:, :8]).max() < 1e-6
    assert abs(f[0][np.ix_(v, [5])]).max() > 1e-4 or abs(f[0][np.ix_([9], o)]).max() > 1e-4


def test_aufbau_changes_and_estimates(h2co):
    e = np.array([[-3., -2., -1., 1., 2.], [-3., -2., -1., 1., 2.]])
    occ = np.array([[1., 0., 1., 0., 1.], [1., 1., 0., 0., 0.]])
    assert ds.aufbau_changes(e, occ) == ([1, 4], [])
    assert ds.aufbau_changes(e[0], 2*occ[0]) == [1, 4]
    # Inverted pairs: orbitals 2 and 4 above 1, and 4 above 3.
    assert ds.estimate_order(None, None, occ, mo_energy=e) == 3
    r = ds.excite(h2co, [('a', 7, 9)], 'newton')
    assert ds.estimate_order(r['mf'], method='hessian') == r['order'] == 2


@pytest.mark.parametrize('name, pairs, same', [('h2o.hf', 4, 9), ('meoh.hf', 1, 2)])
def test_orca_reference(name, pairs, same):
    rows, found = compare(json.loads(DATA.read_text())[name])
    rows = [x for x in rows if x[5] is not None and abs(x[5]) < 1e-4]
    assert len(found) == pairs and len(rows) == same
    assert {x[0] for x in rows if x[1] == 'fr'} == set(found)
    for _, method, _, _, _, shift, modes in rows:
        # The GMF references have gradients up to 1e-4. See the document.
        assert abs(shift) < (5e-9 if method == 'fr' or name == 'meoh.hf' else 5e-5)
        assert modes is None or modes < 3e-3


def test_unsupported_input(h2co):
    for kwargs, match in ((dict(method='mom'), 'method'), (dict(estimate='guess'), 'estimate'),
                          (dict(method='newton', order=1), 'mode following'),
                          (dict(order=-1), 'order'), (dict(order=10**6), 'order')):
        with pytest.raises(ValueError, match=match):
            ds.excite(h2co, [('a', 7, 8)], **kwargs)
    for x in ([('a', 8, 9)], [('c', 7, 8)], [(7, 8), ('a', 7, 8)], [('a', 7, 99)], []):
        with pytest.raises(ValueError):
            ds.excite(h2co, x)
    with pytest.raises(ValueError, match='open-shell'):
        ds.saddle_order(scf.ROHF(gto.M(atom='O', spin=2, verbose=0)).run())
    for kwargs in (dict(solvers='mom'), dict(solvers=()), dict(scheme='csf', solvers='gmf'),
                   dict(scheme='csf', orders=True)):
        with pytest.raises(ValueError):
            auto.spectrum(h2co, 1, **kwargs)
