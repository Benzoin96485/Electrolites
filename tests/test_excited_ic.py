"""Independent excited-state IC tests on isolated restricted roots."""
from copy import copy
from functools import partial
from unittest.mock import patch

import numpy as np
import pytest
from pyscf import lib
from pyscf.data import nist

from benchmarks.excited_ic import (CASES, WN, _kernel, difference, lih_pair, minimum,
                                   oscillator_sum, water, water_sum)
from electrolites import nonradiative as nr


@pytest.fixture(scope='module')
def singlets():
    return water('rhf-tda-s')


@pytest.mark.parametrize('singlet', [True, False])
def test_minors_against_explicit_determinants(singlet):
    rng = np.random.default_rng(325)
    s = np.eye(6)+rng.normal(size=(6, 6))*.15
    x = rng.normal(size=(2, 4))
    ref = [0, 1]
    ground = np.linalg.det(s[:2, :2])
    result = np.zeros_like(x)
    for i, a, j, b in np.ndindex(2, 4, 2, 4):
        bra, ket = ref.copy(), ref.copy()
        bra[i], ket[j] = a+2, b+2
        same = np.linalg.det(s[np.ix_(bra, ket)])*ground
        opposite = np.linalg.det(s[bra, :2])*np.linalg.det(s[:2, ket])
        result[i, a] += 2*x[j, b]*(same + (1 if singlet else -1)*opposite)
    np.testing.assert_allclose(_kernel(s, 2, singlet)(x), result, atol=1e-14)


@pytest.mark.parametrize('name', CASES)
def test_displaced_overlaps_and_total_energies(name):
    td = water(name)
    state = 2 if td.singlet else 3
    direction = np.array([[.05, -.04, .01], [.57, .13, .69], [-.1, -.31, .15]])
    raw = nr.nacme(td, state, final=1, etf=False)
    r = nr.ic_from_td(td, state, final=1, gamma=100., sigma=60., temperature=400.)
    assert r['surface_model'] == 'shared_curvature' and r['curvature_source'] == 'ground'
    assert r['coupling_model'] == ('tda' if CASES[name][1] else 'td_metric')
    assert r['response_residual'] < 1e-8
    etf = r['cartesian_nac']
    np.testing.assert_allclose(etf.sum(axis=0), 0., atol=1e-9)
    assert np.linalg.norm(raw.sum(axis=0)) > .01
    estimates = [difference(td, lambda mol: water(name, mol=mol), state, 1, direction, h)
                 for h in (8e-4, 4e-4)]
    analytic = [np.sum(direction*x) for x in (raw, etf, r['initial_gradient'], r['final_gradient'])]
    np.testing.assert_allclose(analytic, (4*estimates[1]-estimates[0])/3, atol=5e-9, rtol=0.)
    np.testing.assert_allclose(r['rate'], water_sum(r, 36), rtol=2e-9)


@pytest.mark.parametrize('etf', [True, False])
def test_phase_and_reciprocity(singlets, etf):
    td = copy(singlets)
    td.xy = list(td.xy)
    options = dict(etf=etf, gamma=120., hessian=td._scf.Hessian().kernel())
    down = nr.ic_from_td(td, 2, final=1, **options)
    up = nr.ic_from_td(td, 1, final=2, **options)
    for key in ('e00', 'coupling_gap', 'cartesian_nac', 'displacement', 'gradient', 'nac'):
        np.testing.assert_allclose(up[key], -down[key], atol=1e-9, rtol=0.)
    assert 0 < up['rate'] < down['rate']
    x, y = td.xy[0]
    td.xy[0] = -x, -y
    changed = nr.ic_from_td(td, 2, final=1, **options)
    np.testing.assert_allclose(changed['rate'], down['rate'], rtol=1e-10)
    np.testing.assert_allclose(changed['cartesian_nac'], -down['cartesian_nac'], atol=1e-10)


@pytest.mark.parametrize('spin,state', [('singlet', 2), ('triplet', 3)])
def test_run_shared_curvature_and_override(singlets, spin, state):
    mf = singlets._scf
    h = mf.Hessian().kernel()
    td = water('rhf-tda-'+spin[0])
    opts = dict(state=state, final=1, hessian=h, gamma=90., cutoff=2000.)
    a = nr.ic_from_td(td, **opts)
    b = nr.run(mf, 'ic', nroots=4, spin=spin, e00=2600., **opts)
    assert b['spin'] == spin and b['state'] == state and b['final'] == 1
    assert b['curvature_source'] == 'supplied'
    assert b['e00'] == 2600. and b['rate'] != a['rate']
    assert b['response']['solver'] == 'dense'
    for key in ('predicted_e00', 'coupling_gap', 'cartesian_nac', 'displacement'):
        np.testing.assert_allclose(b[key], a[key], atol=1e-9)
    gap = (td.e[state-1]-td.e[0])*WN
    assert b['coupling_gap'] == pytest.approx(gap)
    for label, root in [('initial', state), ('final', 1)]:
        driver = td.Gradients()
        driver.cphf_conv_tol = 1e-11
        # PySCF also stops on a squared subspace norm. Resolve the reference
        # gradient to its requested tolerance. Only alter this reference call.
        with patch.object(lib, 'krylov', partial(lib.krylov, lindep=1e-24)):
            g = driver.kernel(state=root)
        np.testing.assert_allclose(b[label+'_gradient'], g, atol=2e-9, rtol=0.)
        slope = np.einsum('mia,ia->m', b['modes'], g)/np.sqrt(nist.AMU2AU)
        k = -slope/(b['frequency']/WN)**1.5
        np.testing.assert_allclose(b[label+'_displacement'], k, atol=2e-8)
        assert b[label+'_relaxation'] == pytest.approx(.5*k**2 @ b['frequency'])
    expected = gap-b['initial_relaxation']+b['final_relaxation']
    assert a['e00'] == pytest.approx(expected)
    np.testing.assert_allclose(b['displacement'], b['initial_displacement']-b['final_displacement'])
    assert abs(gap-b['reorganization_energy']-expected) > 1.


def test_iterative_triplet_only(singlets):
    mf = singlets._scf
    options = dict(state=3, final=1, nroots=4, spin='triplet', tda=False, gamma=100.,
                   hessian=mf.Hessian().kernel(), conv_tol=1e-10)
    a = nr.run(mf, 'ic', **options, solver='dense')
    b = nr.run(mf, 'ic', **options, solver='iterative')
    assert b['response']['solver'] == 'iterative'
    np.testing.assert_allclose(a['rate'], b['rate'], rtol=1e-7)
    np.testing.assert_allclose(a['coupling_gap'], b['coupling_gap'], atol=1e-7)


def test_two_minima():
    surfaces = [minimum(state) for state in (1, 4)]
    r = lih_pair(surfaces)
    assert r['surface_model'] == 'adiabatic' and r['curvature_source'] == 'supplied'
    assert r['state'] == 4 and r['final'] == 1
    assert abs(r['coupling_gap']-r['e00']) > 1.
    assert r['e00'] == pytest.approx(19411.43, abs=.01)
    assert r['rate'] == pytest.approx(1125863., rel=1e-5)
    np.testing.assert_allclose(r['rate'], oscillator_sum(r), rtol=5e-10)


@pytest.mark.parametrize('final', [True, False, 1., -1, 2, 5])
def test_invalid_final(singlets, final):
    with pytest.raises(ValueError):
        nr.nacme(singlets, 2, final=final)


def test_bad_surface_and_spin(singlets):
    with pytest.raises(ValueError, match='final excited-state Hessian'):
        nr.ic_from_td(singlets, 2, final=1, initial_mol=singlets.mol)
    with pytest.raises(ValueError, match='together'):
        nr.ic_from_td(singlets, 2, final=1, hessian=np.eye(9), adiabatic_energy=.01)
    with pytest.raises(ValueError, match='singlet'):
        nr.run(singlets._scf, 'ic', spin='triplet')
    with pytest.raises(ValueError, match='IC spin'):
        nr.run(singlets._scf, 'ic', spin='doublet')
    with pytest.raises(ValueError, match='only to IC'):
        nr.run(singlets._scf, 'isc', spin='triplet')
    with pytest.raises(ValueError, match='etf'):
        nr.nacme(singlets, 2, final=1, etf=1)


def test_bad_response(singlets):
    td = copy(singlets)
    td.converged = np.array([False, True, True, True])
    with pytest.raises(ValueError, match='converge'):
        nr.nacme(td, 2, final=1)
    td.converged = singlets.converged
    td.e = td.e.copy()
    td.e[2] = td.e[0]+1e-11
    with pytest.raises(NotImplementedError, match='degenerate'):
        nr.nacme(td, 2, final=1)
    td.e[2] = singlets.e[2]
    td.xy = list(singlets.xy)
    td.xy[0] = td.xy[1]
    with pytest.raises(ValueError, match='nonorthogonal'):
        nr.nacme(td, 2, final=1)
    td.xy[0] = td.xy[2]
    with pytest.raises(RuntimeError, match='residual'):
        nr.nacme(td, 2, final=1)
    td.xy[0] = (td.xy[2][0], np.zeros_like(td.xy[2][0]))
    with pytest.raises(ValueError, match='same response type'):
        nr.nacme(td, 2, final=1)
    td.frozen = [0]
    with pytest.raises(NotImplementedError, match='frozen'):
        nr.nacme(td, 2, final=1)
