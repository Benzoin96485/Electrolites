"""Electronic derivatives, transport and local vibronic models from valence EE-ADC(2)."""
from copy import copy

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf.data import nist
from scipy.linalg import block_diag

from benchmarks import adc_degenerate as probe
from benchmarks import adc_ic as control
from electrolites import (adc_degenerate, adc_ee, adc_ic, adc_vibration,
                          nonradiative, radc_grad, uadc_grad)
from electrolites import _adc_connection as connection
from electrolites import _vibronic as vib


def _rotate(adc, roots, q):
    other = copy(adc)
    other._adc_es = copy(adc._adc_es)
    other.U = other._adc_es.U = adc.U.copy()
    other.U[:, roots] = adc.U[:, roots] @ q
    return other


def _hessian(a):
    # Positive test curvature with no spatial symmetry.
    return np.diag(np.linspace(.10, .29, 3*a.mol.natm))


@pytest.fixture(scope='module')
def water():
    return control.case('H2O')[0]


@pytest.fixture(scope='module')
def ammonia():
    return control.case('NH3')[0]


@pytest.fixture(scope='module')
def lih():
    return control.case('LiH')[0]


@pytest.mark.parametrize('name,fit,jk', [
    ('LiH', False, False), ('H2O-T', True, False), ('NH2', False, True),
    ('NH3', False, False), ('CH3', True, True)])
def test_fermion_matrices(name, fit, jk):
    etf, raw = control.check(name, fit=fit, jk=jk)
    assert etf['error'] < 2.e-8 and raw['error'] < 2.e-8
    assert etf['commutator_residual'] < 1.e-8
    if name == 'LiH':
        assert etf['doubles'][1] > .95


@pytest.mark.parametrize('name,partner', [('NH3', (1, 2)), ('CH3', (0, 1))])
def test_complete_manifold(name, partner):
    a, roots = control.case(name)
    mode = uadc_grad if a.mol.spin else radc_grad
    m = adc_ic.blocks(a, roots)
    g = m['gradient_matrix']
    assert_allclose(g, g.swapaxes(0, 1), rtol=0., atol=1.e-13)
    assert m['rank_verified'] and m['separation'] > 10.
    hf = adc_degenerate.kernel(a, partner)
    assert_allclose(g[np.ix_(partner, partner)], hf.gradient_matrix, atol=1.e-9, rtol=0.)
    i = next(i for i in roots if i not in partner)
    assert_allclose(g[i, i], mode.kernel(a, i).gradient, atol=1.e-9, rtol=0.)
    q = np.eye(3)
    q[np.ix_(partner, partner)] = [[.6, -.8], [-.8, -.6]]
    q[i, i] = -1
    b = _rotate(a, roots, q)
    gb = adc_ic.blocks(b, roots)['gradient_matrix']
    assert_allclose(gb, np.einsum('ip,ijax,jq->pqax', q, g, q), atol=1.e-9, rtol=0.)
    x = adc_ic.transport(a, b, roots, other_roots=(2, 0, 1))
    assert_allclose(x['overlap'], q[:, [2, 0, 1]], atol=2.e-10)
    assert_allclose(x['transported_overlap'], np.eye(3), atol=1.e-9)
    assert_allclose(x['hamiltonian'], m['hamiltonian'], atol=2.e-7, rtol=0.)
    assert x['competitor'] < 1.e-9 and x['max_leakage'] < 1.e-10


@pytest.mark.parametrize('etf', [True, False])
def test_displaced_polar(ammonia, etf):
    a = ammonia
    roots = (2, 0, 1)
    direction = probe.probe(a.mol)[0]
    scan = adc_ic.stencil(a, roots, direction, order=4, step=.001, etf=etf)
    g = adc_ic.blocks(a, roots, etf=etf)['gradient_matrix']
    assert_allclose(scan['directional_matrix'][:, :, 0],
                    np.einsum('ijax,ax->ij', g, direction), atol=2.e-8, rtol=0.)
    assert len(scan['samples']) == 4
    for sample in scan['samples']:
        s = sample['transported_overlap']
        assert_allclose(s, s.T, atol=1.e-11)
        assert np.linalg.eigvalsh(s).min() > .99
        assert sample['other_roots'] == (0, 1, 2)
        assert sample['orbital_overlap'] > .99


def test_ao_gauge(water):
    roots = (0, 1, 2)
    a = adc_ic.blocks(water, roots)
    b = adc_ic.blocks(water, roots, etf=False)
    g, raw = (x['gradient_matrix'] for x in (a, b))
    assert_allclose(g.sum(axis=2), 0., atol=2.e-10)
    assert abs(raw.sum(axis=2)).max() > 1.e-4
    assert_allclose(g.diagonal(), raw.diagonal(), atol=1.e-10)
    assert_allclose(a['reference_gradient'], b['reference_gradient'], atol=1.e-10)
    u = np.tile([0., 0., 1.], (water.mol.natm, 1))
    for etf, grad in [(True, g), (False, raw)]:
        x = adc_ic.stencil(water, roots, u, step=1.e-4, etf=etf)
        assert_allclose(x['directional_matrix'][..., 0], grad.sum(axis=2)[..., 2],
                        atol=5.e-8, rtol=0.)


def test_orbital_identity_is_checked(water, monkeypatch):
    real = connection._commutator

    def wrong(*args):
        return -real(*args)

    monkeypatch.setattr(connection, '_commutator', wrong)
    with pytest.raises(ArithmeticError, match='commutator'):
        adc_ic.blocks(water, (0, 1, 2))


def test_stencil_and_dynamics(lih):
    roots = (4, 3)
    times = np.linspace(0., 2., 7)
    model = adc_ic.dynamics(lih, roots, times, initial=4, levels=10)
    assert model['curvature_source'] == 'mp2'
    assert model['stencil_error'] < 1.e-6
    assert model['population'][-1, 1] > 1.e-6
    assert_allclose(model['frequency'], [1782.598], atol=.03, rtol=0.)
    assert_allclose(model['electronic_density'], control.exponential(model, [1., 0.]), atol=2.e-11)
    mass = model['mass'].copy()
    mass[1] *= 2.
    expected = np.sqrt(np.sum(1./mass)/np.sum(1./model['mass']))
    deuterated = adc_ic.lvc(lih, roots, hessian=model['stencil']['reference_hessian'],
                            mass=mass, modes=0)
    assert_allclose(deuterated['frequency'], expected*model['frequency'], rtol=1.e-8)


def test_packet_and_phase(water):
    roots = [2, 0, 1]
    times = np.linspace(0., 1., 5)
    q = np.diag([1., -1., -1.])
    b = _rotate(water, roots, q)
    u = np.array([.6, .8j, 0.])
    kw = dict(hessian=_hessian(water), levels=(3, 4), modes=(0, 2))
    a = adc_ic.dynamics(water, roots, times, initial=u, **kw)
    z = adc_ic.dynamics(b, roots, times, initial=q.T @ u, **kw)
    assert_allclose(a['electronic_density'], control.exponential(a, u), atol=2.e-11)
    assert_allclose(z['electronic_density'], q.T @ a['electronic_density'] @ q, atol=2.e-11)
    assert_allclose(z['population'], a['population'], atol=2.e-11)


def test_centroid_projection(water):
    h = _hessian(water)
    x = adc_ic.subspace(water, [2], [0], hessian=h, e00=None, gamma=100.)
    base = (water.E[2]-water.E[0])
    g, f = x['initial_gradient_matrix'][0, 0], x['final_gradient_matrix'][0, 0]
    model, info = vib.gradient_model(water.mol, h, base, g, None, None, 0., final_gradient=f)
    assert_allclose(x['displacement'], model['displacement'], atol=1.e-12)
    assert_allclose(x['predicted_e00'], model['e00'], atol=1.e-8)
    assert_allclose(x['initial_relaxation'], info['initial_relaxation'], atol=1.e-8)
    assert_allclose(x['final_relaxation'], info['final_relaxation'], atol=1.e-8)
    assert_allclose(x['initial_slope_rms'], 0., atol=1.e-10)
    d = x['transition_gradient'][0, 0]/base
    projection = np.einsum('max,ax->m', info['modes'], d)/np.sqrt(nist.AMU2AU)
    assert_allclose(x['nac'][0, 0], projection, atol=1.e-12)
    y = nonradiative.ic(model['frequency'], model['displacement'], model['e00'],
                         projection, gamma=100.)
    assert x['rate'] > 1.e-8
    assert_allclose(x['rate'], y['rate'], atol=1.e-8, rtol=1.e-9)
    assert x['surface_model'] == 'centroid_gradients'
    reverse = adc_ic.subspace(water, 0, 2, hessian=h, gamma=100.)
    assert_allclose(x['transition_gradient'], reverse['transition_gradient'], atol=2.e-10)
    assert_allclose(x['nac'], -reverse['nac'], atol=2.e-11)
    assert_allclose(x['predicted_e00'], -reverse['predicted_e00'], atol=1.e-8)


@pytest.mark.parametrize('levels', [None, 5])
def test_group_invariance(ammonia, levels):
    q = np.array([[.6, .8], [.8, -.6]])
    other = _rotate(ammonia, (1, 2), q)
    kw = dict(hessian=_hessian(ammonia), modes=(0, 2), levels=levels, gamma=250.)
    x, y = [adc_ic.subspace(a, [1, 2], 0, **kw) for a in (ammonia, other)]
    assert_allclose(x['initial_slope_rms'], y['initial_slope_rms'], atol=2.e-8)
    assert_allclose(q.T @ x['nac'][0], y['nac'][0], atol=2.e-10)
    assert x['rate'] > 0.
    assert_allclose(x['rate'], y['rate'], rtol=1.e-8)
    assert x['initial_slope_rms'].max() > 1.
    if levels is None:
        assert x['surface_model'] == 'centroid_gradients'
    else:
        assert x['surface_model'] == 'linear_vibronic'
    if levels is not None:
        times = np.linspace(0., .5, 5)
        rho = np.diag([0., .5, .5])
        a, b = [adc_ic.dynamics(m, (0, 1, 2), times, initial=rho, hessian=kw['hessian'],
                                modes=kw['modes'], levels=levels) for m in (ammonia, other)]
        r = block_diag(1., q)
        assert_allclose(b['electronic_density'], r.T @ a['electronic_density'] @ r, atol=2.e-10)
        assert_allclose(a['population'][:, 0], b['population'][:, 0], atol=2.e-10)



def test_root_guards(ammonia):
    a = ammonia
    for bad in ([], [0, 0], [-1], True, [0.], None, len(a.E)):
        with pytest.raises(ValueError):
            adc_ic.blocks(a, bad)
    with pytest.raises(ValueError, match='isolated'):
        adc_ic.blocks(a, (1,), verify_count=False)
    with pytest.raises(ValueError, match='buffer'):
        adc_ic.blocks(a, (len(a.E)-1,), verify_count=False)
    with pytest.raises(ValueError, match='isolated'):
        adc_ic.blocks(a, (0,), min_gap=1.e6)
    with pytest.raises(ValueError, match='disjoint'):
        adc_ic.subspace(a, (1, 2), (2, 0))
    with pytest.raises(ValueError, match='degenerate'):
        adc_ic.subspace(a, 1, 2)
    with pytest.raises(ValueError, match='centroid'):
        adc_ic.subspace(a, (1, 2), 0, levels=4, e00=10.)
    with pytest.raises(ValueError, match='common harmonic'):
        adc_ic.subspace(a, (1, 2), 0, duschinsky=np.eye(2))
    with pytest.raises(ValueError, match='initial ADC root'):
        adc_ic.dynamics(a, (1, 2), [0., 1.], initial=0, levels=3)
    with pytest.raises(TypeError, match='etf'):
        adc_ic.blocks(a, (1, 2), etf='yes')
    with pytest.raises(TypeError, match='verify_count'):
        adc_ic.blocks(a, (1, 2), verify_count=1)
    with pytest.raises(ValueError, match='cutoff'):
        adc_ic.lvc(a, (1, 2), hessian=_hessian(a), modes=[0, 0])
    with pytest.raises(ValueError, match='unstable'):
        adc_ic.lvc(a, (1, 2), hessian=-_hessian(a))
    with pytest.raises(ValueError, match='order'):
        adc_ic.stencil(a, (1, 2), order=3)
    with pytest.raises(ValueError, match='directions'):
        adc_ic.stencil(a, (1, 2), np.zeros((a.mol.natm, 3)))
    with pytest.raises(NotImplementedError, match='valence'):
        adc_ic.blocks(a._scf, (0,))


def test_bad_or_missing_vectors(water):
    b = _rotate(water, [0], np.eye(1))
    b._adc_es.U[0, 0] += .01
    with pytest.raises(RuntimeError, match='residual'):
        adc_ic.blocks(b, [0, 1])
    b = _rotate(water, [0], np.eye(1))
    b._adc_es.conv = np.zeros(len(b.E), dtype=bool)
    with pytest.raises(RuntimeError, match='unconverged'):
        adc_ic.blocks(b, [0])
    # A proper eigenpair with a false rank still passes its own matvec.
    b = _rotate(water, [0], np.eye(1))
    b.E = b._adc_es.E = water.E[1:]
    b.U = b._adc_es.U = water.U[:, 1:]
    b.conv = b._adc_es.conv = water.conv[1:]
    b.residual = b._adc_es.residual = water.residual[1:]
    with pytest.raises(RuntimeError, match='missing'):
        adc_ic.blocks(b, (0, 1))
    assert not adc_ic.blocks(b, (0, 1), verify_count=False)['rank_verified']
    # Omit only the first buffer. The root being selected is still exact.
    b.E = b._adc_es.E = np.delete(water.E, 1)
    b.U = b._adc_es.U = np.delete(water.U, 1, axis=1)
    with pytest.raises(RuntimeError, match='missing'):
        adc_ic.blocks(b, 0)


def test_transport_guards(water, ammonia):
    with pytest.raises(ValueError, match='keep atoms'):
        adc_ic.transport(water, ammonia, (0, 1))
    with pytest.raises(ValueError, match='manifold lost'):
        adc_ic.transport(water, water, (0, 1), other_roots=(0, 2))
    with pytest.raises(ValueError, match='manifold dimensions'):
        adc_ic.transport(water, water, (0, 1), other_roots=(0,))
    with pytest.raises(ValueError, match='at most one'):
        adc_ic.transport(water, water, (0,), min_overlap=1.1)
    with pytest.raises(ValueError, match='not enough'):
        adc_ic.transport(water, adc_ee.solve(water._scf, 1), (0, 1))
    with pytest.raises(ValueError, match='keep atoms'):
        adc_ic.transport(water, adc_ee.solve(water._scf, 4, frozen=1), (0, 1))
    with pytest.raises(ValueError, match='keep atoms'):
        adc_ic.transport(water, adc_ee.solve(water._scf, 4, triplet=True), (0, 1))
    mol = water.mol
    p = mol.set_geom_(mol.atom_coords()+1., unit='Bohr', inplace=False)
    b = adc_ee.solve(adc_vibration._reference(water._scf, p), 5)
    with pytest.raises(ValueError, match='orbital space'):
        adc_ic.transport(water, b, (0, 1))
    with pytest.raises(RuntimeError, match='displacement.*orbital space'):
        adc_ic.stencil(water, (0, 1), np.ones((mol.natm, 3)), step=1.)



def test_active_orbital_gauge(ammonia):
    # Recompute after rotating every degenerate active MO pair.
    mf = copy(ammonia._scf)
    mf.mo_coeff = mf.mo_coeff.copy()
    pairs = np.where(abs(np.diff(mf.mo_energy)) < 1.e-9)[0]
    assert len(pairs)
    for i in pairs:
        block = mf.mo_coeff[:, i:i+2]
        block[:] = block @ np.array([[.8, .6], [.6, -.8]])
    b = adc_ee.solve(mf, 6, frozen=(0, 1))
    ids = (0, 1, 2)
    for etf in (True, False):
        aligned = adc_ic.transport(ammonia, b, ids, etf=etf)
        q = aligned['rotation']
        assert_allclose(aligned['singular_values'], 1., atol=2.e-9, rtol=0.)
        x = adc_ic.blocks(ammonia, ids, etf=etf)
        y = adc_ic.blocks(b, ids, etf=etf)
        matrix = np.einsum('ki,lj,klax->ijax', q, q, y['gradient_matrix'])
        assert_allclose(x['gradient_matrix'], matrix, atol=1.e-8, rtol=0.)


def test_frozen_degeneracy(ammonia):
    mf = ammonia._scf
    i = int(np.where(abs(np.diff(mf.mo_energy)) < 1.e-9)[0][0])
    cut = adc_ee.solve(mf, 5, frozen=(i,))
    with pytest.raises(ValueError, match='frozen boundary'):
        adc_ic.blocks(cut, (0,))
    with pytest.raises(ValueError, match='frozen boundary'):
        adc_ic.transport(cut, cut, (0,))



def test_competing_radical_root():
    """A displaced CH3 manifold mixes with root 2 in zero-based indexing."""
    mol = probe.molecule('CH3')
    mf = adc_vibration._reference(probe.uadc_grad.reference(mol)[0], mol)
    a = adc_ee.solve(mf, 8)
    u = probe.probe(mol)[0]

    def moved(x):
        p = mol.set_geom_(mol.atom_coords()+x*u, unit='Bohr', inplace=False)
        return adc_ee.solve(adc_vibration._reference(mf, p), 8)

    b = moved(.5)
    with pytest.raises(ValueError, match='manifold lost'):
        adc_ic.transport(a, b, (0, 1))
    # Relaxing only the singular-value floor still catches the competitor.
    with pytest.raises(ValueError, match='ambiguous'):
        adc_ic.transport(a, b, (0, 1), min_overlap=.6)
    x = adc_ic.transport(a, b, (0, 1), min_overlap=.6, ambiguity_tol=0.)
    assert .71 < x['singular_values'][-1] < .73 and .67 < x['competitor'] < .70
    assert x['max_leakage'] > .45
    # The projection recovers after the avoided crossing with new labels.
    y = adc_ic.transport(a, moved(.6), (0, 1))
    assert y['other_roots'] == (0, 2) and y['max_leakage'] < .30



def test_determinant_to_oscillator_rate(lih):
    """One diatomic mode in atomic units, explicit broadened final-level sum."""
    u = np.zeros((2, 3))
    u[1, 2] = 1.
    (matrix, _), _ = control.independent(lih, (4, 3), u)
    spring, levels, gamma = .18, 40, 120.
    stretch = np.array([0., 0., -1., 0., 0., 1.])
    h = spring*np.outer(stretch, stretch)
    mass = np.array([7., 2.])
    reduced = nist.AMU2AU/(1./mass).sum()
    omega = np.sqrt(spring/reduced)
    a = np.diag(np.sqrt(np.arange(1, levels)/2.), 1)
    oscillator = omega*np.diag(np.arange(levels))
    gap = lih.E[4]-lih.E[3]
    slope = matrix.diagonal()/np.sqrt(reduced*omega)
    ei, vi = np.linalg.eigh(oscillator+slope[0]*(a+a.T))
    ef, vf = np.linalg.eigh(oscillator+slope[1]*(a+a.T))
    kinetic = matrix[1, 0]/gap*np.sqrt(omega/reduced)
    amp = kinetic*vf.T @ (a-a.T) @ vi[:, 0]
    width = gamma/vib._WN
    delta = width/np.pi/((gap+ei[0]-ef)**2+width**2)
    expected = 2*np.pi*nist.HARTREE2J/nist.HBAR*(abs(amp)**2 @ delta)
    actual = adc_ic.subspace(lih, 4, 3, hessian=h, mass=mass, levels=levels,
                             gamma=gamma, temperature=0.)
    assert_allclose(actual['frequency'][0]/vib._WN, omega, rtol=2.e-8)
    assert_allclose(actual['rate'], expected, rtol=2.e-6)



def test_closed_shell_spin_blocks(water):
    """A common UHF space contains both symmetry sectors with zero scalar cross term."""
    mf = water._scf
    triplet = adc_ee.solve(mf, 4, triplet=True)
    uhf = adc_ee.solve(mf.to_uhf(), 12)
    groups, rows = control._labels(uhf._scf, ((), ()))
    r = (0, 1, 2)
    indices = []
    q = []
    for adc in (water, triplet):
        ids = tuple(int(abs(uhf.E-e).argmin()) for e in adc.E[:3])
        assert_allclose(uhf.E[list(ids)], adc.E[:3], atol=2.e-10, rtol=0.)
        overlap = control._lift(uhf, ids, groups, rows).T @ control._lift(adc, r, groups, rows)
        assert_allclose(overlap.T @ overlap, np.eye(3), atol=2.e-9)
        q.append(overlap)
        indices.extend(ids)
    for etf in (True, False):
        g = adc_ic.blocks(uhf, indices, etf=etf)['gradient_matrix']
        assert_allclose(g[:3, 3:], 0., atol=2.e-9)
        for k, adc in enumerate((water, triplet)):
            sl = slice(k*3, (k+1)*3)
            expected = adc_ic.blocks(adc, r, etf=etf)['gradient_matrix']
            actual = np.einsum('ia,jb,ijxy->abxy', q[k], q[k], g[sl, sl])
            assert_allclose(expected, actual, atol=2.e-9, rtol=0.)
