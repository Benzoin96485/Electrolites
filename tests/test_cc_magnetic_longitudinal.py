"""Collinear CCSD spin couplings at fixed M_S, including non-axial projections."""
import numpy as np
import pytest
from pyscf import gto, scf
from pyscf.data import nist

from benchmarks.cc_longitudinal import (DOUBLET, field_energy, finite_fields, operators,
                                        reference, spectral, triplet_fci)
from electrolites import cc_magnetic as mag
from tests.test_cc_magnetic import PerturbedCC
from tests.test_nmr_response import WATER, _run

SPIN = ('fc', 'sd')
AXIS = np.array([2., 3., -1.])/np.sqrt(14.)
PAIRS = [(0, 1), (1, 0)]


def longitudinal(st, axis=None, *, terms=SPIN, pairs=PAIRS, **kwargs):
    return mag.spin_spin(st, pairs, spin_response='longitudinal', spin_axis=axis,
                         terms=terms, **kwargs)


def project(ops, axis):
    """Explicit operators on the three components of a nuclear moment."""
    fc, xx, yy, zz, xy, xz, yz = ops
    a, b, c = axis
    return (axis[:, None, None]*fc,
            np.array([a*xx+b*xy+c*xz, a*xy+b*yy+c*yz, a*xz+b*yz+c*zz]))


@pytest.fixture(scope='module')
def triplet():
    mf = reference('h3')
    h, a, b = triplet_fci(mf)
    e, raw = spectral(h, a, b)
    # All 49 elements are mixed energy differences in the fixed M_S=1 sector.
    d, half, best = finite_fields(lambda v: np.linalg.eigvalsh(h+v)[0], a, b, 1.e-3)
    assert abs(half-raw).max() < .26*abs(d-raw).max()
    np.testing.assert_allclose(best, raw, rtol=0., atol=1.2e-6)
    fa, ta = project(a, AXIS)
    fb, tb = project(b, AXIS)
    parts = {label: spectral(h, x, y)[1] for label, x, y in (
        ('fc', fa, fb), ('sd', ta, tb), ('total', fa+ta, fb+tb))}
    parts['fc_sd'] = parts['total']-parts['fc']-parts['sd']
    return mf, e+mf.energy_nuc(), raw, parts


@pytest.mark.parametrize('mode', ['unrelaxed', 'relaxed'])
def test_triplet_fci(triplet, mode):
    mf, exact, raw, projected = triplet
    st = mag.solve(mf, orbitals=mode, tol=1.e-10)
    assert abs(st.e_tot-exact) < 2.e-10
    q = longitudinal(st, axis=AXIS)
    assert q['spin_operators'] == ('fc', 'sd_xx', 'sd_yy', 'sd_zz', 'sd_xy', 'sd_xz', 'sd_yz')
    assert q['spin_response'] == 'longitudinal'
    np.testing.assert_allclose(q['K_spin'], [raw, raw.T], atol=1.e-7, rtol=0.)
    for name, x in projected.items():
        np.testing.assert_allclose(q['K'][name], [x, x.T], atol=1.e-7, rtol=0.)
    # At fixed spin direction, the two FC-SD contractions need not have
    # equal off-diagonals and their trace is generally nonzero.
    assert np.max(abs(q['K_iso']['fc_sd'])) > 1.e-3
    assert np.max(abs(projected['fc_sd']-projected['fc_sd'].T)) > .01
    np.testing.assert_allclose(3*q['K_iso']['fc'], q['K_fc'], atol=1.e-12)


@pytest.mark.parametrize('mode,frozen', [('unrelaxed', 0), ('relaxed', 1)])
def test_doublet_field(mode, frozen):
    mf = reference('nh2')
    st = mag.solve(mf, orbitals=mode, frozen=frozen, tol=1.e-10)
    q = longitudinal(st, AXIS, pairs=[(0, 1)])
    energy = field_energy(mf, frozen, mode == 'unrelaxed')
    x, y = np.array([.48, -.6, .64]), np.array([.36, .8, -.48])

    def op(k, direction):
        return np.einsum('x,xij->ij', direction, sum(project(operators(mf.mol, k), AXIS)))

    a, b = op(0, x), op(1, y)
    field = finite_fields(energy, [a], [b], 1.e-3)[2][0, 0]
    np.testing.assert_allclose(x @ q['K']['total'][0] @ y, field, atol=3.e-6, rtol=0.)


def test_relaxed_ccd_in_general_spin_orbitals():
    """Suppress singles in a separate general-spin finite-field solver."""
    mf = reference('nh2')
    st = mag.solve(mf, method='ccd', frozen=1, tol=1.e-10)
    cc = PerturbedCC(mf, frozen=1, doubles=True)
    _, fock = cc.hamiltonian()
    f0 = fock(cc.dm0)

    def energy(v):
        op = np.array([v, -v])
        p = cc.density(operator=op)
        delta = .5*np.sum((p-cc.dm0)*(f0+fock(p)))+np.sum(p*op)
        return cc.e_corr(operator=op)+delta.real

    x, y = [sum(project(operators(mf.mol, k), AXIS)) for k in (0, 1)]
    value = finite_fields(energy, x[1:2], y[2:3], 1.e-3)[2][0, 0]
    q = longitudinal(st, AXIS, pairs=[(0, 1)])
    assert abs(cc.e_corr()-st.e_corr) < 1.e-9
    np.testing.assert_allclose(q['K']['total'][0, 1, 2], value, atol=3.e-6, rtol=0.)


def test_rotation_isotope_and_selection():
    mf = reference('nh2')
    st = mag.solve(mf, orbitals='unrelaxed', tol=1.e-10)
    with pytest.raises(NotImplementedError, match='longitudinal'):
        mag.spin_spin(st, PAIRS, terms=SPIN)
    default = mag.spin_spin(st, PAIRS)
    assert 'K_spin' not in default
    q = longitudinal(st)
    assert q['spin_axis'] is None
    cache = set(st.work.cache)
    assert {('contact', 1), ('sd', 1)} <= cache
    np.testing.assert_allclose(q['J_fc'], default['J_fc'], atol=1.e-12)
    np.testing.assert_allclose(q['J']['fc'], default['J']['fc'], atol=1.e-12)
    assert np.max(abs(q['J_iso']['fc_sd'])) < 1.e-8
    directions = [longitudinal(st, axis) for axis in np.eye(3)]
    for name, x in q['K'].items():
        np.testing.assert_allclose(sum(d['K'][name] for d in directions), x, atol=1.e-12)
    for name, sl in [('fc', slice(0, 1)), ('sd', slice(1, 7))]:
        part = longitudinal(st, terms=name)
        assert set(part['K']) == {name, 'total'}
        np.testing.assert_allclose(part['K_spin'], q['K_spin'][:, sl, sl], atol=1.e-12)
        np.testing.assert_allclose(part['K'][name], q['K'][name], atol=1.e-12)
    a = longitudinal(st, -7*AXIS, terms=mag.J_TERMS)
    np.testing.assert_allclose(a['spin_axis'], -AXIS)
    np.testing.assert_allclose(a['K_spin'], q['K_spin'])
    assert set(st.work.cache)-cache == {('pso', 0), ('pso', 1)}
    unit = a['g_factors'][0]*a['g_factors'][1]*1.e19*nist.NUC_MAGNETON**2/nist.PLANCK
    np.testing.assert_allclose(q['J_spin'], unit*q['K_spin'], atol=1.e-11)
    rot = np.array([[-20, 4, 22], [20, -10, 20], [10, 28, 4]])/30
    new = mf.mol.atom_coords() @ rot+[3., -2., 5.]
    atoms = [(mf.mol.atom_symbol(k), r) for k, r in enumerate(new)]
    shifted = _run(atoms, spin=1, basis='sto-3g')
    other = mag.solve(shifted, orbitals='unrelaxed', tol=1.e-10)
    b = longitudinal(other, AXIS @ rot, terms=mag.J_TERMS, g_factors={1: -a['g_factors'][1]})
    rotated = longitudinal(other)
    for name, x in q['K'].items():
        np.testing.assert_allclose(rot.T @ x @ rot, rotated['K'][name], atol=1.e-6)
    for name, x in a['K'].items():
        np.testing.assert_allclose(rot.T @ x @ rot, b['K'][name], atol=1.e-6)
        np.testing.assert_allclose(rot.T @ a['J'][name] @ rot, -b['J'][name], atol=1.e-6)


def test_singlet_limit_and_options():
    mf = _run(WATER, basis='sto-3g')
    restricted = mag.solve(mf, tol=1.e-10)
    uhf = mag.solve(mf.to_uhf(), tol=1.e-10)
    with pytest.raises(ValueError, match='spin_response'):
        mag.spin_spin(uhf, spin_response='transverse')
    with pytest.raises(ValueError, match='spin_axis'):
        mag.spin_spin(uhf, spin_axis=AXIS)
    with pytest.raises(ValueError, match='fc or sd'):
        longitudinal(uhf, terms='pso')
    for axis in (0, [0, 0, 0], [1, 2], [1, 2, 1j], [1, np.inf, 3], [np.nan, 1, 0]):
        with pytest.raises(ValueError, match='spin_axis'):
            longitudinal(uhf, axis)
    singlet = mag.spin_spin(restricted, [(0, 1)], terms=SPIN)
    response = longitudinal(uhf, pairs=[(0, 1)])
    for t, x in singlet['J'].items():
        np.testing.assert_allclose(x, response['J'][t], atol=1.e-7)


def test_broken_symmetry_requires_opt_in():
    mol = gto.M(atom='H 0 0 0; H 0 0 1.8', basis='sto-3g', verbose=0)
    mf = scf.UHF(mol)
    mf.conv_tol, mf.conv_tol_grad = 1.e-13, 1.e-9
    mf.kernel(dm0=np.array([np.diag([1., 0.]), np.diag([0., 1.])]))
    assert mf.converged
    assert mf.spin_square()[0] > .5
    st = mag.solve(mf, orbitals='unrelaxed')
    with pytest.raises(NotImplementedError, match='longitudinal'):
        mag.spin_spin(st, terms='sd')
    assert np.isfinite(longitudinal(st)['J_spin']).all()


@pytest.mark.parametrize('mode,frozen', [('unrelaxed', 0), ('relaxed', 1)])
def test_doublet_gpu(mode, frozen):
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('requires a GPU')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('requires a GPU')
    pytest.importorskip('gpu4pyscf')
    mf = _run(DOUBLET, spin=1, basis='sto-3g')
    out = []
    for device, ref in [('cpu', mf), ('gpu', mf.to_gpu())]:
        st = mag.solve(ref, orbitals=mode, device=device, frozen=frozen, tol=1.e-10)
        q = longitudinal(st, AXIS)
        assert q['backend'] == device
        assert q['residual'] < 1.e-8
        out.append(q)
    for key in ('J_spin', 'K_spin'):
        np.testing.assert_allclose(out[0][key], out[1][key], atol=1.e-8)
    for t, x in out[0]['J'].items():
        np.testing.assert_allclose(x, out[1]['J'][t], atol=1.e-8)
