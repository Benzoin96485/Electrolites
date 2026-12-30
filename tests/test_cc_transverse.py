"""Spinor Hamiltonian, two-sided projection, orbital response and numerical boundaries."""
from functools import lru_cache

import numpy as np
import pytest
from pyscf import gto, scf

from benchmarks._cc_transverse_fields import Determinants
from benchmarks.cc_transverse import CASES, reference
from electrolites import cc_magnetic as mag
from electrolites import cc_transverse as trans

AXIS = [.3, .4, -1.]
PAIR = [(0, 1)]


@lru_cache(None)
def state(name, orbitals='relaxed', device='cpu'):
    return mag.solve(reference(name), orbitals=orbitals, device=device)


@pytest.mark.parametrize('name', ['electron', 'hole', 'triplet', 'holes'])
@pytest.mark.parametrize('mode,bias', [('projected', 0.), ('biased', .04), ('constrained', .04)])
def test_complete_ccsd_all_three_pauli_matrices(name, mode, bias):
    st = state(name)
    d = Determinants(st.mf)
    q = trans.spin_spin(st, PAIR, mode=mode, bias=bias, spin_axis=AXIS)
    y = d.tensors(bias, AXIS, mode == 'constrained')
    for t, v in y.items():
        np.testing.assert_allclose(q['K'][t][0], v, rtol=0., atol=1.e-7)
        np.testing.assert_allclose(q['K_longitudinal'][t]+q['K_transverse'][t], q['K'][t])
    z, count, gap = d.spectrum(bias, mode == 'constrained')
    assert count == (1 if bias else st.mf.mol.spin+1)
    assert gap > .01
    np.testing.assert_allclose(q['K_spin_transverse'][0], z, rtol=0., atol=1.e-7)
    if bias:
        assert q['diagnostics']['rotation_defect'] < 1.e-8
    else:
        assert q['definition'] == 'spin_partner_projection'
        assert q['diagnostics']['partner_defect'] < 1.e-8
        # Select the highest M before taking derivatives. Remove all
        # other degenerate partners from these independent displacements.
        a, b = (d.exact_fields(0., h) for h in (8.e-5, 4.e-5))
        np.testing.assert_allclose((4*b-a)/3, z, rtol=0., atol=2.e-7)
        if name == 'triplet':
            assert abs(z[0, 0]-q['K_spin_longitudinal'][0, 0, 0]) > 10.


@pytest.mark.parametrize('orbitals', ['unrelaxed', 'relaxed'])
@pytest.mark.parametrize('mode,bias', [('projected', 0.), ('biased', .04), ('constrained', .04)])
def test_nontrivial_gccsd_against_fields(orbitals, mode, bias):
    st = state('h3', orbitals)
    d = Determinants(st.mf)
    q = trans.spin_spin(st, PAIR, mode=mode, bias=bias)
    target = q['K_spin_transverse'][0]
    relaxed = orbitals == 'relaxed'
    c = None
    if mode == 'constrained':
        c = d.compensate(bias, relaxed, 8.e-5)
        np.testing.assert_allclose(q['diagnostics']['compensator'], c, atol=2.e-8, rtol=0.)
    ij = [(0, 0), (0, 4), (6, 0), (1, 2), (3, 5)]
    a, b = (d.fields(bias, relaxed, h, ij, c, mode == 'projected') for h in (8.e-5, 4.e-5))
    for i, j in ij:
        assert abs((4*b[i, j]-a[i, j])/3-target[i, j]) < 2.e-6
    assert d.cc_norm < 1.e-13 and d.hf_norm < 5.e-12
    assert d.overlap > .999 and d.jump < .01
    if mode == 'projected':
        # A small but resolved error remains vs the full determinant spectrum.
        assert q['definition'] == 'constrained_spin_tangent'
        assert .01 < abs(target[0, 0]-d.spectrum(0.)[0][0, 0]) < .1
        assert q['diagnostics']['cc_min_singular'] < .0004
        assert q['diagnostics']['cc_constrained_min'] > .1
    elif not relaxed:
        assert q['diagnostics']['rotation_defect'] > .001


def test_laurent_finite_part_is_not_spin_projection():
    st = state('h3')

    def calc(mode, bias):
        return trans.spin_spin(st, PAIR, terms='fc', mode=mode, bias=bias)

    with pytest.warns(RuntimeWarning, match='formal Laurent'):
        q = calc('finite_part', 0.)
    assert q['definition'] == 'hf_laurent_coefficient'
    assert q['diagnostics']['hf_rotation_defect'] < 1.e-10
    constant = q['K_spin_transverse'].item()
    residue = q['K_spin_residue'].item()
    assert constant > 6*calc('projected', 0.)['K_spin_transverse'].item()
    values = []
    for b in (4.e-5, 2.e-5, 1.e-5):
        a, d = [calc('biased', s*b)['K_spin_transverse'].item() for s in (1., -1.)]
        values.append(np.array([.5*(a+d), .5*b*(a-d)]))
    x, y, z = values
    extrap = (64*z-20*y+x)/45
    assert abs(extrap[0]-constant) < .005
    assert abs(extrap[1]-residue) < 2.e-7


def test_closed_shell_reconstruction():
    mol = gto.M(atom='H 0 .1 0; H .3 0 1.3', unit='bohr', basis='6-31g', verbose=0)
    st = mag.solve(scf.RHF(mol).run(conv_tol=1.e-13))
    q = trans.spin_spin(st, mode='projected', spin_axis=AXIS)
    old = mag.spin_spin(st, terms=('fc', 'sd'))
    assert q['definition'] == 'closed_shell'
    for t, k in old['K'].items():
        np.testing.assert_allclose(k, q['K'][t], rtol=0., atol=1.e-7)
    np.testing.assert_allclose(q['K_spin_longitudinal'], q['K_spin_transverse'],
                               rtol=0., atol=1.e-7)
    with pytest.raises(ValueError, match='magnetization'):
        trans.spin_spin(st, mode='constrained', bias=.04)


def test_covariance_isotopes_and_term_selection(monkeypatch):
    st = state('h3')
    q = trans.spin_spin(st, PAIR, mode='projected', spin_axis=AXIS)
    rev = trans.spin_spin(st, [(1, 0)], mode='projected', spin_axis=-np.array(AXIS),
                          g_factors={0: -q['g_factors'][0]})
    rot = np.linalg.qr(np.random.default_rng(9071).normal(size=(3, 3)))[0]
    xyz = st.mf.mol.atom_coords() @ rot+np.array([-.2, .1, .5])
    monkeypatch.setitem(CASES, 'moved', ([('H', x) for x in xyz], *CASES['h3'][1:]))
    new = mag.solve(reference('moved'))
    moved = trans.spin_spin(new, PAIR, mode='projected', spin_axis=AXIS @ rot)
    for t, k in q['K'].items():
        np.testing.assert_allclose(k[0], rev['K'][t][0].T, rtol=0., atol=1.e-8)
        np.testing.assert_allclose(q['J'][t][0], -rev['J'][t][0].T, rtol=0., atol=1.e-7)
        np.testing.assert_allclose(moved['K'][t], rot.T @ k @ rot, rtol=0., atol=1.e-7)
    for term in ('fc', 'sd'):
        p = trans.spin_spin(st, PAIR, mode='projected', spin_axis=AXIS, terms=term)
        assert set(p['K']) == {term, 'total'}
        np.testing.assert_allclose(p['K'][term], q['K'][term], rtol=0., atol=1.e-8)


def test_pole_and_input_guards():
    st = state('h3')
    for opts in (dict(bias=.01), dict(terms=()), dict(terms='pso'), dict(pole_tol=-1),
                 dict(pairs=[(0, 0)]), dict(spin_axis=None), dict(spin_axis=(0., 0., 0.)),
                 dict(g_factors={5: 2.}), dict(check_tol=True)):
        with pytest.raises(ValueError):
            trans.spin_spin(st, mode='projected', **opts)
    with pytest.raises(TypeError):
        trans.spin_spin(st.mf, mode='projected')
    with pytest.raises(ValueError, match='zero bias'):
        trans.spin_spin(st, mode='biased')
    with pytest.raises(MemoryError):
        trans.spin_spin(st, mode='projected', max_memory=.0001)
    with pytest.raises(ValueError, match='singular'):
        trans.spin_spin(state('triplet'), PAIR, mode='biased', bias=1.e-10)
    with pytest.raises(NotImplementedError, match='relaxed'):
        trans.spin_spin(state('h3', 'unrelaxed'), mode='finite_part')
    # A near-zero root at a truncated CC reference is not a certified
    # partner. Use the explicit tangent model, never threshold deflation.
    with pytest.raises(ValueError, match='singular spin-flip'):
        trans.spin_spin(state('lih'), mode='finite_part')
    q = trans.spin_spin(state('lih'), mode='projected')
    assert q['diagnostics']['cc_min_singular'] < 1.e-7
    assert q['diagnostics']['cc_constrained_min'] > .1
    with pytest.raises(NotImplementedError, match='frozen'):
        trans.spin_spin(mag.solve(reference('nh2'), frozen=1), mode='projected')


def test_double_flip_crossing_is_not_an_isolated_state():
    # A single spin flip cannot connect the M=1 target directly to
    # M=-1. The bias can still bring another triplet into degeneracy.
    st = state('triplet')
    d = Determinants(st.mf)
    choose = np.flatnonzero(d.ms == -1)
    gap = np.linalg.eigvalsh(d.h[np.ix_(choose, choose)])[1]
    with pytest.raises(ValueError, match='double_flip'):
        trans.spin_spin(st, PAIR, mode='biased', bias=-gap/2)


@pytest.mark.parametrize('name', ['triplet', 'h3', 'nh2'])
def test_gpu_response(name):
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no GPU')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('no GPU')
    for mode, b in [('projected', 0.), ('biased', .04), ('constrained', .04)]:
        kwargs = dict(pairs=PAIR, mode=mode, bias=b, spin_axis=AXIS)
        ref = trans.spin_spin(state(name), **kwargs)
        q = trans.spin_spin(state(name, device='gpu'), **kwargs)
        assert q['backend'] == 'gpu' and q['residual'] < 1.e-7
        for t, k in ref['K'].items():
            np.testing.assert_allclose(q['K'][t], k, rtol=0., atol=3.e-7)
        np.testing.assert_allclose(q['K_spin_transverse'], ref['K_spin_transverse'],
                                   rtol=0., atol=3.e-7)
