"""Spin-orbit and nucleus-orbit hyperfine terms on the scalar DKH reference."""
import numpy as np
import pytest
from pyscf import dft, gto, scf
from pyscf.data import nist

from benchmarks import dkh_hfc as rkb, dkh_hfc_field as field
from electrolites import dkh_hfc as hf, efg_hfc, epr_response, magnetic_pc
from electrolites.scalar_rel import ScalarHelper, scalar_relativistic


@pytest.mark.parametrize('order', [1, 2])
@pytest.mark.parametrize('width,moment', [(0., 0.), (3.17, 3.17), (3.17, 1.9)])
def test_generalized_negative_states(order, width, moment):
    r = rkb.check(order, width, moment)
    assert max(r[k] for k in ('core', 'soc', 'noc', 'mixed', 'b5_half')) < 3.e-12
    assert abs(r['curvature_error']) < 6.e-10
    if order == 2:
        assert r['mixed_norm'] > 1.e-3
        assert r['b5_as_printed'] > 1.e-5
    else:
        assert r['mixed_norm'] < 1.e-12


@pytest.mark.parametrize('method', ['dkh1', 'dkh2'])
@pytest.mark.parametrize('magnetization', ['point', 'charge', 4.2])
def test_operators(method, magnetization):
    helper = ScalarHelper(rkb.molecule(3.17), method, light_speed=7.)
    data = hf.operators(helper, 0, magnetization=magnetization)
    spin, noc = magnetic_pc.magnetic_operators(helper, 0, magnetization=magnetization)
    np.testing.assert_allclose(data['spin'], spin, atol=1.e-13)
    np.testing.assert_allclose(data['noc'], noc, atol=1.e-13)
    for name in ('spin', 'mixed', 'soc', 'noc'):
        a = data[name]
        np.testing.assert_allclose(a, a.swapaxes(-1, -2).conj(), atol=2.e-13)
        assert np.iscomplexobj(a) == (name in ('soc', 'noc'))
        if np.iscomplexobj(a):
            assert abs(a.real).max() == 0
    if method == 'dkh1':
        assert not data['mixed'].any()
    zeta = dict(charge=3.17, point=0.).get(magnetization, magnetization)
    assert data['magnetization_zeta'] == zeta


@pytest.mark.parametrize('xc,spin', [('hf', 1), ('pbe0', 2)])
def test_complex_finite_fields(xc, spin):
    probe = field.check('dkh2', xc, spin, basis='sto-3g')
    assert probe['reciprocity'] < 3.e-7
    for k in ('soc', 'nucorb'):
        assert probe[k][2] < 2.e-6


def _nh2(method='dkh2', c=None, atom=field.NH2):
    mol = gto.M(atom=atom, spin=1, basis='6-31g', verbose=0)
    return scalar_relativistic(scf.UHF(mol), method, light_speed=c).run(
        conv_tol=1.e-13, conv_tol_grad=1.e-9)


@pytest.mark.parametrize('method', ['dkh1', 'dkh2'])
def test_breit_pauli_limit(method):
    # In the c -> infinity limit the spin-orbit operator scales as c^-2.
    # Keep the reporting magnetons fixed, then compare the response to
    # the 1e Breit-Pauli result evaluated on exactly the same orbitals.
    c = 1.e6
    mf = _nh2(method, c)
    h = hf.operators(mf.with_x2c, 0)
    target = mf.mol.intor_asymmetric('int1e_pnucxp', 3)
    np.testing.assert_allclose(h['soc'].imag*(2*c**2), target, rtol=3.e-8, atol=2.e-9)
    r = hf.analyze(mf, conv_tol=1.e-13)
    bp = epr_response.hyperfine_soc(mf, soc='1e', conv_tol=1.e-12)
    np.testing.assert_allclose(r['A_orb']*(c*nist.ALPHA)**2, bp.A, rtol=2.e-6, atol=2.e-6)


def test_moment_isotope_spin_and_order():
    mf = field.solve('dkh2', 'hf', 2)
    opts = dict(atoms=[1, 0], magnetization=2.6, g_factors={1: .75, 'C': -2.})
    a = hf.analyze(mf, **opts)
    b = hf.analyze(mf, response='nucorb', **opts)
    np.testing.assert_allclose(a['A_orb'], b['A_orb'], atol=1.e-6, rtol=0.)
    np.testing.assert_allclose(a['g_N'], [.75, -2.])
    np.testing.assert_allclose(a['magnetization_zeta'], 2.6)
    spin = efg_hfc.hfc(mf, **opts)
    np.testing.assert_allclose(a['A_spin'], [x['A'] for x in spin], atol=2.e-10)
    np.testing.assert_allclose(a['A_model'], a['A_spin']+a['A_mixed']+a['A_orb'])
    np.testing.assert_allclose(a['A_iso'], np.trace(a['A_model'], axis1=1, axis2=2)/3)
    other = hf.analyze(mf, [0, 1], g_factors={0: 1., 1: -.375}, magnetization=2.6)
    for key in ('A_spin', 'A_orb', 'A_mixed'):
        np.testing.assert_allclose(other[key][::-1], -.5*a[key], atol=1.e-8)


def test_proper_rotation_and_translation():
    mf = _nh2()
    rotation = np.array([[-10, 2, 11], [10, -5, 10], [5, 14, 2]])/15.
    xyz = mf.mol.atom_coords(unit='Angstrom') @ rotation.T + [.2, -.6, .5]
    rotated = _nh2(atom=list(zip(['N', 'H', 'H'], xyz)))
    a, b = [hf.analyze(m, conv_tol=1.e-12) for m in (mf, rotated)]
    for key in ('A_spin', 'A_mixed', 'A_orb', 'A_model'):
        np.testing.assert_allclose(rotation @ a[key] @ rotation.T, b[key], atol=1.e-5, rtol=0.)


def test_picture_change_at_fixed_scalar_order():
    mf = _nh2()
    coeff = mf.mo_coeff.copy()
    a = hf.analyze(mf, [0], picture_change=1)
    b = hf.analyze(mf, [0])
    assert a['method'] == b['method'] == 'dkh2'
    assert a['picture_change'] == 1 and b['picture_change'] == 2
    assert not a['A_mixed'].any()
    assert np.max(abs(b['A_mixed'])) > 1.e-4
    assert np.max(abs(a['A_orb']-b['A_orb'])) > 1.e-5
    op = hf.operators(mf.with_x2c, 0, picture_change=1)
    spin, noc = magnetic_pc.magnetic_operators(mf.with_x2c, 0, picture_change=1)
    np.testing.assert_allclose(op['spin'], spin, atol=1.e-12)
    np.testing.assert_allclose(op['noc'], noc, atol=1.e-12)
    np.testing.assert_array_equal(mf.mo_coeff, coeff)


def test_one_s_function_and_degenerate_reference():
    mol = gto.M(atom='H 0 0 0', spin=1, basis={'H': [[0, [1., 1.]]]}, verbose=0)
    mf = scalar_relativistic(scf.UHF(mol), 'dkh2').run()
    for path in ('soc', 'nucorb'):
        result = hf.analyze(mf, response=path)
        assert result['response_residual'] == 0.
        assert not result['A_orb'].any()
        assert result['A_iso'][0] > 0.
    # Identical radial s functions on separate, distant sites give a
    # zero gap with zero SOC source. A zero RHS cannot resolve degeneracy.
    mol = gto.M(atom='H 0 0 0; H 0 0 200', spin=1, charge=1, unit='Bohr',
                basis={'H': [[0, [1., 1.]]]}, verbose=0)
    mf = scalar_relativistic(scf.UHF(mol), 'dkh2').run()
    with pytest.raises(ValueError, match='gaps'):
        hf.analyze(mf)


def test_guard_rails():
    mf = _nh2()
    for opts in (dict(atoms=[]), dict(atoms=[-1]), dict(atoms=[False]), dict(atoms=[1.5]),
                 dict(magnetization=0), dict(conv_tol=0.), dict(response='mix'), dict(max_cycle=0),
                 dict(g_factors={'N': np.nan}), dict(picture_change=0), dict(picture_change=3)):
        with pytest.raises(ValueError):
            hf.analyze(mf, **opts)
    for method in ('x2c', 'zora', 'nr'):
        with pytest.raises(NotImplementedError, match='DKH'):
            hf.operators(ScalarHelper(mf.mol, method), 0)
    with pytest.raises(NotImplementedError, match='one-centre'):
        hf.operators(ScalarHelper(mf.mol, one_centre=True), 0)
    # Attaching a fit after SCF leaves orbitals for the direct Hamiltonian.
    with pytest.raises(ValueError, match='orbitals disagree|converge'):
        hf.analyze(mf.density_fit(auxbasis='sto-3g'))
    with pytest.raises(NotImplementedError, match='open-shell'):
        hf.analyze(scalar_relativistic(scf.ROHF(mf.mol)))
    with pytest.raises(ValueError, match='converge'):
        hf.analyze(scalar_relativistic(dft.UKS(mf.mol, xc='pbe')))
    with pytest.raises(ValueError, match='missing scalar solution'):
        hf.analyze(scalar_relativistic(mf.undo_x2c()))
    mf.with_x2c.light_speed = 127.
    with pytest.raises(ValueError, match='settings changed'):
        hf.analyze(mf)
    mf.with_x2c.reset()
    mf.get_hcore()
    with pytest.raises(ValueError, match='settings or nuclei changed'):
        hf.analyze(mf)
