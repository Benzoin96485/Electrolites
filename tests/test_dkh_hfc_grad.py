"""Stationary DKH hyperfine response and analytic nuclear displacements."""
import numpy as np
import pytest
from pyscf import gto, scf

from benchmarks import dkh_hfc_grad as bench, dkh_hfc_field as field
from electrolites import dkh_hfc as hf, efg_hfc
from electrolites.scalar_rel import scalar_relativistic


@pytest.mark.parametrize('label', ['hf1', 'hf21', 'hf2', 'lda', 'pbe', 'pbe0', 'cam', 'fixed',
                                   'cpcm', 'cpcm-sw', 'cpcm-cam', 'point', 'point-sw',
                                   'one-electron'])
def test_displaced_scf(label):
    row = bench.check(**bench.CASES[label], steps=(1,))
    assert row['points'] == 4
    assert row['spin_crosscheck'] < 1.e-6
    assert row['residual'] < 1.e-8
    assert row['1']['A_orb'] < 1.e-6
    assert row['1']['A_mixed'] < 1.e-6
    assert row['1']['A_model'] < 3.e-6


def test_cartesian_axes_and_rotations():
    mf = field.solve('dkh2', 'hf', 2)
    opts = dict(atoms=[1, 0], g_factors={'C': -2., 1: 1.5}, magnetization=3.1, conv_tol=1.e-12)
    values = hf.analyze(mf, **opts)
    deriv = hf.gradients(mf, **opts)
    assert deriv['atoms'] == [1, 0]
    assert deriv['dA_model'].shape == (2, 3, 3, 3, 3)
    assert deriv['dA_iso'].shape == (2, 3, 3)
    assert deriv['backend'] == 'cpu' and not deriv['grid_response']
    np.testing.assert_array_equal(deriv['g_N'], [1.5, -2.])
    np.testing.assert_array_equal(deriv['magnetization_zeta'], [3.1, 3.1])
    np.testing.assert_allclose(deriv['dA_iso'], np.trace(deriv['dA_model'], axis1=-2, axis2=-1)/3)
    spin = efg_hfc.hfc_grad(mf, [1, 0], g_factors=opts['g_factors'], magnetization=3.1, tol=1.e-12)
    np.testing.assert_allclose(deriv['dA_spin'], [s['dA'] for s in spin], atol=5.e-8, rtol=0.)
    generator = np.array([[0., -.7, .2], [.7, 0., -.4], [-.2, .4, 0.]])
    velocity = mf.mol.atom_coords() @ generator.T
    # Include dependent directions and a change of units.
    modes = np.array([velocity, -.2*velocity, bench.sc.ref.DIRECTION, velocity*0.])
    projected = hf.gradients(mf, directions=modes, **opts)
    for key in bench.KEYS:
        grad = deriv['d'+key]
        np.testing.assert_allclose(grad.sum(axis=1), 0., atol=2.e-8)
        expected = generator @ values[key]-values[key] @ generator
        contracted = np.einsum('dax,saxij->sdij', modes, grad)
        np.testing.assert_allclose(contracted[:, 0], expected, atol=2.e-7, rtol=0.)
        np.testing.assert_allclose(projected['d'+key], contracted, atol=5.e-8, rtol=0.)


def test_zero_modes_and_single_atom():
    x = hf.gradients(bench.solve(), atoms=[2], directions=np.zeros((3, 3)))
    assert x['dA_model'].shape == (1, 1, 3, 3)
    assert not x['dA_model'].any()
    h = gto.M(atom='H 0 0 0', spin=1, basis='sto-3g', verbose=0)
    mf = scalar_relativistic(scf.UHF(h), 'dkh2').run()
    assert not hf.gradients(mf)['dA_model'].any()


def test_order_and_safety():
    mf = bench.solve()
    v = bench.sc.ref.DIRECTION
    c, e = mf.mo_coeff.copy(), mf.mo_energy.copy()
    for order in (1, 2):
        g = hf.gradients(mf, [0], directions=v, picture_change=order)
        assert g['picture_change'] == order and g['method'] == 'dkh2'
        assert g['dA_mixed'].any() == (order == 2)
        assert g['response_residual'] < 1.e-8
    np.testing.assert_array_equal(c, mf.mo_coeff)
    np.testing.assert_array_equal(e, mf.mo_energy)
    for opts in (dict(atoms=[]), dict(atoms=[True]), dict(grid_response=1),
                 dict(directions=[1, 2]), dict(directions=v*np.nan), dict(picture_change=0),
                 dict(directions=np.empty((0, 3, 3))), dict(g_factors={1: np.inf})):
        with pytest.raises(ValueError):
            hf.gradients(mf, **opts)
    mf.converged = False
    with pytest.raises(ValueError, match='converge'):
        hf.gradients(mf)


def test_solvated_reciprocity_and_cache():
    mf = bench.solve(solvent='gaussian')
    pcm = mf.with_solvent
    initial = pcm.surface, pcm._intermediates, pcm.equilibrium_solvation
    a = hf.analyze(mf, response='soc', conv_tol=1.e-12)
    b = hf.analyze(mf, response='nucorb', conv_tol=1.e-12)
    g = hf.gradients(mf, [0], directions=bench.sc.ref.DIRECTION)
    assert a['solvent'] == b['solvent'] == g['solvent']
    np.testing.assert_allclose(a['A_orb'], b['A_orb'], atol=1.e-8, rtol=0.)
    assert pcm.surface is initial[0] and pcm._intermediates is initial[1]
    assert pcm.equilibrium_solvation == initial[2]
    pcm.frozen = True
    with pytest.raises(ValueError, match='frozen'):
        hf.gradients(mf)
    pcm.frozen = False
    pcm.eps = 5.
    with pytest.raises(ValueError):
        hf.analyze(mf)
    pcm.method = 'IEF-PCM'
    with pytest.raises(ValueError, match='PCM'):
        hf.gradients(mf)
    pcm.method = 'unknown'
    with pytest.raises(NotImplementedError, match='PCM'):
        hf.gradients(mf)
