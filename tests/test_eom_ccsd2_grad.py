"""Spin-adapted Jacobian and scalar RHF EOM-CCSD(2) response controls."""
from dataclasses import replace
import json
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import ao2mo, df, scf

from benchmarks import eom_ccsd2_grad as bench
from benchmarks import eom_ccsd2_grad_orca as orca
from benchmarks.eom_ccsd2_h4 import AUX, explicit_h4, hydrogen, reference
from benchmarks.eom_degenerate import geometry
from electrolites import _eom_ccsd2_response as response
from electrolites import eom_ccsd2_grad as grad


@pytest.mark.parametrize('fitted', [False, True])
def test_all_jacobian_columns(fitted):
    mf = hydrogen()
    t, _, matrices, _, shifted = explicit_h4(mf, fitted)
    ref, eris = reference(mf, fitted)
    o, v = ref.t1.shape
    blocks = (eris.ovov, eris.ovoo, eris.get_ovvv(), eris.oooo, eris.oovv)
    blocks = tuple(map(np.asarray, blocks))
    c = mf.mo_coeff[:, o:]
    integrals = df.DF(mf.mol, auxbasis=AUX).ao2mo if fitted else ao2mo.incore.full
    ladder = (integrals(c, compact=False) if fitted else integrals(mf._eri, c, compact=False))
    ladder = ladder.reshape((v,)*4)
    for sector, jac in matrices.items():
        h = np.empty_like(jac)
        for j, right in enumerate(np.eye(len(jac))):
            r1, r2 = response._unpack(right, sector, o, v, np)
            a, b = response._sigma(sector, t, eris.fock[:o, :o], eris.fock[o:, o:],
                                   *blocks, r1, r2)
            a, b = a.v, b.v
            if sector != 'IP':
                b += np.einsum('aebf,...ef->...ab', ladder, r2)
            for i, left in enumerate(np.eye(len(jac))):
                l1, l2 = response._unpack(left, sector, o, v, np, dual=True)
                h[i, j] = np.sum(l1*a) + np.sum(l2*b)
        assert_allclose(h, jac, atol=1.e-9, rtol=0.)
        assert np.max(abs(h-shifted[sector])) > .005


@pytest.mark.parametrize('fitted', [False, True])
def test_fock_space_energy_differences(fitted):
    bench.h4(fitted)


@pytest.mark.parametrize('fitted,frozen,df_scf', [(False, [1, 6], False), (True, [0, 5], True),
                                                 (False, 1, True), (True, 1, False)])
def test_frozen_projectors_and_independent_fits(fitted, frozen, df_scf):
    bench.h2o(fitted, frozen, df_scf, kinds=('coordinate',))


@pytest.mark.parametrize('sector,charge', [('EE', 0), ('IP', 1), ('EA', -1)])
def test_density_and_dipole(sector, charge):
    mf = hydrogen()
    saved = mf.mo_coeff.copy()
    x = np.array([1.2, -.7, .3])
    with (patch('pyscf.cc.ccsd.CCSD.kernel', side_effect=AssertionError),
          patch('pyscf.cc.ccsd.CCSD.solve_lambda', side_effect=AssertionError),
          patch('pyscf.scf.hf.SCF.kernel', side_effect=AssertionError)):
        a = grad.kernel(mf, sector, 1, backend='cpu')
        b = grad.kernel(mf, sector, 1, origin=x, gradient=False, backend='cpu')
    assert_allclose(mf.mo_coeff, saved, atol=0., rtol=0.)
    assert a.indices == (1,) and a.gap > 1.e-3 and a.conditioning < 2.
    assert a.root_residual < 1.e-10 and a.z_residual < 1.e-9
    assert a.orbital_residual < 1.e-8 and a.density_error < 1.e-8
    assert b.gradient is b.reference_gradient is b.relative_gradient is None
    assert_allclose(a.dm1, b.dm1, atol=1.e-10, rtol=0.)
    assert_allclose(a.dm1, a.dm1.T, atol=1.e-13, rtol=0.)
    assert_allclose(np.sum(a.difference_dm1*mf.get_ovlp()), -charge, atol=1.e-9)
    assert_allclose(b.dipole, a.dipole-charge*x, atol=1.e-10, rtol=0.)
    assert_allclose(a.reference_dipole, b.reference_dipole, atol=1.e-10)
    assert_allclose(a.relative_gradient.sum(axis=0), 0., atol=1.e-10)
    assert_allclose(a.ndo().occupations.sum(), -charge, atol=1.e-9)
    assert_allclose(a.analyze()['mulliken']['charges'].sum(), charge, atol=1.e-9)


@pytest.mark.parametrize('sector', ['EE', 'IP', 'EA'])
def test_isolated_group(sector):
    mf = scf.RHF(geometry('nh3')).run(conv_tol=1.e-13, conv_tol_grad=1.e-10)
    opts = dict(backend='cpu', frozen=1)
    with pytest.raises(ValueError, match='centroid'):
        grad.kernel(mf, sector, 1, **opts)
    with pytest.raises(ValueError, match='frozen projector'):
        grad.kernel(mf, sector, 1, backend='cpu', frozen=[2])
    a = grad.kernel(mf, sector, 1, group_degenerate=True, **opts)
    b = grad.kernel(mf, sector, 2, group_degenerate=True, **opts)
    assert a.indices == b.indices == (1, 2)
    assert_allclose(a.gradient, b.gradient, atol=1.e-10)
    assert_allclose(a.dipole[:2], 0., atol=1.e-8)
    assert_allclose(a.gradient[0, :2], 0., atol=1.e-8)


def test_reject_bad_spectra():
    with pytest.raises(RuntimeError, match='non-real'):
        grad._dense(np.array([[0., 1.], [-1., 0.]]), 1, 1.e-7)
    with pytest.raises(RuntimeError, match='singular'):
        grad._dense(np.array([[0., 1.], [0., 0.]]), 1, 1.e-7)
    a = grad._dense(np.diag([.25, .25+8.e-8, .25+1.6e-7]), 3, 1.e-7)
    with pytest.raises(ValueError, match='unresolved cluster'):
        grad._select(lambda *args: a, 3, 0, True, 1.e-7)
    a = grad._dense(np.diag([.25, .75]), 2, 1.e-7)
    for changes in (dict(left_residual=np.full(2, 1.e-6)),
                    dict(right_residual=np.full(2, np.nan)),
                    dict(converged=np.array([False, True])), dict(left=2*a.left)):
        with pytest.raises(RuntimeError):
            grad._select(lambda *args: replace(a, **changes), 2, 0, False, 1.e-7)


def test_input_boundary():
    mf = hydrogen()
    for kw in (dict(index=True), dict(index=999), dict(frozen=True), dict(frozen=[0, 0]),
               dict(frozen=2), dict(frozen=[2, 3]), dict(auxbasis=AUX), dict(sector='SF'),
               dict(backend='auto'), dict(degeneracy_tol=0.), dict(z_tol=np.nan),
               dict(origin=[1., np.nan, 0.]), dict(max_cycle=0), dict(group_degenerate=1)):
        with pytest.raises(ValueError):
            grad.kernel(mf, **kw)
    with pytest.raises(NotImplementedError, match='RHF'):
        grad.kernel(mf.to_uhf(), backend='cpu')
    with patch.object(mf, 'get_hcore', return_value=mf.get_hcore()+np.eye(mf.mol.nao)):
        with pytest.raises(NotImplementedError, match='standard molecular'):
            grad.kernel(mf, backend='cpu')
    with patch.object(mf, 'mo_energy', mf.mo_energy+.01):
        with pytest.raises(ValueError, match='canonical'):
            grad.kernel(mf, backend='cpu')
    with patch.object(mf, 'converged', False):
        with pytest.raises(RuntimeError, match='converge RHF'):
            grad.kernel(mf, backend='cpu')
    with patch.object(grad, '_DENSE_LIMIT', 3):
        with pytest.raises(NotImplementedError, match='iterative solver'):
            grad.kernel(mf, backend='cpu')


def test_water_orca_convergence_controls():
    profiles = json.loads(orca.DATA.read_text())
    assert profiles['dtol'] == profiles['tight']
    assert profiles['opt'][0] == profiles['tight'][3]
    for mode in orca.MODES:
        for row in profiles[mode]:
            for sector in orca.SECTORS:
                requested = 6 if mode in ('n6', 'both') else 3
                expected = min(requested, 5) if sector == 'IP' else requested
                data = row[sector]
                assert data['nroots'] == len(data['rhs']) == expected
                assert abs(data['energy']-row['mp2']-data['rhs'][0]) < 5.01e-7
    for s in orca.SECTORS:
        _, d = orca.differences(profiles['both'], s)
        assert abs(d[0, 0]-d[1, 0]) < 1.e-8
