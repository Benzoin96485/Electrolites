"""Canonical response, denominator and metric derivatives of RI-CIS(D)."""
from copy import copy
from functools import partial
from unittest.mock import patch

import numpy as np
import pytest
from pyscf import gto, lib, scf
from pyscf.mp.dfmp2_native import SCSDFRMP2

from benchmarks.cis_d_grad import AUXBASIS, CASES, SCALES, check, energies
from benchmarks.td_window_grad import ATOMS, selection
from benchmarks.triplet_grad import _polish
from electrolites import cis_d, cis_d_grad as grad, td_window_grad
from electrolites._cisd_pair_response import differentiate


@pytest.fixture(scope='module')
def water():
    mol = gto.M(atom=ATOMS['water'], basis='6-31g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-12, conv_tol_grad=1.e-9)
    _polish(mf)
    return mf


@pytest.mark.parametrize('sign', [1, -1])
@pytest.mark.parametrize('channel', ['ctss', 'ctos', 'cuss', 'cuos', 'scs'])
def test_denominator_and_factor_adjoint(sign, channel):
    # Differentiate the original energy code with independently rotated
    # OO and VV Fock blocks. Include exactly degenerate eigenvalues.
    rng = np.random.default_rng(7291)
    no, nv, naux = 3, 5, 11
    n = no+nv

    def symmetric(*shape):
        x = rng.normal(size=shape)
        return (x+x.swapaxes(-2, -1))*.5

    f = symmetric(naux, n, n)*.17
    df = symmetric(*f.shape)
    b = rng.normal(size=(no, nv))
    db = rng.normal(size=b.shape)
    e = np.array([-2., -1., -1., .1, .3, .8, .8, 1.7])
    ho, hv = symmetric(no, no), symmetric(nv, nv)
    gap = e[None, no:]-e[:no, None]
    omega, dw = .7, .31
    scale = np.array(SCALES[channel])
    res = differentiate(f, gap, omega, b, sign, scale, scale[:2], 2, 1.e-9)

    def perturb(h):
        eo, o = np.linalg.eigh(np.diag(e[:no])+h*ho)
        ev, v = np.linalg.eigh(np.diag(e[no:])+h*hv)
        c = np.zeros((n, n))
        c[:no, :no], c[no:, no:] = o, v
        factors = c.T @ (f+h*df) @ c
        d = ev[None, :]-eo[:, None]
        t, _ = cis_d._pair_terms(factors, d, omega+h*dw, o.T @ (b+h*db) @ v,
                                  sign, np, 1, 1.e-9)
        ov = factors[:, :no, no:]
        g = np.einsum('Pia,Pjb->ijab', ov, ov)
        den = d[:, None, :, None]+d[None, :, None, :]
        mp = [np.sum(g*(g.swapaxes(-2, -1)-g)/den), -np.sum(g*g/den)]
        return scale @ np.r_[t[:3].sum(axis=0), t[3]] + scale[:2] @ mp

    h = 1.e-5
    fd = (perturb(-2*h)-8*perturb(-h)+8*perturb(h)-perturb(2*h))/(12*h)
    analytic = (np.sum(res.factors*df)+np.sum(res.singles*db)+np.sum(res.occupied*ho)
                + np.sum(res.virtual*hv)+res.shift*dw)
    assert perturb(0.) == pytest.approx(res.components @ scale + res.mp2 @ scale[:2], abs=5.e-12)
    assert analytic == pytest.approx(fd, rel=0., abs=2.e-8)


@pytest.mark.parametrize('case', CASES)
def test_reoptimized_energy(case):
    r = check(case, step=.00025)
    assert max(map(abs, r['energy_errors'])) < 1.e-10
    assert max(r['translation'], r['root_residual'], r['rotation_residual'],
               r['orbital_residual'], r['cis_residual'], r['ground_orbital_residual']) < 1.e-8
    for row in r['checks']:
        assert row['min_overlap'] > .999
        assert max(map(abs, row['errors'])) < 1.e-7, row


@pytest.mark.parametrize('singlet', [True, False])
@pytest.mark.parametrize('window', ['full', 'mask'])
def test_zero_scaling(water, window, singlet):
    td = water.TDA().set(nstates=3, singlet=singlet)
    roots = cis_d.solve_window(td, **({} if window == 'full' else selection(window)))
    r = grad.analyze(roots, 2, scaling=(0., 0., 0., 0.))
    ref = td_window_grad.analyze(roots, 2)
    assert r['mp2'] == r['correction'] == r['shift_derivative'] == 0.
    for k in ('energy', 'excitation', 'density', 'gradient'):
        np.testing.assert_allclose(r[k], ref[k], atol=1.e-9, rtol=0.)
    np.testing.assert_allclose(r['ground_gradient'], water.nuc_grad_method().kernel(), atol=1.e-9, rtol=0.)
    np.testing.assert_allclose(r['ground_density'], water.make_rdm1(), atol=1.e-10, rtol=0.)


@pytest.mark.parametrize('ncore,tag', [(0, 'full'), (1, 'scs')])
def test_ground_with_pyscf_and_frozen(water, ncore, tag):
    td = water.TDA().set(nstates=3)
    roots = (cis_d.solve_frozen(td, ncore, solver='dense') if ncore else
             copy(td).run(conv_tol=1.e-10, lindep=1.e-18, max_cycle=100))
    controls = cis_d.solve_window(td, occupied=range(ncore, 5))
    scale = SCALES[tag]
    r = grad.analyze(roots, 2, scaling=scale, auxbasis=AUXBASIS)
    w = grad.analyze(controls, 2, scaling=scale, auxbasis=AUXBASIS, block_size=1)
    for k in ('energy', 'density', 'dipole', 'gradient', 'ground_density', 'ground_gradient'):
        np.testing.assert_allclose(r[k], w[k], atol=1.e-9, rtol=0.)
    with SCSDFRMP2(water, ps=scale[1], pt=scale[0], auxbasis=AUXBASIS, frozen=ncore) as mp:
        mp.cphf_tol = 1.e-11
        assert r['mp2'] == pytest.approx(mp.kernel(), abs=1.e-10)
        # PySCF also stops its Krylov solver on the squared residual.
        # Resolve the last few digits in this independent MP2 control.
        with patch.object(lib, 'krylov', partial(lib.krylov, lindep=1.e-26)):
            ref = mp.make_rdm1_relaxed(ao_repr=True)
        np.testing.assert_allclose(r['ground_density'], ref, atol=2.e-8, rtol=0.)
    assert td.xy is None and td.frozen is None


def test_scaling_order_mask_and_phase(water):
    td = water.TDA().set(nstates=3, singlet=False)
    opts = selection('mask')
    roots = cis_d.solve_window(td, **opts)
    baseline = grad.analyze(roots, scaling=[0.]*4, auxbasis=AUXBASIS)
    scaled = grad.analyze(roots, scaling=SCALES['scs'], auxbasis=AUXBASIS)
    unit = [grad.analyze(roots, scaling=scale, auxbasis=AUXBASIS) for scale in np.eye(4)]
    for k in ('gradient', 'density', 'dipole', 'ground_gradient', 'ground_density',
              'excitation_gradient', 'excitation_dipole', 'energy'):
        total = sum(x*(r[k]-baseline[k]) for x, r in zip(SCALES['scs'], unit))
        np.testing.assert_allclose(total+baseline[k], scaled[k], atol=5.e-9, rtol=0.)
    assert unit[0]['shift_derivative'] == unit[1]['shift_derivative'] == 0.
    assert max(unit[2]['shift_derivative'], unit[3]['shift_derivative']) < 0.
    assert scaled['pair_count'] == 8 and scaled['cis_response_norm'] > 1.e-4
    assert scaled['min_abs_denominator'] > 0.
    other = cis_d.solve_window(td, occupied=opts['occupied'][::-1], virtual=opts['virtual'][::-1],
                               pair_mask=opts['pair_mask'][::-1, ::-1], solver='iterative')
    other.xy = [(-x, 0) for x, _ in other.xy]
    check = grad.analyze(other, scaling=SCALES['scs'], auxbasis=AUXBASIS, block_size=1)
    for k in ('gradient', 'energy', 'density', 'components', 'mp2_components', 'ground_gradient'):
        np.testing.assert_allclose(check[k], scaled[k], atol=1.e-9, rtol=0.)
    np.testing.assert_allclose(energies(roots, 0, SCALES['scs']),
                               [scaled['energy'], scaled['ground_energy'], scaled['excitation']],
                               atol=1.e-10, rtol=0.)
    assert abs(np.sum(scaled['difference']*water.get_ovlp())) < 1.e-10


def test_charged_dipole_and_one_pair(monkeypatch):
    m = gto.M(atom='He 0 0 0; H .12 -.06 .95', basis='sto-3g', charge=1, verbose=0)
    mf = scf.RHF(m).run(conv_tol=1.e-12)
    roots = cis_d.solve_window(mf.TDA().set(nstates=1))
    r = grad.analyze(roots)
    assert r['root_gap'] is None and r['cis_response_norm'] == 0.

    def forbid(*args, **kwargs):
        pytest.fail('unexpected nuclear derivative')

    monkeypatch.setattr(grad, '_nuclear', forbid)
    monkeypatch.setattr(grad.Fit, 'gradient', forbid)
    origin = np.array([.34, -.18, 1.3])
    mu = grad.dipole(roots, origin=origin, decompose=True)
    np.testing.assert_allclose(mu, r['dipole']-origin, atol=1.e-10, rtol=0.)


def test_guards_and_stale_orbitals(water):
    mf = copy(water)
    roots = cis_d.solve_window(mf.TDA().set(nstates=2), **selection('mask'))
    for kwargs in ({'state': 0}, {'block_size': 0}, {'scaling': [1, 1]}, {'tol': False},
                   {'gap_tol': np.inf}, {'min_gap': -1.}, {'gradient': 1}, {'decompose': None},
                   {'origin': [0., np.nan, 1.]}):
        with pytest.raises(ValueError):
            grad.analyze(roots, **kwargs)
    with pytest.raises(MemoryError):
        grad.analyze(roots, max_memory=1.e-9)
    with pytest.raises(ValueError, match='pole'):
        grad.analyze(roots, denom_tol=100.)
    with pytest.raises(NotImplementedError, match='degenerate CIS'):
        grad.analyze(roots, min_gap=10.)
    with pytest.raises(NotImplementedError, match='degenerate'):
        grad.analyze(roots, gap_tol=100.)
    with pytest.raises(NotImplementedError, match='Tamm-Dancoff'):
        grad.analyze(cis_d.solve_window(mf.TDHF()))
    roots.e[0] += 1.e-4
    with pytest.raises(RuntimeError, match='residual'):
        grad.analyze(roots)
    roots.e[0] -= 1.e-4
    roots.xy[0][0][0, 1] = 1.e-10
    with pytest.raises(ValueError, match='outside pair_mask'):
        grad.analyze(roots)
    roots.xy[0][0][0, 1] = 0.
    mf.mo_coeff = water.mo_coeff.copy()
    mf.mo_coeff[:, [11, 12]] = mf.mo_coeff[:, [12, 11]]
    with pytest.raises(ValueError, match='canonical Fock'):
        grad.analyze(roots)


def test_degenerate_subspaces():
    m = gto.M(atom='F 0 0 0; H 0 0 .95', basis='6-31g', verbose=0)
    mf = scf.RHF(m).run(conv_tol=1.e-12)
    _polish(mf)
    i, a = np.flatnonzero(abs(np.diff(mf.mo_energy)) < 1.e-9)[:2]
    td = mf.TDA().set(nstates=1)
    r = grad.analyze(cis_d.solve_window(td, occupied=[0]))
    assert r['rotation_residual'] < 1.e-8
    with pytest.raises(NotImplementedError, match='degenerate virtual'):
        grad.analyze(cis_d.solve_window(td, occupied=[0], virtual=[a]))
    # Neither degenerate donor contributes a single. Only one is present
    # in the double sums, so the orbital derivative still has no unique limit.
    with pytest.raises(NotImplementedError, match='degenerate occupied'):
        grad.analyze(cis_d.solve_window(td, occupied=[0, i], virtual=[5, 6],
                                       pair_mask=[[True, True], [False, False]]))


@pytest.mark.parametrize('case', ['mask-t2-scs', 'full-s1-full'])
def test_additive_components(case):
    check_parts = check(case, parts=True)
    assert check_parts['order'][3:] == ('rhf', 'mp2', 'cis', 'correction')
    assert max(map(abs, check_parts['energy_errors'])) < 1.e-10
    for row in check_parts['checks']:
        assert max(map(abs, row['errors'])) < 1.e-7
        a = np.array(row['analytic'])
        np.testing.assert_allclose([a[0], a[1], a[2]],
                                   [sum(a[3:]), sum(a[3:5]), sum(a[5:])], atol=1.e-10, rtol=0.)


def test_orca_gradient_and_dipole_controls():
    from benchmarks.cis_d_grad_orca import compare
    rows = list(compare(subset=('water/t2/full', 'h2co/t3/scs')))
    assert len(rows) == 4
    for row in rows:
        if row['name'].endswith('-tight'):
            assert max(row['excitation'], row['energy']) < 1.e-8
            assert max(row['gradient'], row['excitation_gradient']) < 1.e-7
            assert max(row['dipole'], row['excitation_dipole']) < 1.e-6
        elif row['name'] == 'h2co/t3/scs':
            # Preserve this control. The nonvariational correction amplifies
            # the different triplet stopping iterations at opposite fields.
            assert .001 < row['dipole'] < .0011
            assert .0001 < row['gradient'] < .00011


def test_orca_davidson_vectors():
    from benchmarks.cis_d_grad_vectors import compare
    loose, tight = compare(subset=('h2co/full/center', 'h2co/full-tight/center'))
    for row in (loose, tight):
        assert row['fock_error'] < 2.e-9
        assert row['squared_error'] < 5.1e-13
        assert np.max(abs(np.asarray(row['raw_error']))) < 1.e-10
    assert np.max(abs(np.asarray(loose['diagonalized_error']))) > 8.e-8
    assert np.max(abs(np.asarray(tight['diagonalized_error']))) < 5.e-9
    assert max(loose['residual']) > 9.e-6
    assert max(tight['residual']) < 3.e-7


def test_singular_fit_and_unsupported_reference():
    m = gto.M(atom='H 0 0 0; H 0 0 .76', basis='sto-3g', verbose=0)
    mf = scf.RHF(m).run(conv_tol=1.e-13)
    roots = cis_d.solve_window(mf.TDA().set(nstates=1))
    duplicate = {'H': [[0, [1., 1.]]]*3}
    with pytest.raises(NotImplementedError, match='full-rank'):
        grad.analyze(roots, auxbasis=duplicate)
    with pytest.raises(NotImplementedError, match='conventional RHF'):
        grad.analyze(mf.to_rks(xc='pbe0').TDA())
    with pytest.raises(NotImplementedError, match='conventional molecular'):
        grad.analyze(cis_d.solve_window(mf.density_fit().run().TDA().set(nstates=1)))
