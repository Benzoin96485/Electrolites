"""Static SCF reaction-field derivatives of the simplified excitation."""
from copy import copy

import numpy as np
import pytest
from pyscf import dft, gto, scf

from electrolites import stda, stda_grad, td_point_potential
from test_stda_grad import ATOM, VECTOR, _mf

OPTIONS = dict(solvent='orbitals', ethresh=14., mo_window=45., pthresh=5.e-4)


def _solved(spin, xc, method, dx=0., *, eps=34., gpu=False, surface='ISWIG'):
    mol = gto.M(atom=ATOM, charge=spin, spin=spin, basis='6-31g', verbose=0)
    mol.set_geom_(mol.atom_coords()+VECTOR*dx, unit='Bohr')
    if xc:
        mf = (dft.UKS if spin else dft.RKS)(mol, xc=xc)
        mf.grids.level = 1
        mf.small_rho_cutoff = 0.
    else:
        mf = (scf.UHF if spin else scf.RHF)(mol)
    if gpu:
        mf = mf.to_gpu()
    if method == 'point':
        mf = td_point_potential.attach(mf, eps=eps, lebedev_order=11, surface_discretization_method=surface)
    else:
        mf = mf.PCM()
        mf.with_solvent.set(method=method, eps=eps, lebedev_order=11, surface_discretization_method=surface)
    # The much smaller CPU displacement differences need tighter SCF
    # convergence. Independently check the GPU Fock residual below.
    mf.run(conv_tol=1.e-12 if gpu else 1.e-13, conv_tol_grad=5.e-8 if gpu else 1.e-10, max_cycle=120)
    assert mf.converged
    return mf


@pytest.mark.parametrize('spin,xc,method,tda,singlet', [
    (0, None, 'C-PCM', True, True),
    (0, 'pbe0', 'COSMO', False, False),
    (0, 'pbe0', 'point', False, True),
    (1, None, 'COSMO', True, True),
    (1, 'pbe0', 'C-PCM', False, True),
    (1, None, 'point', False, True),
])
def test_static_derivative(spin, xc, method, tda, singlet):
    opts = dict(**OPTIONS, tda=tda, singlet=singlet)
    h = .0003
    values = []
    for displacement in (0., -h, h):
        mf = _solved(spin, xc, method, displacement)
        if not displacement:
            result = stda_grad.analyze(mf, **opts)
        row = stda.analyze(mf, nroots=1, multipoles=False, **opts)
        np.testing.assert_array_equal(row['configurations'], result['configurations'])
        np.testing.assert_array_equal(row['primary'], result['primary'])
        values.append([mf.e_tot, row['energy'][0]])
    assert result['solvent']['mode'] == 'orbitals'
    assert result['solvent']['linear_response'] is False
    assert result['surface_workspace_mb'] > 0.
    np.testing.assert_allclose(result['gradient'].sum(axis=0), 0., atol=1.e-10)
    terms = result['surface']
    assert terms['point_potential'] == (method == 'point')
    assert terms['surface_method'] == 'ISWIG'
    np.testing.assert_array_equal(terms['transition_gradient'], 0.)
    for k, j in (('ground', 'difference'), ('potential', 'matrix')):
        np.testing.assert_allclose(terms[k+'_gradient']+terms[j+'_gradient'], terms['gradient'],
                                   atol=1.e-11, rtol=0)
    fd = (np.array(values[2])-values[1])/(2*h)
    analytic = [np.sum(VECTOR*result[k]) for k in ('ground_gradient', 'excitation_gradient')]
    np.testing.assert_allclose(analytic, fd, rtol=0, atol=6.e-7)


def test_explicit_moving_surface_and_scaling():
    from pyscf.solvent.pcm import PCM

    # COSMO at epsilon=34 has the same factor as C-PCM at epsilon=23.
    mf = _solved(0, None, 'COSMO', surface='SWIG')
    equivalent = _solved(0, None, 'C-PCM', surface='SWIG', eps=23.)
    result = stda_grad.analyze(mf, **OPTIONS)
    terms = result['surface']
    assert terms['factor'] == pytest.approx(22/23)
    np.testing.assert_allclose(stda_grad.kernel(equivalent, **OPTIONS), result['gradient'],
                               atol=2.e-8, rtol=0)
    # The ground surface energy is quadratic in density at fixed geometry.
    # A symmetric difference in the relaxed density therefore isolates its
    # cross term exactly. Rebuild the PCM at each geometry at fixed AO D.
    d, r = mf.make_rdm1(), result['difference']
    h = .0001

    def evaluate(dx):
        mol = mf.mol.set_geom_(mf.mol.atom_coords()+dx*VECTOR, unit='Bohr', inplace=False)
        pcm = PCM(mol).set(method='COSMO', eps=34., lebedev_order=11, surface_discretization_method='SWIG')
        a, b, c = (pcm.kernel(dm)[0] for dm in (d, d+r, d-r))
        return np.array([a, .5*(b-c)])

    fd = (evaluate(h)-evaluate(-h))/(2*h)
    analytic = [np.sum(VECTOR*terms[k]) for k in ('ground_gradient', 'difference_gradient')]
    np.testing.assert_allclose(analytic, fd, atol=1.e-8, rtol=0)


def test_controls():
    mf = _solved(0, None, 'COSMO', eps=1.)
    out = stda_grad.analyze(mf, **OPTIONS)
    vac = {k: v for k, v in OPTIONS.items() if k != 'solvent'}
    np.testing.assert_allclose(out['gradient'], stda_grad.kernel(_mf(), **vac), rtol=0, atol=2.e-8)
    np.testing.assert_array_equal(out['surface']['gradient'], 0.)
    with pytest.raises(NotImplementedError, match='orbitals'):
        stda_grad.kernel(mf)
    with pytest.raises(ValueError, match='solvated'):
        stda_grad.kernel(_mf(), **OPTIONS)
    with pytest.raises(MemoryError, match='surface'):
        stda_grad.kernel(mf, max_memory=1., **OPTIONS)
    stale = copy(mf)
    stale.with_solvent = copy(mf.with_solvent)
    stale.with_solvent.eps = 78.
    with pytest.raises(ValueError, match='dielectric'):
        stda_grad.kernel(stale, **OPTIONS)
    stale.with_solvent.frozen = True
    with pytest.raises(ValueError, match='frozen'):
        stda_grad.kernel(stale, **OPTIONS)


@pytest.mark.parametrize('spin,xc,method,surface', [
    (0, None, 'C-PCM', 'ISWIG'),
    (1, None, 'C-PCM', 'SWIG'),
    (1, 'pbe0', 'COSMO', 'ISWIG'),
    (0, None, 'point', 'ISWIG'),
])
def test_surface_gpu(spin, xc, method, surface):
    cp = pytest.importorskip('cupy')
    try:
        cp.zeros(1)
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('GPU required')
    a, b = [stda_grad.analyze(_solved(spin, xc, method, gpu=gpu, surface=surface), tda=False, **OPTIONS)
            for gpu in (False, True)]
    assert b['backend'] == 'gpu'
    assert b['scf_residual'] < 1.e-7
    np.testing.assert_array_equal(a['configurations'], b['configurations'])
    for k in ('gradient', 'ground_gradient', 'excitation_gradient'):
        np.testing.assert_allclose(a[k], b[k], atol=2.e-7, rtol=0)
    for k in ('gradient', 'difference_gradient', 'transition_gradient'):
        np.testing.assert_allclose(a['surface'][k], b['surface'][k], atol=2.e-7, rtol=0)


def test_archived_water_controls():
    import json
    from benchmarks import stda_grad_orca as bench

    with np.load(bench.DATA) as archive:
        cases = json.loads(str(archive['metadata']))['cases']
        for name, state, scaling, count in (('h2s-sTDDFT-water', 3, 'CPCM', 226),
                                             ('strong-ph2-sTDA-cpcmc', 1, 'COSMO', 236)):
            model = cases[name+'_0']['cavity']
            assert (model['scaling'], model['eps'], model['points']) == (scaling, 80.151, count)
            row = bench.compare(name, state, archive, cases)
            assert row['stable']
            if scaling == 'CPCM':
                assert row['center_y_norm'] > .02
            assert abs(row['excitation']-row['printed'][0]) < 1.e-4
            expected = (4*row['replay'][1]-row['replay'][0])/3
            ground = (4*row['scf'][1]-row['scf'][0])/3
            assert abs(row['excitation']-expected) < 2.e-6
            assert abs(row['total']-expected-ground) < 4.e-6
