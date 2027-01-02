"""Biorthogonal optical strengths in independent spin and orbital bases."""
from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import scf

from benchmarks.adc_ops import peroxide, real_space
from electrolites import adc_ops, ecd, eom_ops, ops


def model(unrestricted=False):
    mol = peroxide(int(unrestricted))
    mf = (scf.UHF if unrestricted else scf.RHF)(mol).run(conv_tol=1.e-11)
    assert mf.converged
    coeff = mf.mo_coeff
    masks = np.arange(mol.nao) != 0
    if unrestricted:
        masks = masks, np.arange(mol.nao) > 1
    mc = SimpleNamespace(mol=mol, mo_coeff=coeff, converged=True, t1=None,
                         get_frozen_mask=lambda: masks)
    e = np.array([.00073, .33, 19.5])
    rng = np.random.default_rng(933)
    props = dict(e=e)
    ao = []
    for key in ('dm_0k', 'dm_k0'):
        blocks = []
        total = 0.
        for c, mask in (zip(coeff, masks) if unrestricted else [(coeff, masks)]*2):
            u = c[:, mask]
            n = u.shape[1]
            d = .01*rng.standard_normal((3, n, n))
            d -= d.trace(axis1=1, axis2=2)[:, None, None]*np.eye(n)/n
            blocks.append(d)
            total = total + u @ d @ u.T
        props[key] = tuple(blocks)
        ao.append(total)
    return mc, props, ao


def _one(mol, e, dm, point):
    return adc_ops._optical(mol, e, point, np, dm.swapaxes(1, 2), True, True, 26, None)


@pytest.mark.parametrize('unrestricted', [False, True])
def test_transition_operators(unrestricted):
    mc, p, (a, b) = model(unrestricted)
    origin = np.array([1., .3, -2.])
    s = eom_ops.analyze(mc, p, semiclassical=True, angular_points=26, origin=origin)
    e, mol = p['e'], mc.mol
    assert 'adjusted_origin' not in s
    # Polarization of every quadratic form, including interference terms.
    plus, minus = [_one(mol, e, a+sign*b.swapaxes(1, 2), origin) for sign in (1, -1)]
    for key in plus:
        if key.startswith(('f_', 'R_', 'df_')) and 'adjusted' not in key:
            assert_allclose(s[key], (plus[key]-minus[key])/4, atol=3.e-10, rtol=2.e-10, err_msg=key)
    for key, direction in [('0k', a), ('k0', b)]:
        direct = _one(mol, e, direction, origin)
        for label in ('dipole', 'velocity', 'angular_momentum', 'quadrupole_length', 'quadrupole_velocity'):
            assert_allclose(s[label+'_'+key], direct[label], atol=5.e-13)
    assert abs(s['R_semiclassical'][0]-s['R_velocity'][0]) < 1.e-8
    assert_allclose(s['f_velocity_tensor'].trace(axis1=1, axis2=2)/3, s['f_velocity'])
    for gauge in ('length', 'velocity', 'semiclassical'):
        assert np.isfinite(ecd.spectrum(s, e, gauge=gauge)).all()
    for model_name in ('dipole', 'combined', 'second', 'semiclassical'):
        assert np.isfinite(ops.spectrum(s, e, model=model_name)).all()


def test_independent_current():
    mc, p, (a, b) = model()
    s = eom_ops.analyze(mc, p, semiclassical=True)
    for i in (1, 2):
        currents = [real_space(mc.mol, p['e'][i], a[i]+sign*b[i].T, s['origin']) for sign in (1, -1)]
        for key in ('f_semiclassical', 'df_semiclassical', 'R_semiclassical', 'R_velocity', 'f_velocity'):
            assert_allclose(s[key][i], (currents[0][key]-currents[1][key])/4, atol=2.e-9, rtol=0.)


def test_scale_origin_and_dark_partner():
    mc, p, (a, b) = model()
    opts = dict(semiclassical=True, angular_points=26)
    e = p['e']
    base = eom_ops.from_ao(mc.mol, e, a, b, **opts)
    scale = np.array([-1.e6, 1.e-6, -4.])[:, None, None]
    changed = eom_ops.from_ao(mc.mol, e, a*scale, b/scale, **opts)
    for key in base:
        if key.startswith(('f_', 'df_', 'R_')):
            assert_allclose(base[key], changed[key], atol=2.e-11, rtol=2.e-12)
    shifted = eom_ops.from_ao(mc.mol, e, a, b, origin=[-2., -3., .1], **opts)
    for key in ('f_length', 'f_velocity', 'f_second_velocity', 'R_velocity', 'R_semiclassical'):
        assert_allclose(base[key], shifted[key], atol=2.e-12, rtol=1.e-12)
    dark = eom_ops.from_ao(mc.mol, e, a, b*0., **opts)
    tiny = eom_ops.from_ao(mc.mol, e, a, -b*1.e-20, **opts)
    for key in ('f_length', 'f_velocity', 'f_second_velocity', 'f_semiclassical', 'R_semiclassical'):
        assert_allclose(dark[key], 0., atol=0.)
        assert_allclose(tiny[key]*1.e20, -base[key], atol=5.e-12, rtol=1.e-12)


def test_rejections():
    mc, p, (a, b) = model()
    with pytest.raises(ValueError, match='with_density'):
        eom_ops.analyze(mc, dict(e=p['e']))
    with pytest.raises(RuntimeError, match='converge'):
        eom_ops.analyze(mc, dict(p, converged=[True, False, True]))
    with pytest.raises(ValueError, match='active'):
        eom_ops.analyze(mc, dict(p, dm_k0=(a, b)))
    with pytest.raises(ValueError, match='positive'):
        eom_ops.from_ao(mc.mol, -p['e'], a, b)
    with pytest.raises(ValueError, match='charge'):
        eom_ops.from_ao(mc.mol, p['e'], a, b+.01*np.eye(mc.mol.nao))
    with pytest.raises(NotImplementedError, match='real'):
        eom_ops.from_ao(mc.mol, p['e'], a*1j, b)
    with pytest.raises(ValueError, match='Lebedev'):
        eom_ops.analyze(mc, p, semiclassical=True, angular_points=7)


def test_two_electron():
    from benchmarks import eom_ops as bench
    mf = bench.reference(2, restricted=False)
    mc, props = bench.solve(mf, n=6)
    s = eom_ops.analyze(mc, props, semiclassical=True)
    energy, dm = bench.exact(bench.reference(2, restricted=True), 6, singlet=False)
    target = _one(mf.mol, energy, dm, s['origin'])
    assert_allclose(s['energy'], energy, atol=2.e-9, rtol=0.)
    for field in ('R_length', 'R_velocity', 'R_semiclassical', 'df_semiclassical',
                  'f_length', 'f_velocity', 'f_second_length', 'f_second_velocity', 'f_semiclassical'):
        assert_allclose(s[field], target[field], atol=2.e-9, rtol=0., err_msg=field)
    assert np.count_nonzero(abs(s['R_semiclassical']) > 1.e-8) == 4


def _determinants(mc, props):
    from pyscf.cc import uccsd
    from test_ueom_properties import direct
    t = uccsd.amplitudes_to_vector(mc.t1, mc.t2)
    lam = uccsd.amplitudes_to_vector(mc.l1, mc.l2)
    _, g, h = direct(mc.nmo, mc.nocc, t, lam, props['right'], props['left'])
    return g, h


@pytest.mark.parametrize('charge', [0, 1])
def test_determinants(charge):
    from benchmarks import eom_ops as bench
    mf = bench.reference(charge, restricted=False)
    mc, p = bench.solve(mf)
    s = eom_ops.analyze(mc, p, semiclassical=True, angular_points=26)
    g, h = _determinants(mc, p)
    dm = [sum(c @ d @ c.T for c, d in zip(mf.mo_coeff, blocks)) for blocks in (g, h)]
    target = eom_ops.from_ao(mf.mol, p['e'], *dm, semiclassical=True, angular_points=26)
    for key in s:
        if isinstance(s[key], np.ndarray):
            assert_allclose(s[key], target[key], atol=2.e-11, rtol=0., err_msg=key)


@pytest.mark.parametrize('case', ['mdciSTO-3G', 'mdci6-31G', 'mdciMirror',
                                  'eom2', 'mirror', 'guess2', 'large1', 'tdaSTO-3G', 'tda6-31G'])
def test_table_diagnostics(case):
    import json
    from benchmarks import eom_ops_orca as oracle
    data = json.loads(oracle.DATA.read_text())
    out, ref = oracle.control(data[case])
    assert_allclose(out['energy_ev'], ref['energy_ev'], atol=4.e-6, rtol=0.)
    key = 'R_semiclassical_cgs'
    if case.startswith('mdci'):
        assert_allclose(out['f_velocity'], ref['f_velocity'], atol=8.e-6, rtol=0.)
        assert_allclose(out['R_velocity_cgs'], ref['R_velocity_cgs'], atol=.00021, rtol=0.)
        assert_allclose(ref[key]/out[key], .5, atol=4.e-5, rtol=0.)
        for side in ('LEFT', 'RIGHT'):
            printed = data[case][side]
            assert_allclose(printed[key], printed['R_velocity_cgs'], rtol=7.e-5, atol=0.)
    elif case.startswith('tda'):
        for field in ('f_velocity', 'f_length', 'f_semiclassical'):
            assert_allclose(out[field], ref[field], atol=1.e-8, rtol=0.)
        assert_allclose(out[key], ref[key], atol=.0004, rtol=0.)
    else:
        assert_allclose(out['f_length'], ref['f_length'], atol=1.1e-8, rtol=0.)
        assert np.min(out['f_velocity']) > .1
        assert np.min(abs(out[key])) > .8
        for side in ('LEFT', 'RIGHT', 'LEFT-RIGHT'):
            for field in ('f_velocity', 'R_velocity_cgs', key):
                assert_allclose(data[case][side][field], 0., atol=0.)


def test_invalid_printed_roots():
    import json
    from benchmarks import eom_ops_orca as oracle
    data = json.loads(oracle.DATA.read_text())
    assert tuple(data) == oracle.KEYS
    assert not data['eom0']['normal']
    for q in ('large', 'eom1', 'guess0'):
        assert data[q]['normal'] and data[q]['zero_roots']
        assert abs(data[q]['reference_amplitudes'][0]) > 1.e12
    for key, bad in [('large1', 0), ('large2', 1), ('large', 2)]:
        assert len(data[key]['zero_roots']) == bad
        assert data[key]['LEFT-RIGHT']['energy_ev'][-1] == 16.865661
    with pytest.raises(ValueError, match='zero excitation'):
        oracle.control(data['large'])
