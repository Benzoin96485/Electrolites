"""Independent static and periodic fields for scalar-ECP double hybrids."""
import json

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import dft
from pyscf.mp import dfmp2_native, dfump2_native

from benchmarks._dh_floquet import PeriodicKS
from benchmarks import dh_ecp_dynamic as native
from benchmarks.dh_dynamic import RECIPES
from benchmarks.triplet_grad import _polish
from electrolites import dh_dynamic, mp2_polar
from test_magnetic_ecp import molecule
from test_mp2_ecp_dynamic import V, FREQ, cluster


def reference(name, spin, *, fit=False):
    mol = molecule(small=True, spin=1) if spin else cluster()
    xc, os, ss = RECIPES[name]
    mf = (dft.UKS if spin else dft.RKS)(mol, xc=xc)
    if fit:
        mf = mf.density_fit(auxbasis='def2-universal-jkfit')
    mf.small_rho_cutoff = 0
    mf.grids.atom_grid = (10, 26)
    mf.grids.prune = None
    mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-8, max_cycle=160)
    assert mf.converged and mol.atom_nelec_core(0) == 2
    _polish(mf, tol=3.e-12)
    return mf, dict(c_os=os, c_ss=ss, auxbasis='def2-svp-ri', frozen=0 if spin else 1)


@pytest.mark.parametrize('name,spin', [('B2PLYP', 0), ('PBE0-DH', 1), ('TPSS', 0), ('TPSS', 1)])
def test_periodic(name, spin):
    mf, opts = reference(name, spin)
    r = dh_dynamic.polarizability(mf, FREQ[1:], **opts)
    ref = PeriodicKS(mf, **opts)
    keys = ('scf_polarizability', 'corr_polarizability')
    for i, w in enumerate(FREQ[1:]):
        analytic = V @ np.stack([r[key][i] for key in keys]) @ V
        numeric = ref.derivative(V, w, step=.001, k=3)
        print('Floquet', name, spin, w, analytic, numeric-analytic)
        assert_allclose(numeric[-1], analytic, rtol=0, atol=1.e-6)


@pytest.mark.parametrize('name,spin', [('B2PLYP', 0), ('PBE0-DH', 1), ('RSX-QIDH', 0),
                                       ('TPSS', 1)])
def test_field_energy(name, spin):
    mf, opts = reference(name, spin)
    m, dm = mf.mol, mf.make_rdm1()
    cls = dfump2_native.SCSDFUMP2 if spin else dfmp2_native.SCSDFRMP2
    r = mp2_polar.polarizability(mf, **opts)
    hcore = mf.get_hcore()
    h1 = np.einsum('x,xij->ij', V, m.intor_symmetric('int1e_r'))
    ion = (m.atom_charges() @ m.atom_coords()) @ V

    def energy(field):
        f = mf.copy()
        f.get_hcore = lambda *args: hcore + field*h1
        f.kernel(dm0=dm)
        assert f.converged
        _polish(f, tol=3.e-12)
        with cls(f, ps=opts['c_os'], pt=opts['c_ss'], auxbasis=opts['auxbasis'],
                 frozen=opts['frozen']) as pt:
            pt.kernel()
            return np.array([f.e_tot-field*ion, pt.e_corr])

    step = .001
    energies = np.array([energy(i*step) for i in range(-3, 4)])
    mu = np.array([1, -9, 45, 0, -45, 9, -1]) @ energies / (60*step)
    alpha = np.array([-2, 27, -270, 490, -270, 27, -2]) @ energies / (180*step**2)
    for i, key in enumerate(('scf_', 'corr_')):
        print('field', name, spin, key, mu[i]-r[key+'dipole'] @ V,
              alpha[i]-V @ r[key+'polarizability'] @ V)
        assert abs(mu[i]-r[key+'dipole'] @ V) < 3.e-9
        assert abs(alpha[i]-V @ r[key+'polarizability'] @ V) < 1.e-6


@pytest.mark.parametrize('spin', [0, 1])
@pytest.mark.parametrize('name', ['LDA', 'B2PLYP', 'PBE0-DH', 'RSX-QIDH', 'TPSS'])
def test_static_limit(name, spin):
    mf, opts = reference(name, spin, fit=True)
    a = mp2_polar.polarizability(mf, **opts)
    r = mp2_polar.polarizability(mf, freq=FREQ, **opts)
    for key in ('e_corr', 'e_tot', 'dipole', 'corr_dm'):
        assert_allclose(a[key], r[key], rtol=0, atol=1.e-9)
    for key in ('scf_polarizability', 'corr_polarizability', 'polarizability'):
        assert_allclose(a[key], r[key][0], rtol=0, atol=1.e-8)
    assert r['residual'] < 1.e-7


def test_guard(monkeypatch):
    from electrolites import mp2_dynamic, mp2_magnetic

    mf, opts = reference('B2PLYP', 0)
    with pytest.raises(NotImplementedError, match='HF reference'):
        mp2_dynamic.polarizability(mf, FREQ, **opts)
    with pytest.raises(NotImplementedError, match='all-electron'):
        mp2_magnetic.shielding(mf, **opts)
    with pytest.raises(ValueError, match='c_os'):
        mp2_polar.polarizability(mf, freq=FREQ)
    monkeypatch.setattr(mf.mol, 'has_ecp_soc', lambda: True)
    for freq in (None, FREQ):
        with pytest.raises(NotImplementedError, match='spin-orbit'):
            mp2_polar.polarizability(mf, freq=freq, **opts)


@pytest.mark.parametrize('spin', [0, 1])
@pytest.mark.parametrize('name', ['B2PLYP', 'PBE0-DH', 'TPSS'])
def test_gpu(spin, name):
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('GPU required')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('GPU required')
    from electrolites.dhdft import DoubleHybrid

    fit = name == 'PBE0-DH'
    mf, opts = reference(name, spin, fit=fit)
    obj = DoubleHybrid(mf.mol, RECIPES[name], density_fit=fit, frozen=opts['frozen'],
                       auxbasis='def2-universal-jkfit', ri_auxbasis=opts['auxbasis'])
    gpu = obj._scf
    gpu.small_rho_cutoff = 0
    gpu.grids.atom_grid = mf.grids.atom_grid
    gpu.grids.prune = None
    gpu.run(conv_tol=1.e-11, conv_tol_grad=1.e-8, max_cycle=160)
    assert gpu.converged
    _polish(gpu, tol=2.e-10)
    obj.kernel()
    for freq in (None, FREQ):
        a = mp2_polar.polarizability(mf, freq=freq, **opts)
        b = mp2_polar.polarizability(obj, freq=freq)
        assert b['backend'] == 'gpu' and b['residual'] < 1.e-7
        assert abs(b['e_corr']-obj.e_corr) < 1.e-9
        check = ['dipole', 'corr_dm', 'scf_polarizability', 'corr_polarizability']
        if freq:
            check.extend(['xc_third', 'current_third'])
        for key in check:
            assert_allclose(a[key], b[key], rtol=0, atol=2.e-7)


def test_native_records():
    data = json.loads(native.DATA.read_text())
    assert data['program'] == 'ORCA 7.0.0'
    assert len(data['runs']) == 32
    for key, deck in native.inputs():
        row = data['runs'][key]
        assert row['input'] == deck
        if key.endswith(('r', 'i')):
            assert row['error'] == native.controls.UNAVAILABLE and 'polarizability' not in row
            continue
        assert np.isfinite(row['energy']) and np.isfinite(row['dipole']).all()
        if '-' in key:
            assert 'polarizability' not in row
            continue
        for tag in ('scf_polarizability', 'polarizability'):
            a = np.array(row[tag])
            assert a.shape == (3, 3) and np.isfinite(a).all()
            assert_allclose(a, a.T, rtol=0, atol=1.e-6)
        if key.endswith('0'):
            assert np.isfinite(native.slopes(data, key)).all()
            assert np.isfinite(native.curvature(data, key)).all()
    alpha = data['runs']['0b20']['polarizability'][0][0]
    dense = data['runs']['0b20a']['polarizability'][0][0]
    assert abs(alpha-dense) > 10.
    assert abs(native.slopes(data, '0b20')[-1]-100.71965174) < 1.e-7


def test_pointwise_contraction():
    from benchmarks.dh_ecp_grid import diagnose

    mf, opts = reference('B2PLYP', 0)
    report, evaluate = diagnose(mf, opts)
    value, _ = evaluate(mf.grids.coords)
    raw = mf.grids.weights @ value
    assert_allclose(report['kxc'], raw, rtol=0, atol=1.e-12)
    # The static tensor includes exactly one third-XC contraction.
    r = dh_dynamic.polarizability(mf, 0., **opts)
    assert_allclose(report['alpha'], np.diag(r['polarizability']), rtol=0, atol=1.e-8)
    assert_allclose(raw, np.diag(r['xc_third']), rtol=0, atol=1.e-8)


def test_axial_volume():
    from benchmarks.dh_ecp_grid import axial

    if not hasattr(pytest.importorskip('scipy.integrate'), 'cubature'):
        pytest.skip('SciPy cubature required for the optional quadrature diagnostic')

    def evaluate(coords):
        return np.tile([1., 3., -2.], (len(coords), 1)), None

    size = 4.
    result = axial(evaluate, 1.e-9, size=size)
    assert result['status'] == 'converged'
    volume = np.pi*size**2*(2*size+4.47)
    assert_allclose(result['value'], [2*volume, -2*volume], rtol=1.e-10, atol=0.)


def test_field_step_evidence():
    data = json.loads(native.DATA.with_name('dh_ecp_grid_fields.json').read_text())
    report = data['report']
    assert data['case'] == '0b20' and (data['radial'], data['grid']) == (110, 770)
    assert report['xx']['top10'] > 45. and report['xx']['largest'][4] < 1.e-8
    for axis in (0, 2):
        rows = [r for r in data['fields'] if r['axis'] == axis]
        assert len(rows) == 9
        for coarse, fine in zip(rows, rows[1:]):
            assert coarse['step'] == 2*fine['step']
            assert abs(sum(fine['zero'])-report['energy']) < 1.e-12
            f = np.array([coarse['energies'][1], fine['energies'][1], fine['zero'],
                          fine['energies'][0], coarse['energies'][0]])
            curvature = np.array([1, -16, 30, -16, 1]) @ (f-f[2])/(12*fine['step']**2)
            assert_allclose(curvature, [fine['ks'], fine['corr']], rtol=0, atol=1.e-8)
        target = report['alpha'][axis]
        assert abs(rows[1]['total']-target) > 20.
        assert abs(rows[-1]['total']-target) < .22
