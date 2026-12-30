"""D04 frequency-dependent MP2. Independent quasienergies, FCI and ORCA controls."""
import json

import numpy as np
import pytest
from pyscf import dft, gto, scf

from benchmarks._mp2_floquet import PeriodicMP2
from benchmarks.mp2_dynamic import (AUX, DATA, SCS, UNAVAILABLE, compare, exact_limit,
                                    inputs, periodic, pole_orders, reference)
from benchmarks.triplet_grad import _polish
from electrolites import mp2_dynamic, mp2_polar, multipole


def same(a, b, tol=1.e-8):
    np.testing.assert_allclose(a, b, rtol=0, atol=tol)


@pytest.mark.parametrize('spin', [0, 1])
def test_periodic(spin):
    for w, a, rows in periodic(spin):
        # HF and correlation separately, including the frozen-active connection.
        assert w != 0 and abs(a[1]) > .02
        same(a, rows[-1], 3.e-7)
        same(a, rows[1], 3.e-5)
        assert np.max(abs(rows[1]-a)) < .4*np.max(abs(rows[0]-a))


def test_different_spin_masks():
    mf = reference(1, 'sto3g')
    # Deliberately freeze a valence orbital only in alpha. This probes
    # the frequency-dependent frozen-active connection across a smaller gap.
    opt = dict(SCS, frozen=([1], [0]))
    ref = PeriodicMP2(mf, **opt)
    v = np.array([.54, .23, .4])
    v /= np.linalg.norm(v)
    x = mp2_dynamic.polarizability(mf, .128j, **opt)
    a = v @ x['corr_polarizability'] @ v
    fd = ref.derivative(v, .128j, step=.003, k=4)
    same(a, fd[-1, 1], 2.e-7)


@pytest.mark.parametrize('spin', [0, 1])
def test_exact_spectrum(spin):
    for w, a, rows in exact_limit(spin=spin):
        assert abs(a).max() > .02
        same(a, rows[-1], 4.e-9)
        same(a, rows[1], 2.e-6)
        assert np.max(abs(rows[1]-a)) < .3*np.max(abs(rows[0]-a))


@pytest.mark.parametrize('spin,frozen', [(0, None), (0, 1), (1, ([1], [0])), (1, 1)])
def test_static_limit(spin, frozen):
    mf = reference(spin, '6-31g')
    opt = dict(SCS, frozen=frozen)
    old = mp2_polar.polarizability(mf, **opt)
    x = mp2_polar.polarizability(mf, freq=[0., 1e-6, 1e-6j, .038, -.038, .128j, -.128j], **opt)
    assert x['backend'] == 'cpu' and x['residual'] < 1.e-7
    assert x['polarizability'].shape == (7, 3, 3)
    same(x['isotropic'], x['polarizability'].trace(axis1=1, axis2=2)/3)
    same(x['fixed_amplitude']+x['amplitude_response'], x['corr_polarizability'])
    same(x['scf_polarizability']+x['corr_polarizability'], x['polarizability'])
    for key in ('scf_polarizability', 'corr_polarizability', 'polarizability'):
        same(x[key][0], old[key])
        same(x[key][1], old[key], 5.e-8)
        same(x[key][2], old[key], 5.e-8)
        same(x[key][3::2], x[key][4::2], 1.e-14)
        same(x[key], x[key].swapaxes(1, 2))
    for key in ('dipole', 'corr_dipole', 'corr_dm', 'e_tot', 'e_corr'):
        same(x[key], old[key], 2.e-10)
    for i in (3, 5):
        other = multipole.polarizability(mf, x['frequency'][i], velocity=False)
        same(x['scf_polarizability'][i], other['dipole_dipole'])
    assert np.max(abs(x['corr_polarizability'][3]-x['corr_polarizability'][5])) > 1.e-3


def test_spin_scaling_and_batch(monkeypatch):
    mf = reference(0, 'sto3g')
    w = [.081, .16j]
    a = mp2_dynamic.polarizability(mf, w, **SCS)
    monkeypatch.setattr(mp2_polar, '_WORDS', 1)
    for state in (mf, mf.to_uhf()):
        parts = [mp2_dynamic.polarizability(state, w, **{**SCS, name: 0.})
                 for name in ('c_os', 'c_ss')]
        for key in ('fixed_amplitude', 'amplitude_response', 'corr_polarizability', 'corr_dm'):
            total = parts[0][key]+parts[1][key]
            if key == 'corr_dm' and total.ndim == 3:
                total = total.sum(axis=0)
            same(a[key], total)
    b = mp2_dynamic.polarizability(mf, w, auxbasis=AUX, c_os=0., c_ss=0.)
    same(a['scf_polarizability'], b['polarizability'])
    same(b['corr_polarizability'], 0.)


@pytest.mark.parametrize('spin', [0, 1])
def test_dense_z_reuse_and_matrix_free_agreement(spin, monkeypatch):
    mf = reference(spin, '6-31g')
    st = mp2_polar.polarizability(mf, **SCS)
    freq = [0., .041, .13j]
    monkeypatch.setattr(mp2_dynamic, '_explicit', lambda state: False)
    krylov = mp2_dynamic.polarizability(mf, freq, **SCS)
    calls = []
    original = mp2_dynamic._dense_channels

    def counted(state, *args, **kwargs):
        calls.append((kwargs.get('solution_only', False), hasattr(state, 'tdhf_blocks')))
        return original(state, *args, **kwargs)

    monkeypatch.setattr(mp2_dynamic, '_explicit', lambda state: True)
    monkeypatch.setattr(mp2_dynamic, '_dense_channels', counted)
    dense = mp2_dynamic.polarizability(mf, freq, **SCS)
    assert calls == [(True, False)]+[(False, True)]*3
    for key in ('dipole', 'corr_dm'):
        same(dense[key], st[key])
    for key in ('scf_polarizability', 'corr_polarizability', 'polarizability'):
        same(dense[key][0], st[key])
        same(dense[key], krylov[key])
    same(st['polarizability'], mp2_polar.polarizability(mf, **SCS)['polarizability'], 1.e-12)
    same(krylov['corr_dm'], dense['corr_dm'])


def test_iterative_failure_retry(monkeypatch):
    mf = reference(0, 'def2-svp')
    old = mp2_dynamic.polarizability(mf, .052, **SCS)

    def fail(*args, **kwargs):
        raise RuntimeError('unconverged electric response (mock residual failure)')

    monkeypatch.setattr(mp2_dynamic, '_channels', fail)
    monkeypatch.setattr(mp2_dynamic, '_explicit', lambda state: False)
    retry = mp2_dynamic.polarizability(mf, .052, **SCS)
    same(retry['polarizability'], old['polarizability'])


@pytest.mark.parametrize('spin', [0, 1])
def test_frame(spin):
    mf = reference(spin, 'sto3g')
    q = np.linalg.qr(np.random.default_rng(52).normal(size=(3, 3)))[0]
    q *= np.linalg.det(q)
    atom = [(mf.mol.atom_symbol(i), x) for i, x in
            enumerate(mf.mol.atom_coords() @ q.T+[2.3, -1.5, 3.8])]
    mol = mf.mol.set_geom_(atom, unit='Bohr', inplace=False)
    m = (scf.UHF if spin else scf.RHF)(mol).run(conv_tol=1.e-11)
    _polish(m)
    opts = dict(SCS, freq=[.043, .14j])
    a = mp2_dynamic.polarizability(mf, **opts)
    b = mp2_dynamic.polarizability(m, **opts)
    for key in ('scf_polarizability', 'corr_polarizability', 'fixed_amplitude', 'amplitude_response'):
        same(q @ a[key] @ q.T, b[key])


def test_frequencies_poles_and_bare_gaps():
    mol = gto.M(atom='H .02 0 .11; H .07 .06 .84', basis='sto-3g', verbose=0)
    mf = scf.RHF(mol).run()
    a, b = (float(t.item()) for t in mf.TDHF().get_ab())
    pole = np.sqrt(a*a-b*b)
    gap = np.diff(mf.mo_energy).item()
    with pytest.raises(ValueError, match='TDHF pole'):
        mp2_dynamic.polarizability(mf, pole, auxbasis=AUX)
    with pytest.raises(ValueError, match='MP2 doubles pole'):
        mp2_dynamic.polarizability(mf, 2*gap, auxbasis=AUX)
    # Equal-spin repeated indices vanish identically. The forbidden
    # determinant is absent even if its formal denominator vanishes.
    y = mp2_dynamic.polarizability(mf, 2*gap, c_os=0., auxbasis=AUX)
    same(y['corr_polarizability'], 0.)
    r = mp2_dynamic.polarizability(mf, gap, auxbasis=AUX)
    assert np.isfinite(r['polarizability']).all() and r['frequency'] == gap
    for bad in (True, np.inf, np.nan, [], [[.1]], [.2, False], '0.0', .1+.2j):
        with pytest.raises(ValueError, match='frequenc'):
            mp2_dynamic.polarizability(mf, bad, auxbasis=AUX)
    water = reference(0, 'sto3g')
    with pytest.raises(ValueError, match='frozen-active'):
        mp2_dynamic.polarizability(water, water.mo_energy[1]-water.mo_energy[0], **SCS)
    with pytest.raises(NotImplementedError, match='HF reference'):
        mp2_dynamic.polarizability(dft.RKS(mol, xc='lda').run(), .02, auxbasis=AUX)
    he = scf.RHF(gto.M(atom='He 0 0 0', basis='sto-3g', verbose=0)).run()
    with pytest.raises(ValueError, match='no occupied-virtual'):
        mp2_dynamic.polarizability(he, .05, auxbasis=AUX)


def test_pole_orders():
    # The second-order pole is an expected defect of relaxed TD-MP2.
    w, step, first, second = pole_orders()
    assert abs(w-.08379122) < 1.e-7 and abs(second[-1]) > 1.e-5
    same(first, .086296564, 5.e-8)
    same(second, -2.09834e-5, 1.e-10)
    with pytest.raises(ValueError, match='TDHF pole'):
        mp2_dynamic.polarizability(reference(1, 'sto3g'), w, **SCS)


def test_degenerate_orbital_subspaces():
    mf = scf.RHF(gto.M(atom='Ne 0 0 0', basis='def2-svp', verbose=0)).run(conv_tol=1.e-12)
    _polish(mf)
    opts = dict(SCS, freq=[0., .083, .159j])
    a = mp2_dynamic.polarizability(mf, **opts)
    same(a['polarizability'], np.eye(3)*a['isotropic'][:, None, None], 1.e-10)
    # Rotate the active p and virtual p and d shells independently.
    rng = np.random.default_rng(408)
    for _ in range(3):
        other = mf.copy()
        other.mo_coeff = mf.mo_coeff.copy()
        for first, stop in ((2, 5), (6, 9), (9, 14)):
            block = slice(first, stop)
            assert np.ptp(mf.mo_energy[block]) < 1.e-10
            q, _ = np.linalg.qr(rng.normal(size=(stop-first, stop-first)))
            other.mo_coeff[:, block] = mf.mo_coeff[:, block] @ q
        b = mp2_dynamic.polarizability(other, **opts)
        for key in ('polarizability', 'corr_polarizability', 'corr_dm'):
            same(a[key], b[key], 1.e-10)
    # Cutting through a degenerate shell makes the frozen convention undefined.
    with pytest.raises(ValueError, match='degenerate frozen'):
        mp2_dynamic.polarizability(mf, .083, auxbasis=AUX, frozen=[2])


@pytest.mark.parametrize('spin', [0, 1])
def test_orca_controls(spin):
    data = json.loads(DATA.read_text())
    for key, deck in inputs():
        row = data['runs'][key]
        assert deck == row['input']
        if 'mp' in key and key[-1] != '0':
            assert row['error'] == UNAVAILABLE and 'alpha_au' not in row
    err = compare(data, spin)
    assert err['static'] < 1.e-8 and err['residual'] < 1.e-7
    assert err[f'{spin}mp0'] < 2.e-6
    for suffix in '0ri':
        bound = 2.e-5 if spin and suffix == 'r' else 4.e-7
        assert err[f'{spin}hf{suffix}'] < bound


@pytest.mark.parametrize('spin', [0, 1])
@pytest.mark.parametrize('on_device', [False, True])
def test_df_reference(spin, on_device, request):
    if on_device:
        request.getfixturevalue('device')
    # The SCF has its own JK fit, independent of the correlation RI fit.
    mf = reference(spin, '6-31g').density_fit(auxbasis='def2-universal-jkfit')
    mf.run(conv_tol=1.e-11, conv_tol_grad=1.e-8)
    _polish(mf)
    old = mp2_polar.polarizability(mf, **SCS)
    freq = [0., .042, .18j]
    a = mp2_dynamic.polarizability(mf, freq, **SCS)
    same(a['polarizability'][0], old['polarizability'])
    if on_device:
        b = mp2_dynamic.polarizability(mf.to_gpu(), freq, **SCS)
        assert b['backend'] == 'gpu'
        for key in ('polarizability', 'scf_polarizability', 'corr_dm'):
            same(a[key], b[key], 5.e-8)
    else:
        for i, w in enumerate(freq[1:], 1):
            other = multipole.polarizability(mf, w, velocity=False)
            same(a['scf_polarizability'][i], other['dipole_dipole'])


@pytest.fixture(scope='module')
def device():
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('GPU required')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('GPU required')
    return cp


@pytest.mark.parametrize('spin,basis', [(0, '6-31g'), (1, '6-31g'), (0, 'sto3g'), (1, 'sto3g')])
def test_gpu(device, spin, basis):
    from gpu4pyscf.mp import dfmp2, dfump2
    mf = reference(spin, basis)
    freq = [0., .041, .137j]
    a = mp2_dynamic.polarizability(mf, freq, **SCS)
    b = mp2_dynamic.polarizability(mf.to_gpu(), freq, **SCS)
    assert b['backend'] == 'gpu' and b['residual'] < 1.e-7
    for key in ('scf_polarizability', 'corr_polarizability', 'fixed_amplitude', 'amplitude_response',
                'dipole', 'corr_dm'):
        same(a[key], b[key], 5.e-8)
    if basis == '6-31g':
        # Independent GPU SCF and a GPU4PySCF DFMP2 input.
        gpu = (scf.UHF if spin else scf.RHF)(mf.mol).to_gpu()
        gpu.run(conv_tol=1.e-11, conv_tol_grad=1.e-8)
        obj = (dfump2.DFUMP2 if spin else dfmp2.DFMP2)(gpu, frozen=1, auxbasis=AUX)
        obj.kernel()
        r = mp2_polar.polarizability(obj, freq=freq)
        c = mp2_dynamic.polarizability(mf, freq, frozen=1, auxbasis=AUX)
        same(r['polarizability'], c['polarizability'], 1.e-6)
        same(r['e_corr'], float(obj.e_corr), 1.e-9)


@pytest.mark.parametrize('spin', [0, 1])
def test_gpu_ri_separation(device, spin):
    for w, a, rows in exact_limit(gpu=True, spin=spin):
        same(a, rows[-1], 4.e-9)
