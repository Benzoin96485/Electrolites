"""Adiabatic generalized KS/TD-PT2 electric response and independent controls."""
import json

import numpy as np
import pytest
from pyscf import dft, gto, scf

from benchmarks.dh_dynamic import (AUX, DATA, RECIPES, UNAVAILABLE, compare,
                                   decks, periodic, reference)
from benchmarks.triplet_grad import _polish
from electrolites import dh_dynamic, mp2_dynamic, mp2_polar, multipole
from electrolites.dhdft import DoubleHybrid


def same(a, b, tol=1.e-8):
    np.testing.assert_allclose(a, b, atol=tol, rtol=0)


@pytest.mark.parametrize('name', list(RECIPES))
@pytest.mark.parametrize('spin', [0, 1])
def test_static_and_even_frequency(name, spin):
    mf, opts = reference(name, spin)
    static = mp2_polar.polarizability(mf, **opts)
    r = mp2_polar.polarizability(mf, freq=[0., .041, .125j, -.041, -.125j], **opts)
    assert r['model'] == 'adiabatic-gks-tdpt2'
    assert r['residual'] < 1.e-7 and np.max(abs(r['xc_third'])) > 1.e-5
    for key in ('polarizability', 'scf_polarizability', 'corr_polarizability'):
        same(r[key][0], static[key])
        same(r[key][1:3], r[key][3:], 1.e-14)
        same(r[key], r[key].swapaxes(1, 2))
    for key in ('dipole', 'corr_dm', 'e_tot', 'e_corr'):
        same(r[key], static[key])
    same(r['fixed_amplitude']+r['amplitude_response'], r['corr_polarizability'])
    if name in ('TPSS', 'PR2SCAN50'):
        assert r['kinetic'] == 'dobson'
        assert np.max(abs(r['current_third'][1:])) > 1.e-7
        same(r['current_third'][0], 0.)
        plain = dh_dynamic.polarizability(mf, [0., .041, .125j], kinetic='plain', **opts)
        same(plain['polarizability'][0], static['polarizability'])
        same(plain['current_third'], 0.)
        assert np.max(abs(plain['polarizability']-r['polarizability'][:3])) > 1.e-4
    else:
        assert r['kinetic'] is None
        same(r['current_third'], 0.)
        plain = r
    for i, w in enumerate((.041, .125j), start=1):
        a = multipole.polarizability(mf, w, velocity=False)
        same(a['dipole_dipole'], plain['scf_polarizability'][i])


@pytest.mark.parametrize('name,spin,freq,kinetic', [
    ('B2PLYP', 0, .071, None), ('RSX-QIDH', 1, .125j, None),
    ('TPSS', 1, .057, None), ('TPSS', 0, .125j, 'plain'),
    ('PR2SCAN50', 0, .125j, None)])
def test_nonlinear_periodic(name, spin, freq, kinetic):
    # Compare adiabatic KS and PT2 separately, using just exc and vxc
    # for finite perturbed quasiorbitals on a time grid.
    w, response, rows = next(periodic(name, spin, [freq], kinetic=kinetic))
    assert w == freq and abs(response[1]) > .005
    same(response, rows[-1], 4.e-7)
    same(response[1], rows[-1, 1], 2.e-8)
    same(response, rows[1], 2.e-5)


@pytest.mark.parametrize('name', ['TPSS', 'RSX-QIDH'])
def test_grid_cache_and_solvers(name, monkeypatch):
    mf, opts = reference(name, 1)
    freq = [.02, .076j, 0.]
    calls = []
    fold = dh_dynamic._KSResponse._fold

    def count(self, *args):
        calls.append(1)
        return fold(self, *args)

    monkeypatch.setattr(dh_dynamic._KSResponse, '_fold', count)
    dense = dh_dynamic.polarizability(mf, freq, **opts)
    assert len(calls) == 1
    monkeypatch.setattr(dh_dynamic, '_CACHE_BYTES', 0)
    monkeypatch.setattr(mp2_dynamic, '_explicit', lambda st: False)
    streamed = dh_dynamic.polarizability(mf, freq, **opts)
    assert len(calls) == 4
    for key in ('polarizability', 'corr_polarizability', 'xc_third', 'current_third'):
        same(dense[key], streamed[key])
    # A property evaluation must not replace the reference kernel.
    assert 'gen_response' not in mf.__dict__


def test_zero_and_scaled_weights():
    mf, opts = reference('TPSS', 1)
    freq = .062j
    parts = [dh_dynamic.polarizability(mf, freq, **{**opts, key: 0.})
             for key in ('c_os', 'c_ss')]
    full = dh_dynamic.polarizability(mf, freq, **opts)
    zero = dh_dynamic.polarizability(mf, freq, **dict(opts, c_os=0., c_ss=0.))
    same(full['scf_polarizability'], zero['polarizability'])
    for key in ('corr_polarizability', 'xc_third', 'current_third', 'corr_dm'):
        same(parts[0][key]+parts[1][key], full[key])
        same(zero[key], 0.)


def test_limits_and_poles():
    mol = gto.M(atom='H .1 .2 .3; H 0 0 1.1', basis='sto-3g', verbose=0)
    xc, os, ss = RECIPES['B2PLYP']
    mf = dft.RKS(mol, xc=xc).run(conv_tol=1.e-12)
    _polish(mf)
    opts = dict(auxbasis=AUX, c_os=os, c_ss=ss)
    a, b = [x.item() for x in mf.TDDFT().get_ab()]
    with pytest.raises(ValueError, match='pole'):
        dh_dynamic.polarizability(mf, np.sqrt(a*a-b*b), **opts)
    with pytest.raises(ValueError, match='doubles pole'):
        dh_dynamic.polarizability(mf, 2*np.diff(mf.mo_energy).item(), **opts)
    with pytest.raises(ValueError, match='c_os'):
        mp2_polar.polarizability(mf, freq=.04)
    with pytest.raises(ValueError, match='kinetic'):
        dh_dynamic.polarizability(mf, .04, kinetic='dobson', **opts)
    with pytest.raises(ValueError, match='frequency'):
        dh_dynamic.polarizability(mf, .04+.05j, **opts)
    with pytest.raises(NotImplementedError, match='KS'):
        dh_dynamic.polarizability(scf.RHF(mol).run(), .04, **opts)


def test_orca_decks_and_control():
    data = json.loads(DATA.read_text())
    for key, deck in decks():
        row = data['runs'][key]
        assert row['input'] == deck
        if key[-1] in 'ri':
            assert row['error'] == UNAVAILABLE and 'polarizability' not in row
        elif '-' in key:
            assert np.shape(row['dipole']) == (3,)
        else:
            assert np.shape(row['polarizability']) == (3, 3)
    err = compare(data, 'PBE0-DH', 0, level=3)
    assert max(err['0']) < 4.e-6
    assert max(err['ORCA vs fields'][-1]) < 2.e-6


@pytest.fixture(scope='module')
def device():
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('GPU required')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('GPU required')
    from electrolites import xc_omega
    xc_omega.apply()


@pytest.mark.parametrize('name,spin', [('B2PLYP', 0), ('RSX-QIDH', 1), ('LDA', 1),
                                       ('TPSS', 0), ('TPSS', 1), ('PR2SCAN50', 1)])
def test_gpu(device, name, spin):
    mf, opts = reference(name, spin, level=0)
    freq = [0., .037, .125j]
    host = dh_dynamic.polarizability(mf, freq, **opts)
    gpu = dh_dynamic.polarizability(mf.to_gpu(), freq, **opts)
    assert gpu['backend'] == 'gpu' and gpu['residual'] < 1.e-7
    for key in ('polarizability', 'corr_polarizability', 'xc_third', 'current_third', 'corr_dm'):
        same(host[key], gpu[key])
    if name in ('B2PLYP', 'RSX-QIDH', 'PR2SCAN50'):
        obj = DoubleHybrid(mf.mol, name, density_fit=False, ri_auxbasis=AUX, frozen=1)
        scfobj = obj._scf
        scfobj.small_rho_cutoff = 0
        scfobj.grids.level = 0
        scfobj.run(conv_tol=1.e-10, conv_tol_grad=1.e-7)
        if not scfobj.converged:
            scfobj.kernel(dm0=scfobj.make_rdm1())
        assert scfobj.converged
        _polish(scfobj, tol=2.e-10)
        obj.kernel()
        r = mp2_polar.polarizability(obj, freq=freq)
        same(r['polarizability'], host['polarizability'], 2.e-7)
        same(r['e_corr'], obj.e_corr, 1.e-9)

def fitted(name, basis, level):
    mf, opts = reference(name, 1, basis=basis, level=level)
    mf = mf.density_fit(auxbasis='def2-universal-jkfit')
    mf.run(conv_tol=1.e-10, conv_tol_grad=1.e-7)
    if not mf.converged:
        mf.kernel(dm0=mf.make_rdm1())
    assert mf.converged
    _polish(mf)
    opts['frozen'] = ([0], [0, 1])
    return mf, opts


def test_sweep_fitted_asymmetric_frozen(monkeypatch):
    mf, opts = fitted('B2PLYP', '6-31g', 0)
    limit = mp2_dynamic._explicit
    path = []

    def check(st):
        path.append(limit(st))
        return path[-1]

    monkeypatch.setattr(mp2_dynamic, '_explicit', check)
    freq = [0., .037, .083j, .15j, .24j]
    sweep = dh_dynamic.polarizability(mf, freq, **opts)
    assert all(path)
    same(sweep['polarizability'][0], mp2_polar.polarizability(mf, **opts)['polarizability'])
    path.clear()
    point = dh_dynamic.polarizability(mf, [.037, -.037], **opts)
    assert path and not any(path)
    same(sweep['polarizability'][1], point['polarizability'][0])


def test_fitted_gpu(device, monkeypatch):
    mf, opts = fitted('TPSS', 'sto-3g', 1)
    freq = [0., .03, .10j]
    ref = dh_dynamic.polarizability(mf, freq, **opts)
    dense = dh_dynamic.polarizability(mf.to_gpu(), freq, **opts)
    monkeypatch.setattr(mp2_dynamic, '_explicit', lambda st: False)
    krylov = dh_dynamic.polarizability(mf.to_gpu(), freq, **opts)
    for row in (dense, krylov):
        same(ref['polarizability'], row['polarizability'])
