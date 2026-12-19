"""Independent complex scattering sums, selection rules and executable controls."""
import json

import numpy as np
import pytest
from pyscf.data.nist import ALPHA, HARTREE2EV

from benchmarks.rocis import _solve_scf, peak
from benchmarks.rocis_rixs import DATA, audit, calculation, determinant_line
from benchmarks.rocis_soc import projection
from electrolites import rocis, rocis_rixs as rixs

CASES = json.loads(DATA.read_text())
WIN = (0, 0, 1, 3, 0, 6)
NH2 = 'pilot/nh2-18-0-1'
PH2 = 'batch/ph2-2457010-011'
WIDTHS = dict(gamma_ev=.4, fwhm_ev=.3)
POL = np.array([[1., 0., -1j], [0., 1j, 1.]])/np.sqrt(2)


def _mf(name=NH2):
    deck = CASES[name]['input']
    return _solve_scf(deck.split('* xyz ')[1], deck.split()[2])


def _model():
    rng = np.random.default_rng(234)
    a = rng.normal(size=(2, 3, 7, 7))
    a = a[0]+1j*a[1]
    return dict(energies=np.array([0., .01, .3, .4, 2., 2., 2.1]),
                populations=np.array([.7, .3]), dipoles=a+a.conj().transpose(0, 2, 1),
                intermediate=np.array([4, 5, 6]), inelastic=np.array([2, 3]), backend='cpu')


def _reference(r, x, loss, elastic, pol, gamma, widths):
    """Loop over individual paths and poles, including thermal and photon factors."""
    e, d = r['energies'], r['dipoles']
    ans = np.zeros(2)
    for i, weight in enumerate(r['populations']):
        for f, w in zip(range(0 if elastic else 2, 4), widths):
            poles = {}
            for v, g in zip(r['intermediate'], gamma):
                a = np.outer(d[:, f, v], d[:, v, i])
                if pol is not None:
                    a = pol[1].conj() @ a @ pol[0]
                t = a/((e[v]-e[i])-(x+1j*g*.5)/HARTREE2EV)
                poles[e[v]] = poles.get(e[v], 0.)+t
            detuning = e[f]-e[i]-loss/HARTREE2EV
            profile = w/HARTREE2EV/(detuning**2+(.5*w/HARTREE2EV)**2)
            ans[0] += weight*profile*np.sum(abs(sum(poles.values()))**2)
            ans[1] += weight*profile*sum(np.sum(abs(a)**2) for a in poles.values())
    return ans*(8*np.pi/9 if pol is None else 1.)*(ALPHA/HARTREE2EV)**4*x*max(x-loss, 0.)**3


@pytest.mark.parametrize('elastic', [False, True])
@pytest.mark.parametrize('pol', [None, POL])
@pytest.mark.parametrize('emission', [False, True])
@pytest.mark.parametrize('block', [1, 3])
def test_path_sum(elastic, pol, emission, block):
    r = _model()
    x = [53., 55., 57.]
    y = [4., 46., 47., 54.] if emission else [-.2, 7., 10., 55.]
    axis = dict(emission_ev=y) if emission else dict(loss_ev=y)
    widths = [.1, .2, .3, .4] if elastic else [.3, .4]
    gamma = [.4, .4, .2]
    s = rixs.spectrum(r, x, gamma_ev=gamma, fwhm_ev=widths, polarization=pol,
                      elastic=elastic, block_size=block, **axis)
    expected = np.array([[_reference(r, i, i-j if emission else j, elastic, pol, gamma, widths)
                          for j in y] for i in x])
    for k, key in enumerate(('total', 'direct')):
        np.testing.assert_allclose(s[key], expected[..., k], atol=1.e-20, rtol=3.e-13)
        assert s[key].min() >= 0.
    np.testing.assert_array_equal(s['interference'], s['total']-s['direct'])


def test_degenerate_intermediate_rotation_and_phases():
    r = _model()
    grid = [53., 54., 56.]
    loss = [8., 9., 10.]
    a = rixs.spectrum(r, grid, loss, **WIDTHS)
    u = np.diag(np.exp(1j*np.arange(7)*.4))
    u[4:6, 4:6] = np.array([[1., 1j], [1j, 1.]])/np.sqrt(2)
    r['dipoles'] = u.conj().T @ r['dipoles'] @ u
    b = rixs.spectrum(r, grid, loss, **WIDTHS)
    c = rixs.spectrum(r, grid, loss, direct='state', **WIDTHS)
    for key in ('total', 'direct', 'interference'):
        np.testing.assert_allclose(a[key], b[key], rtol=1.e-12)
    np.testing.assert_allclose(c['total'], b['total'], rtol=1.e-13)
    assert peak(c['direct']-b['direct']) > .01*peak(b['direct'])


def test_destructive_interference():
    r = _model()
    d = r['dipoles']
    d.fill(0.)
    # At the midpoint this choice cancels two distinct poles exactly.
    r['energies'][4:6] = 1.9
    d[0, 4, 0] = d[0, 6, 0] = d[1, 2, 4] = 1.
    d[1, 2, 6] = -(.1-.05j)/(-.1-.05j)
    r['dipoles'] = d+d.conj().transpose(0, 2, 1)
    s = rixs.spectrum(r, [2*HARTREE2EV], [.3*HARTREE2EV],
                      gamma_ev=.1*HARTREE2EV, fwhm_ev=.2)
    assert s['total'][0, 0] < 1.e-26*s['direct'][0, 0]
    assert s['interference'][0, 0] < 0.


@pytest.mark.parametrize('kw', [
    dict(incident_ev=[]), dict(incident_ev=[0]), dict(incident_ev=[1j]),
    dict(loss_ev=None), dict(loss_ev=[[1]]), dict(emission_ev=[1.]),
    dict(emission_ev=[-1.], loss_ev=None), dict(loss_ev=[np.nan]),
    dict(incident_ev=[np.inf]), dict(gamma_ev=0), dict(fwhm_ev=-.1),
    dict(gamma_ev=True), dict(fwhm_ev=np.inf), dict(gamma_ev=[.1, .2, .3]),
    dict(gamma_ev=[1.]), dict(fwhm_ev=[1., 2., 3.]), dict(polarization=[0, 1, 0]),
    dict(polarization=2*POL), dict(polarization=POL*np.nan), dict(device='other'),
    dict(block_size=True), dict(block_size=0), dict(elastic=0), dict(direct='bad')])
def test_invalid_grid(kw):
    opts = dict(incident_ev=[52.], loss_ev=[1.], **WIDTHS)
    opts.update(kw)
    with pytest.raises(ValueError):
        rixs.spectrum(_model(), **opts)


@pytest.mark.parametrize('win', [None, (0, 0, 0, -1), (1, 2, 2, 3, 0, 6),
                                 (2, 2, 0, 1, 0, 6), (0, 0, 1, 5, 0, 7),
                                 (0, 0, 1., 3, 0, 6), (0, 0, 1, 3, 7, 6)])
def test_windows(win):
    with pytest.raises(ValueError):
        rixs.analyze(_mf(), win)


def test_selection_and_guards():
    mf = _mf()
    with pytest.raises(ValueError, match='converge'):
        rixs.analyze(type(mf)(mf.mol), WIN)
    with pytest.raises(ValueError, match='intermediate'):
        rixs.analyze(mf, WIN, nroots=12)
    with pytest.raises(ValueError, match='resolve_core'):
        rixs.analyze(mf, WIN, resolve_core=True)
    with pytest.raises(MemoryError):
        rixs.analyze(mf, WIN, max_memory=.001)
    r = rixs.analyze(mf, (0, 0, 2, 3, 0, 5))
    np.testing.assert_array_equal(r['sectors'][0]['active'], [0, 2, 3, 4, 5])
    assert len(r['intermediate']) == 6 and len(r['inelastic']) == 12
    # Deliberately collapse two states of different donor character.
    r['energies'][14:16] = r['energies'][13]
    with pytest.raises(ValueError, match='ambiguous'):
        rixs._partition(r, (0, 0))


def test_contiguous_union():
    joint = rocis.matrices(_mf(), orbwin=WIN)
    single = rocis.matrices(_mf(), orbwin=(0, 3, 0, 6))
    assert joint['labels'] == single['labels']
    np.testing.assert_allclose(joint['hamiltonian'], single['hamiltonian'], atol=1.e-13)


@pytest.mark.parametrize('soc', [False, True])
def test_origin_and_elastic(soc):
    a = calculation(CASES[NH2], soc)
    b = rixs.analyze(_mf(), WIN, 17, soc_scale=float(soc), origin=[7., -2., 8.])
    x, y = [404., 419.], [0., 2.3, 12.]
    aa, bb = [rixs.spectrum(r, x, y, **WIDTHS) for r in (a, b)]
    with_zero = rixs.spectrum(a, x, y, elastic=True, **WIDTHS)
    assert np.all(with_zero['total'] > aa['total'])
    np.testing.assert_array_equal(with_zero['final'], np.arange(32))
    for key in ('total', 'direct', 'interference'):
        assert peak(aa[key]-bb[key]) < 1.e-11*peak(aa['total'])
    assert min(a['core_hole'][a['intermediate']]) > .999
    assert max(a['core_hole'][a['inelastic']]) < .001


def test_spin_sectors():
    mf = _mf('batch/ch2-001206-011')
    win = (0, 0, 1, 2, 0, 5)
    a = rixs.analyze(mf, win)
    b = rixs.analyze(mf, win, higher=3, lower=6, lower_space='core')
    c = rixs.analyze(mf, win, higher=3, lower=6, lower_space='core', soc_scale=1.)
    grid = [286., 291., 301.]
    sa, sb, sc = [rixs.spectrum(r, grid, [7., 11.], **WIDTHS) for r in (a, b, c)]
    np.testing.assert_allclose(sa['total'], sb['total'], rtol=1.e-10)
    assert peak(sc['total']-sb['total']) > 1.e-10*peak(sb['total'])


@pytest.mark.parametrize('win', [WIN, (0, 0, 2, 3, 0, 5)])
def test_determinant_operators(win):
    dims = rocis.matrices(_mf(), orbwin=win)['dimension']
    result = projection(_mf(), dims-1, orbwin=win)
    assert max(result[k] for k in ('soc', 'dipole', 'levels')) < 1.e-12


@pytest.mark.parametrize('name', [NH2, PH2, 'pilot/h2op-17-0-1', 'batch/nh2-002305-010',
                                  'batch/ch2-001206-011', 'batch/bh2-001205-011'])
def test_orca(name):
    row = audit(name, CASES[name])
    assert row['energy'] < 3.e-6 and row['soc_energy'] < 2.e-5
    assert row['nonzero'] == 0 and row['soc_nonzero'] > 0
    assert row['soc_partition'] and row['reconstructed_peak'] > 0.
    assert max(row['total'], row['direct']) < .003


@pytest.mark.parametrize('name,upper,lower', [
    ('batch/bh2-001205-', 12, 6), ('batch/nh2-001406-', 20, 0)])
def test_driver_difference(name, upper, lower):
    hs, gs = [CASES[name+suffix] for suffix in ('011', '111')]
    np.testing.assert_allclose(hs['roots'], gs['roots'], atol=1.e-8, rtol=0.)
    line = determinant_line(hs, upper, lower)
    assert line['error'] < 1.e-12
    v = upper-hs['final']-1
    norms = [np.linalg.norm(row['emit'][lower-1][v] if lower else row['absorb'][v])
             for row in (hs, gs)]
    assert abs(line['moment']-norms[0]) < 1.e-5
    assert abs(line['moment']-norms[1]) > 8.e-4
    assert audit(name+'011', hs)['total'] < .0003
    assert audit(name+'111', gs)['total'] > .01


def test_soc_partition_difference():
    row = CASES['batch/sh-245709-011']
    r = calculation(row, soc=True)
    assert row['soc_intermediate'] == 20
    np.testing.assert_array_equal(r['intermediate'], np.arange(20, 38))
    assert max(r['core_hole'][18:20]) < 1.e-6
    assert min(r['core_hole'][20:]) > .999
