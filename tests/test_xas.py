"""Core-window response, independent full-space projections and line areas."""
import copy

import numpy as np
import pytest
from pyscf import tdscf
from pyscf.data.nist import HARTREE2EV

from benchmarks.xas import CASES, deviations, reference, response
from electrolites import xas


@pytest.mark.parametrize('name', [
    'water-o-rhf-tda', 'water-o-rhf-td', 'h2co-c-rhf-td',
    'h2co-o-pbe-td', 'h2co-oc-pbe0-tda', 'water-o-pbe0-td',
])
def test_orca_sticks(name):
    ref = CASES[name]
    mf = reference(name)
    dm = mf.make_rdm1()
    td = response(mf, ref)
    r = xas.analyze(td, ref['window'])
    assert td.xy is None and td.frozen is None
    np.testing.assert_array_equal(mf.make_rdm1(), dm)
    assert r['tda'] == ref['tda'] and r['backend'] == 'cpu'
    assert max(r['root_residual']) < 1e-9
    np.testing.assert_allclose(r['donor_weight'].sum(axis=1), 1., rtol=0, atol=1e-13)
    np.testing.assert_array_equal(r['energy_ev'], HARTREE2EV*r['energy'])
    err = deviations(r, ref)
    hf = ref['xc'] == 'rhf'
    assert err['energy'] < (1e-8 if hf else 5e-6)
    assert max(err['f_length'], err['f_velocity']) < (1e-8 if hf else 1e-6)
    assert err['dipole'] < (5e-8 if hf else 2e-6)
    assert err['velocity'] < (4e-7 if hf else 3e-5)


@pytest.mark.parametrize('tda', [True, False])
def test_projection_against_full_matrices(tda):
    # Form all conventional RHF response integrals first. Project the
    # full A,B matrices independently, including a non-LUMO first virtual.
    mf = reference('h2co-oc-rhf-td')
    td = mf.TDA() if tda else mf.TDHF()
    td.set(nstates=6, conv_tol=1e-10)
    result = xas.analyze(td, (0, 1, 9, 11), origin=[2., -3., 9.])
    a, b = tdscf.rhf.get_ab(mf)
    no, nv = a.shape[:2]
    sel = np.arange(no*nv).reshape(no, nv)[:2, 9-no:12-no].ravel()
    a, b = [mat.reshape(no*nv, no*nv)[np.ix_(sel, sel)] for mat in (a, b)]
    if tda:
        b[:] = 0
    w, u = np.linalg.eig(np.block([[a, b], [-b, -a]]))
    assert np.isreal(w).all() and np.isreal(u).all()
    idx = np.argsort(w)[-6:]
    np.testing.assert_allclose(result['energy'], w[idx], atol=1e-10, rtol=0)
    xy = []
    for z in u[:, idx].T:
        x, y = np.split(z, 2)
        norm = np.sqrt(2*(x@x-y@y))
        padded = np.zeros((2, no*nv))
        padded[:, sel] = np.array([x, y])/norm
        xy.append(tuple(padded.reshape(2, no, nv)))
    expected = dict(energy=w[idx], dipole=td.transition_dipole(xy=xy),
                    velocity=td.transition_velocity_dipole(xy=xy))
    for gauge in ('length', 'velocity'):
        expected['f_'+gauge] = td.oscillator_strength(e=w[idx], xy=xy, gauge=gauge)
    assert max(deviations(result, expected).values()) < 1e-10
    assert set(result['donor_weight'].argmax(axis=1)) == {0, 1}


def test_spectrum():
    r = dict(energy_ev=np.array([305., 310.]), f_length=[.1, .2], f_velocity=[.3, .1])
    grid = np.linspace(300, 320, 20001)
    for gauge in ('length', 'velocity'):
        y = xas.spectrum(r, grid, fwhm_ev=.8, shift_ev=2., gauge=gauge)
        f = r['f_'+gauge]
        assert grid[y.argmax()] == pytest.approx(2.+r['energy_ev'][np.argmax(f)])
        assert np.trapezoid(y, grid) == pytest.approx(sum(f), abs=1e-12)
        assert y[7400]/y[7000] == pytest.approx(.5, abs=1e-12)
    np.testing.assert_array_equal(r['energy_ev'], [305., 310.])
    for kw in [dict(fwhm_ev=0), dict(gauge='unknown'), dict(shift_ev=np.nan)]:
        with pytest.raises(ValueError):
            xas.spectrum(r, grid, **kw)


def test_input_checks():
    mf = reference('water-o-rhf-tda')
    td = mf.TDA().set(nstates=3)
    for win in [(), (True, 0, -1, -1), (0, 1, 2, -1), (1, 0, -1, -1),
                (0, 5, -1, -1), (0, 0, -1, 24), (-1, -1, -1, -1)]:
        with pytest.raises(ValueError):
            xas.analyze(td, win)
    win = (0, 0, -1, -1)
    with pytest.raises(ValueError, match='root count'):
        xas.analyze(td, (0, 0, 5, 6))
    with pytest.raises(ValueError, match='residual'):
        xas.analyze(td, win, root_tol=1e-25)
    with pytest.raises(ValueError, match='origin'):
        xas.analyze(td, win, origin=[0, np.nan, 0])
    with pytest.raises(ValueError, match='fresh'):
        xas.analyze(copy.copy(td).set(frozen=1), win)
    with pytest.raises(NotImplementedError, match='singlet'):
        xas.analyze(copy.copy(td).set(singlet=False), win)
    with pytest.raises(NotImplementedError, match='conventional'):
        xas.analyze(mf.density_fit().TDA(), win)
