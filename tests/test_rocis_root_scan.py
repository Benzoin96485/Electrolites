"""SOC root selection, thermal spectra and reuse of the mixed parent."""
from functools import lru_cache
import json

import numpy as np
import pytest

from benchmarks.rocis import _solve_scf, reference
from benchmarks.rocis_dft_orca import options, reference as dft_reference, roks
from benchmarks.rocis_lower import DATA as DFT
from benchmarks.rocis_soc import DATA, projection
from electrolites import _rocis_matrix, rocis, rocis_convergence, rocis_rixs, rocis_soc


def _sodium():
    deck = json.loads(DATA.read_text())['single/na-exact-hs']['input']
    return _solve_scf(deck.split('* xyz ')[1], deck.split()[2])


@lru_cache(None)
def _atom():
    return rocis_soc.l_edge(_sodium(), (2, 4), acceptor_stop=5, method='1e')


def _grid(parent):
    start, end = min(parent['energy_ev']), max(parent['energy_ev'])
    return np.linspace(start-2., end+2., 1103)


@pytest.mark.parametrize('s', [2, 3, 4, 5])
def test_core_spin_sum(s):
    # One virtual and three core donors. Switch off SOC outside the
    # donors so the virtual acceptor cannot couple to the other pairs.
    occ = np.array([2]*3+[1]*s+[0])
    rng = np.random.default_rng(42)
    z = np.zeros((3, len(occ), len(occ)))
    z[:, :3, :3] = rng.normal(size=(3, 3, 3))
    z -= z.transpose(0, 2, 1).copy()
    norm = np.vdot(z, z)
    sectors = {}
    for change in (0, -1):
        spec = rocis.space(occ, (0, 2, 3, -1), None, change, 4000, 'contracted')
        dets, u, labels = rocis.basis(spec)
        orbitals, weights, singles, _ = _rocis_matrix.links(dets, spec['occupation'])
        sectors[change] = dict(energy=np.zeros(len(labels)), spin=spec['spin']/2,
                               coeff=u, determinants=dets,
                               links=(orbitals % len(occ), weights, singles))
    labels, soc, _ = rocis_soc.operators(sectors, z, np.zeros_like(z))
    # Contracted virtual pairs come last in the lower-spin block.
    first = (s+1)*len(sectors[0]['energy'])
    assert len(labels) == first+3*(s+1)*(s-1)
    virtual = slice(-3*(s-1), None)
    # One spin-1/2 hole. Its mean squared Cartesian component is 1/4.
    total = np.linalg.norm(soc[virtual])**2/norm
    assert total == pytest.approx((s-1)/4, abs=1.e-12)
    # Within J=S-1 the core spin projects to -J/(2S).
    diagonal = np.linalg.norm(soc[virtual, first:])**2/norm
    assert diagonal == pytest.approx((s-1)*(s-2)/(12*s), abs=1.e-12)


def test_explicit_m_components():
    mf = reference('pilot/ch2-hs')
    check = projection(mf, None, 1, 3, lower_space='contracted', orbwin=(0, 0, 3, 5))
    assert check['soc'] < 1.e-12
    assert max(check['dipole'], check['levels']) < 1.e-11


def test_boundary_chain():
    energy = np.array([0., .1, .100000008, .100000016, .3, .4])
    with pytest.raises(ValueError, match='degenerate multiplet'):
        rocis._root_boundary(energy, 2, 1., False)
    assert rocis._root_boundary(energy, 2, 1., True) == 4
    assert rocis._root_boundary(energy, 4, 1., True) == 4
    assert rocis._root_boundary(energy[:4], 2, 1., True) == 4


def test_sodium_and_budget(monkeypatch):
    mf, full = _sodium(), _atom()
    opts = dict(acceptor_stop=5, method='1e', nroots=1)
    with pytest.raises(ValueError, match='degenerate multiplet'):
        rocis_soc.l_edge(mf, (2, 4), **opts)
    expanded = rocis_soc.l_edge(mf, (2, 4), **opts, complete_multiplets=True)
    assert expanded['sectors'][0]['requested_roots'] == 1
    assert expanded['sectors'][0]['retained_roots'] == 3
    assert expanded['workspace_mb'] == pytest.approx(full['workspace_mb'])
    np.testing.assert_allclose(expanded['energies'], full['energies'], atol=1.e-13)
    # With the original request this budget passes. Extension must be
    # charged before allocating the matrix or constructing SOMF.
    monkeypatch.setattr(rocis_soc, '_integrals', lambda *a: pytest.fail('late guard'))
    with pytest.raises(MemoryError, match='complete multiplets'):
        rocis_soc.l_edge(mf, (2, 4), **opts, complete_multiplets=True,
                         max_memory=full['workspace_mb']-.001)


def test_simultaneous_completion():
    deck = json.loads(DFT.read_text())['full/n-b3-K-d']['input']
    mf = roks(dft_reference(deck))
    opts = options(deck, len(mf.mo_occ))
    opts.pop('classes')
    opts.update(lower_space='contracted', method='1e')
    with pytest.raises(ValueError, match='degenerate multiplet'):
        rocis_soc.analyze(mf, 3, lower=1, **opts)
    full = rocis_soc.analyze(mf, 3, lower=3, **opts)
    auto = rocis_soc.analyze(mf, 2, lower=1, complete_multiplets=True, **opts)
    assert auto['sectors'][0]['retained_roots'] == auto['sectors'][-1]['retained_roots'] == 3
    np.testing.assert_allclose(auto['energies'], full['energies'], atol=1.e-13)
    pt = rocis_convergence.soc(full, [(2, 0, 1)], _grid(full))['points'][0]
    assert pt['retained'] == (3, 0, 3)
    assert pt['l1'] < 1.e-11


def test_cutoff_policy():
    full = _atom()
    grid = _grid(full)
    with pytest.raises(ValueError, match='splits a degenerate'):
        rocis_convergence.soc(full, [(2, 0, 0)], grid, complete_multiplets=False)
    scan = rocis_convergence.soc(full, [(1, 0, 0), (2, 0, 0), (None, 0, 0)], grid)
    for row in scan['points']:
        assert row['retained'] == (3, 0, 0)
        assert row['relative_l1'] < 1.e-12
        np.testing.assert_allclose(row['initial_overlap'], 1., atol=1.e-13)


@pytest.mark.parametrize('temperature', [0., 10., 300.])
@pytest.mark.parametrize('scale', [0., 1.])
def test_scan_matches_separate_solves(temperature, scale, monkeypatch):
    mf = reference('pilot/ch2-hs')
    opts = dict(lower_space='complete', temperature=temperature, soc_scale=scale)
    counts = [(1, 0, 0), (3, 1, 0), (3, 0, 2), (4, 2, 2), (6, 3, 3)]
    direct = [rocis_soc.analyze(mf, n, higher=hi, lower=lo, **opts) for n, hi, lo in counts]
    parent = direct[-1]
    grid = _grid(parent)
    monkeypatch.setattr(rocis, '_prepare', lambda *a, **kw: pytest.fail('rebuilt CI'))
    monkeypatch.setattr(rocis_soc, '_integrals', lambda *a: pytest.fail('rebuilt SOC'))
    scan = rocis_convergence.soc(parent, counts, grid, fwhm_ev=.41)
    for pt, exact in zip(scan['points'], direct):
        np.testing.assert_allclose(pt['energies'], exact['energies'], atol=2.e-12, rtol=0)
        np.testing.assert_allclose(pt['populations'], exact['populations'], atol=1.e-9)
        assert min(pt['level_shift']) >= -1.e-10
        assert pt['f_sum'] == pytest.approx(sum(exact['f_length']), abs=2.e-11)
        spectrum = rocis_soc.spectrum(exact, grid, fwhm_ev=.41)
        np.testing.assert_allclose(pt['profile'], spectrum, atol=2.e-11, rtol=1.e-9)
        dev = abs(spectrum-scan['reference'])
        assert pt['l1'] == pytest.approx(.5*np.diff(grid) @ (dev[1:]+dev[:-1]), abs=1.e-10)
        if not scale:
            np.testing.assert_allclose(pt['initial_overlap'], 1., atol=1.e-13)
    assert scan['points'][-1]['relative_l1'] < 1.e-10


def test_rotated_mixed_states():
    parent = _atom()
    rng = np.random.default_rng(163)
    n = len(parent['energies'])
    # The parent dipole is stored in the mixed basis. Rotate that basis
    # coherently inside each degenerate group, including complex phases.
    u = np.eye(n, dtype=complex)
    for j in np.split(np.arange(n), 1+np.flatnonzero(np.diff(parent['energies']) > 1.e-10)):
        size = (len(j), len(j))
        u[np.ix_(j, j)] = np.linalg.qr(rng.normal(size=size)+1j*rng.normal(size=size))[0]
    changed = dict(parent, vectors=parent['vectors'] @ u,
                   dipoles=u.conj().T @ parent['dipoles'] @ u)
    result = rocis_convergence.soc(changed, [(2, 0, 0)], _grid(parent))['points'][0]
    assert result['relative_l1'] < 1.e-11
    np.testing.assert_allclose(result['initial_overlap'], 1., atol=1.e-13)


def test_pno_rixs():
    mf = roks(dft_reference(json.loads(DFT.read_text())['full/ch2a-b3-K-d']['input']))
    opts = dict(orbwin=(0, 0, 1, 1, 3, 7), lower_space='contracted',
                dftcis='default', pno=rocis.CorePNO(core=(0,), cutoff=0., project_dft=True),
                soc_scale=1., complete_multiplets=True)
    parent = rocis_rixs.analyze(mf, higher=6, lower=10, **opts)
    direct = rocis_rixs.analyze(mf, higher=2, lower=4, **opts)
    grid = _grid(parent)
    row = rocis_convergence.soc(parent, [(None, 2, 4)], grid)['points'][0]
    np.testing.assert_allclose(row['profile'], rocis_soc.spectrum(direct, grid), atol=1.e-11)


@pytest.mark.parametrize('counts', [[], [(0, 0, 0)], [(1, True, 0)], [(2, 0)], [(2, 1, 0)],
                                    [(2, 0, 1)], [(4, 0, 0)], [(1, 0, -1)]])
def test_counts(counts):
    with pytest.raises(ValueError):
        rocis_convergence.soc(_atom(), counts, [1., 2.])


@pytest.mark.parametrize('grid', [[], [1.], [1., 1.], [1., 0.], [1., np.nan], [1j, 2.], [[1., 2.]]])
def test_grid(grid):
    with pytest.raises(ValueError, match='grid'):
        rocis_convergence.soc(_atom(), [(2, 0, 0)], grid)


def test_limits():
    with pytest.raises(ValueError, match='complete_multiplets'):
        rocis_soc.analyze(_sodium(), 1, complete_multiplets='yes')
    with pytest.raises(ValueError, match='parent'):
        rocis_convergence.soc({}, [(2, 0, 0)], [1., 2.])
    parent = _atom()
    args = parent, [(2, 0, 0)], [-8., -7.]
    with pytest.raises(MemoryError):
        rocis_convergence.soc(*args, max_memory=.001)
    for opts in (dict(fwhm_ev=0.), dict(complete_multiplets=1), dict(device='bad')):
        with pytest.raises(ValueError):
            rocis_convergence.soc(*args, **opts)
    zero = rocis_convergence.soc(*args)['points'][0]
    assert zero['l1'] == 0. and zero['relative_l1'] is None
