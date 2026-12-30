"""Device-free tests of the relaxed SF density and population algebra."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks import ueom_sf_relaxed as bench
from electrolites import ueom_sf_grad, ueom_sf_relaxed as sf


def _model(delta, *, exchange=False):
    """Prescribe two density pairs in one orthonormal basis, rotate only beta."""
    mol = bench.grad.molecule('h2')
    s = mol.intor_symmetric('int1e_ovlp')
    c = np.linalg.inv(np.linalg.cholesky(s)).T
    u = np.array([[.8, -.6], [.6, .8]])
    if exchange:
        g = np.array([np.diag([1., 0.]), np.diag([0., 1.])])
    else:
        # Include signed response occupations outside the interval [0, 1].
        g = np.array([[[1.03, -.01], [-.01, -.03]], [[.42, .1], [.1, .58]]])
    e = np.array([np.eye(2), np.zeros((2, 2))])[::delta]

    def rotate(d):
        return d[0], u.T @ d[1] @ u

    r = ueom_sf_grad.Result(1, delta, .4, -1., None, rotate(e), 0., .1, 1e-12, 1e-11)
    state, = sf._states(mol, [c, c@u], rotate(g), 0., [r])
    assert_allclose(state.ground, c @ g @ c.T, atol=2e-14)
    assert_allclose(state.excited, c @ e @ c.T, atol=2e-14)
    assert_allclose(state.difference, c @ (e-g) @ c.T, atol=2e-14)
    return state, s, e-g


@pytest.mark.parametrize('delta', [-1, 1])
@pytest.mark.parametrize('resolved', [False, True])
def test_density(delta, resolved):
    state, s, change = _model(delta)
    c = state.mo_coeff
    assert_allclose(c @ state.difference_mo @ c.transpose(0, 2, 1), state.difference, atol=2e-14)
    assert_allclose(np.einsum('sij,ji->s', state.difference, s), [delta, -delta], atol=2e-14)
    assert not hasattr(state, 'nto')
    assert not state.ground.flags.writeable
    ndo = state.ndo(spin_resolved=resolved)
    w, v = ndo
    assert_allclose(w, np.linalg.eigvalsh(change if resolved else change.sum(axis=0)), atol=2e-14)
    ident = v.swapaxes(-1, -2) @ s @ v
    assert_allclose(ident, np.broadcast_to(np.eye(2), ident.shape), atol=2e-14)
    pos, neg = ndo.split()
    assert np.linalg.eigvalsh(pos).min() > -1e-14
    assert np.linalg.eigvalsh(neg).min() > -1e-14
    d = state.difference
    assert_allclose(pos-neg, d if resolved else d.sum(axis=0), atol=2e-14)

    tab = state.analyze(methods=bench.METHODS, spin_resolved=resolved, block_size=1139)
    assert tab['density'] == 'relaxed' and tab['delta_ms'] == delta
    assert_allclose(tab['weight'], .5*abs(w).sum(), atol=2e-14)
    for method, v in zip(bench.METHODS, bench.operators(state.mol, 0)):
        t = tab[method]
        assert_allclose(t['ground_populations'][:, 0], np.einsum('sij,ij->s', state.ground, v),
                        atol=1e-12, rtol=0)
        assert_allclose(t['populations'][:, 0], np.einsum('sij,ij->s', state.excited, v),
                        atol=1e-12, rtol=0)
        assert_allclose(t['delta_populations'], t['populations']-t['ground_populations'])
        assert_allclose(t['delta_charges'], t['charges']-t['ground_charges'], atol=2e-14)
        assert_allclose(t['delta_charges'], t['detachment']-t['attachment'], atol=2e-14)
        assert_allclose(t['delta_spin'], t['spin']-t['ground_spin'], atol=2e-14)
        tol = 1e-5 if method == 'hirshfeld' else 2e-14
        assert_allclose(t['ground_population_error'], 0., atol=tol)
        assert_allclose(t['population_error'], 0., atol=tol)
        assert_allclose(t['delta_charges'].sum(), 0., atol=tol)
        assert_allclose(t['delta_spin'].sum(), 2*delta, atol=tol, rtol=0)
        for key in ('attachment', 'detachment'):
            assert_allclose(t[key].sum(), tab['weight'], atol=tol, rtol=0)
        if resolved:
            assert_allclose(t['delta_spin'], t['attachment_spin']-t['detachment_spin'], atol=2e-14)
            assert_allclose(t['delta_populations'], t['attachment_by_spin']-t['detachment_by_spin'],
                            atol=2e-14)
        else:
            assert 'attachment_spin' not in t
    assert tab['hirshfeld']['proatoms'] == 'orca7'


@pytest.mark.parametrize('delta', [-1, 1])
def test_pure_spin_transfer(delta):
    state, _, _ = _model(delta, exchange=True)
    total = state.analyze()
    split = state.analyze(spin_resolved=True)
    assert_allclose(total['weight'], 0., atol=2e-14)
    assert_allclose(split['weight'], 1., atol=2e-14)
    for method in ('mulliken', 'lowdin'):
        assert_allclose(total[method]['delta_charges'], 0., atol=2e-14)
        assert_allclose(total[method]['delta_spin'], split[method]['delta_spin'])
        assert_allclose(split[method]['delta_spin'].sum(), 2*delta)


def test_quadrature_is_not_renormalized():
    state, _, _ = _model(-1)
    grid = SimpleNamespace(coords=state.mol.atom_coords(), weights=np.full(2, .1))
    t = state.analyze(methods='hirshfeld', proatoms='spherical_hf', grids=grid,
                      block_size=1)['hirshfeld']
    assert t['proatoms'] == 'spherical_hf'
    assert t['population_error'][1] < -1.
    assert_allclose(t['ground_population_error'], t['ground_populations'].sum(axis=1)-1)
    assert_allclose(t['population_error'], t['populations'].sum(axis=1)-[0, 2])
    assert_allclose(t['delta_charges'], t['detachment']-t['attachment'], atol=2e-14)


def test_guards():
    state, s, _ = _model(1)
    c, d = state.mo_coeff, state.ground_mo
    with pytest.raises(ValueError, match='orthonormal'):
        sf._states(state.mol, c*1.01, d, 0., [])
    with pytest.raises(RuntimeError, match='populations'):
        sf._matrices(c, s, d, [0, 2])
    with pytest.raises(RuntimeError, match='populations'):
        sf._matrices(c, s*2, d, [1, 1])
    for bad in (d[:, :1], d.astype(complex), d+np.nan, d+np.triu(np.ones((2, 2)), 1)):
        with pytest.raises(RuntimeError, match='symmetric'):
            sf._matrices(c, s, bad, [1, 1])
    with pytest.raises(ValueError, match='spin_resolved'):
        state.ndo(spin_resolved=1)
    with pytest.raises(ValueError, match='choose'):
        state.analyze(methods='unknown')
    for indices in ((), (0, 0), (-1,), (True,), (1.2,)):
        with pytest.raises(ValueError):
            sf.solve(None, indices)
    for delta in (True, 0, -2, None):
        with pytest.raises(ValueError, match='delta_ms'):
            sf.solve(None, delta_ms=delta)
    with pytest.raises(ValueError, match='finite'):
        sf.solve(None, gap_tol=np.inf)
    with pytest.raises(TypeError, match='SpinFlipPairs'):
        sf.from_pairs(None, None)


def test_field_archive():
    data = Path(bench.__file__).parent / 'data'
    grad = json.loads((data / 'ueom_sf_grad_pyscf.json').read_text())
    rows = json.loads((data / 'ueom_sf_relaxed_pyscf.json').read_text())
    assert set(rows) == set(bench.ATOMS)
    for case, row in rows.items():
        assert row['atom'] == bench.ATOMS[case] and tuple(row['methods']) == bench.METHODS
        assert_allclose(row['energies'][1:], grad[case]['energy'], atol=2e-10, rtol=0)
        energies = np.asarray(row['samples']).reshape(6, 4, 3)
        # Interpolate the zero-field energy independently in every stencil.
        center = np.einsum('k,ikj->ij', [-1., 4., 4., -1.], energies)/6
        assert_allclose(center-row['energies'], 0., atol=2e-10)
        if case == 'h2':
            values = bench._stencil(row['samples'], row['step'])
            expected = np.tile([[.5, .5], [0., 1.], [1., 0.]], (1, 3))
            assert_allclose(values, expected, atol=5e-9, rtol=0)
