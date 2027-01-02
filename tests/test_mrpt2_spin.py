"""Spin blocks on matched CAS spaces, including odd spectator-core parity."""

from copy import copy
from math import comb

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import gto, mcscf, scf

from benchmarks import fic_mrci_transitions as ci
from benchmarks.mrpt2_spin import ORDERS, check
from benchmarks.mrpt2_transitions import MODELS, solve
from electrolites import caspt2_gpu as C
from electrolites import mrpt2_ref as det
from electrolites import mrpt2_spin as spin
from electrolites import nevpt2_density as N
from electrolites.fic_nevpt2_gpu import FICNEVPT2
from electrolites.isc.soc import _tdm_blocks


def _gpu():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


@pytest.mark.parametrize('name, model, fit, index', [
    ('lih', 'caspt2', False, 1), ('beh2', 'caspt2', True, 1), ('water', 'caspt2', False, 1),
    ('beh2', 'caspt2-k', False, None), ('water', 'caspt2-k', True, None),
    ('water', 'fic', False, None), ('lih', 'sc', True, None), ('water', 'sc', False, None),
])
def test_contracted_properties(name, model, fit, index):
    options = None if index is None else MODELS[name][index]
    roots, _, z, h, errors = check(name, fit, model, probe=True, options=options)
    assert np.max(errors) < 1.e-9, errors
    assert np.max(abs(h)) > 1.e-7
    kind = 'sc' if model == 'sc' else 'fic'
    for bra, ket in ((roots[1], roots[0]), (roots[2], roots[0])):
        d = spin.transition(bra, ket, kind=kind)
        opts = {} if model == 'caspt2-k' else dict(kind=kind)
        full = bra.transition(ket, **opts)
        assert_allclose(d.spin_blocks(), full.spin_blocks(), atol=1.e-10, rtol=0.)
        assert_allclose(d.dipole(), full.dipole(), atol=1.e-10, rtol=0.)
        if bra is roots[2]:
            assert_allclose(d.one_body(1j*z, ao_repr=True, spin=True), h[2, 0],
                            atol=1.e-12, rtol=0.)
    if name == 'water':
        pair = roots[2], roots[0]
        values = [spin.somf_block(*pair, z, kind=kind, order=o) for o in ORDERS]
        assert all(np.max(abs(x-y)) > 1.e-11 for x, y in zip(values, values[1:]))


@pytest.mark.skipif(not _gpu(), reason='requires CUDA')
@pytest.mark.parametrize('name, model, fit', [
    ('beh2', 'caspt2', True), ('water', 'caspt2-k', False),
    ('lih', 'fic', False), ('water', 'sc', True),
])
def test_gpu(name, model, fit):
    *_, errors = check(name, fit, model, 'gpu', probe=True)
    assert np.max(errors) < 1.e-9, errors


def _draw(rng, dims, ne):
    """Spin-general random column and explicit vector in the full MO basis."""
    n, c, a = sum(dims.values()), dims['c'], dims['a']
    x = rng.normal(size=tuple(comb(a, k) for k in ne))
    x /= np.linalg.norm(x)
    ca, nelec = det.embed_ci(x, c, a, ne, n)
    sp = det.FullSpace(n, nelec)
    first, raw = np.zeros_like(ca), {}
    shifts = dict(zip('ijtuvab', [0, 0, c, c, c, c+a, c+a]))
    for label, (pq, rs, axes) in N.CLASSES.items():
        coeff = raw[label] = .01*rng.normal(size=C._shape(label, dims))
        for indices in np.ndindex(coeff.shape):
            mapping = {k: shifts[k]+i for k, i in zip(axes, indices)}
            p, q, r, s = [mapping[k] for k in pq+rs]
            first += coeff[indices]*sp.apply(p, q, sp.apply(r, s, ca))
    norm = np.vdot(first, first)
    return spin._Column(x, ne, raw, norm), (ca+first)/np.sqrt(1.+norm), nelec


@pytest.mark.parametrize('nc, a, nv, left, right', [
    (1, 3, 2, (1, 2), (1, 2)), (2, 3, 1, (2, 1), (1, 2)),
    (1, 3, 2, (1, 2), (2, 1)), (1, 3, 2, (2, 0), (0, 2)),
    (0, 2, 2, (1, 0), (0, 1)), (2, 2, 0, (1, 1), (1, 1)),
])
def test_all_raw_classes(nc, a, nv, left, right):
    rng = np.random.default_rng(87)
    dims = dict(c=nc, a=a, v=nv)
    bra, vb, nb = _draw(rng, dims, left)
    ket, vk, nk = _draw(rng, dims, right)
    overlap, g = spin._pair(dims, np, bra, ket, 'full')
    expected = np.zeros_like(g)
    for key, block in _tdm_blocks(vb, nb, vk, nk, sum(dims.values())).items():
        expected[key] = block
    assert abs(overlap-(np.vdot(vb, vk) if nb == nk else 0.)) < 1.e-12
    assert_allclose(g, expected, atol=1.e-12, rtol=0.)


def test_no_external_determinants():
    mol = gto.M(atom=ci.CASES['water'][0], basis='6-31g', verbose=0)
    mf = scf.RHF(mol).run()
    mc = mcscf.CASCI(mf, 3, 4).run()
    p = FICNEVPT2(mc, backend='cpu', nfrozen=1)
    p.h_class = 'store'
    p.kernel()
    assert comb(mol.nao, 5)**2 > 1_000_000
    with pytest.raises(MemoryError, match='max_memory'):
        p.transition(p, max_memory=8.)
    for kind in ('fic', 'sc'):
        d = spin.transition(p, p, kind=kind, max_memory=8.)
        ref = N.density(p, kind)
        assert_allclose(d.spin_blocks(True)[[0, 1], [0, 1]], ref.dm1s_ao, atol=1.e-10, rtol=0.)


def test_limits():
    x, _, y = ci.references('lih', False)
    a, t = [solve(c, 'caspt2', dict(shift=.2)) for c in (x, y)]
    with pytest.raises(ValueError, match='spaces must match'):
        spin.transition(a, t)
    with pytest.raises(ValueError, match='method'):
        spin.transition(a, solve(x, 'fic', {}))
    with pytest.raises(ValueError, match='order'):
        spin.transition(a, a, order='other')
    with pytest.raises(ValueError, match='FICNEVPT2'):
        spin.transition(a, a, kind='sc')
    for value, error in [(1.e-12, MemoryError), (np.inf, ValueError), (True, ValueError)]:
        with pytest.raises(error, match='max_memory'):
            spin.transition(a, a, max_memory=value)
    with pytest.raises(ValueError, match='antisymmetric'):
        spin.somf_block(a, a, np.ones((3, a.mol.nao, a.mol.nao)))
    changed = copy(a)
    changed.shift = .3
    with pytest.raises(ValueError, match='current settings'):
        spin.transition(a, changed)
    streamed = solve(x, 'caspt2', dict(h_class='blocks'))
    assert spin.transition(a, streamed, order='reference').overlap > .9999
    with pytest.raises(ValueError, match='store'):
        spin.transition(a, streamed)

def test_same_spin_with_three_projections():
    from benchmarks.fic_mrci_response import Comparison
    from benchmarks.mrpt2_transitions import _state

    mf = ci.references('lih', False, False)[0].mc._scf
    mc = mcscf.CASCI(mf, 3, (2, 0))
    mc.fcisolver.nroots = 2
    mc.canonicalization = False
    mc.kernel(mf.mo_coeff)
    roots, columns = [], []
    options = dict(shift=.2, imag_shift=.1)
    for i in (0, 1):
        ctrl = Comparison(mc, root=i, nfrozen=0)
        roots.append(solve(ctrl, 'caspt2', options))
        top = _state(ctrl, 'caspt2', options).state
        middle = ci._lower(top, mf.mol.nao)
        columns.extend((top, middle, ci._lower(middle, mf.mol.nao)))
    z = np.random.default_rng(9).normal(size=(3, mf.mol.nao, mf.mol.nao))
    z = (z-z.swapaxes(1, 2))*1.e-4
    exact = ci.operators(mf, columns, z)[0][:3, 3:]
    actual = spin.somf_block(*roots, z)
    assert np.max(abs(exact)) > 1.e-6
    assert_allclose(actual, exact, atol=1.e-12, rtol=0.)
    assert_allclose(spin.somf_block(*roots[::-1], z), actual.conj().T, atol=1.e-12, rtol=0.)


def test_spin_purity_required_only_for_multiplet():
    x = ci.references('lih', False, False)[0]
    s = solve(x, 'fic', {})
    mixed = copy(s)
    mixed.ci = np.array([[0., 1.], [0., 0.]])
    d = spin.transition(s, mixed, order='reference')
    assert np.isfinite(d.spin_blocks()).all()
    with pytest.raises(ValueError, match='highest-weight'):
        spin.somf_block(s, mixed, np.zeros((3, s.mol.nao, s.mol.nao)), order='reference')
