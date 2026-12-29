"""Pair-only STEOM, including explicit determinants and omitted-space checks."""
from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from pyscf.cc import dfccsd

from electrolites import local_eom as le, local_eom_pair as pair
from electrolites import local_steom as local, local_steom_pair as neutral, steom
from electrolites._local_eom_pno import _reference_ov
import test_local_eom
from test_local_eom import _dlpno
import test_local_eom_pair
from test_local_eom_pair import _random_space
from test_local_steom import _terms
import test_steom
from test_steom import normal_exponential

# Reuse the module-scoped pytest fixtures.
water = test_local_eom.water
solver = test_local_eom_pair.solver
refs = test_local_eom_pair.refs
fock_space = test_steom.fock_space


def _exact(c):
    """Exact three-index Coulomb factors, bypassing the DLPNO builder."""
    fit = dfccsd.DFCCSD(c._scf)
    eri = c.mol.intor('int2e', aosym='s4')
    fit.with_df._cderi = np.ascontiguousarray(np.linalg.cholesky(eri).T)
    eris, ov = _reference_ov(fit)
    no, nv = c.t1.shape
    mask = np.ones((no, no), bool)
    blocks = (np.eye(nv),)*(no*no)
    t = tuple(c.t2.reshape(-1, nv, nv))
    return pair.PairReference(fit, np.eye(no), blocks, t, c.t1, mask, mask, 'zero',
                              c.e_tot, c.e_tot, eris.fock, ov)


def test_determinants(fock_space):
    """Independent 256 determinant H4, projected IP/EA, exact normal ordering."""
    c, a, hbar, ref = fock_space
    no, nv = c.t1.shape
    source = _exact(c)
    assert_allclose(source._energy(), c.e_tot, atol=1e-11, rtol=0)
    ip, ea = [[0], [0, 1], [0, 1], [1]], [[0], [0, 1]]
    spaces = [le.LocalSpace(sec, np.eye(no), tuple(np.eye(nv)[:, p] for p in allowed))
              for sec, allowed in (('IP', ip), ('EA', ea))]
    model = neutral.prepare(source, active=(1, 1), spaces=spaces, charged_solver='dense',
                            min_singles=0., conv_tol=1e-10)
    holes, parts = [2, 3], [4, 5]
    terms = _terms(a, hbar, ref, no, holes, model.ip.charged.energies, ip, True)
    terms += _terms(a, hbar, ref, no, parts, model.ea.charged.energies, ea, False)
    x = normal_exponential(terms, len(ref))
    label = [(i, b) for i in range(2*no) for b in range(2*no, len(a))]
    s = np.column_stack([a[b].T @ a[i] @ ref for i, b in label])
    pm = np.diag([float(i in holes and b in parts) for i, b in label])
    outer = np.eye(len(ref))-s @ s.T
    matrices = {'steom': s.T @ np.linalg.solve(x, hbar @ x @ s),
                'ih-fsmr': s.T @ hbar @ (s+outer @ x @ s @ pm)}
    for method, matrix in matrices.items():
        w = np.linalg.eigvals(matrix)-ref @ hbar @ ref
        assert np.max(abs(w.imag)) < 1e-10
        one = model.solve(no*nv, method=method).energies
        three = model.solve(no*nv, method=method, triplet=True).energies
        assert_allclose(np.sort(w.real), np.sort(np.r_[one, np.repeat(three, 3)]),
                        atol=1e-10, rtol=0)


@pytest.mark.parametrize('pick', [False, True])
def test_cvs(fock_space, pick):
    c = fock_space[0]
    source = _exact(c)
    kw = dict(active=(1, 2) if pick else None, core=0, nroots=2, conv_tol=1e-10, min_singles=0.)
    model = neutral.prepare(source, **kw)
    target = steom.prepare(c, **kw)
    for valence in (False, True):
        for triplet in (False, True):
            x = model.solve(2, valence=valence, triplet=triplet)
            y = target.solve(2, valence=valence, triplet=triplet)
            assert_allclose(x.energies, y.energies, atol=1e-9, rtol=0.)
            if not valence:
                assert_allclose(x.vectors[:, 1], 0., atol=1e-13)
            if not triplet:
                assert_allclose(model.properties(x).oscillator, steom.properties(target, y).oscillator,
                                atol=1e-8, rtol=0.)


def _history(a, b, charged):
    assert len(a.steps) == len(b.steps)
    for i, j in zip(a.steps, b.steps):
        assert i.size == j.size and i.full_size == j.full_size
        assert_allclose(i.energies, j.energies, atol=1e-8, rtol=0.)
        assert_allclose(i.full_residual, j.full_residual, atol=1e-8, rtol=0.)
        assert_allclose(i.active_overlap, j.active_overlap, atol=1e-8, rtol=0.)
        if i.subspace_overlap is not None:
            assert_allclose(i.subspace_overlap, j.subspace_overlap, atol=1e-8, rtol=0.)
    assert a.right.shape[1] == a.space.size
    assert_allclose(a.charged.singles_weight, charged.singles_weight, atol=1e-8, rtol=0.)
    assert_array_equal(a.charged.used, charged.used)


def _compare(a, b, count=3, ground_tol=1e-10):
    _history(a.ip, b.ip, b.singles.ip)
    _history(a.ea, b.ea, b.singles.ea)
    for triplet in (False, True):
        for method in ('steom', 'ih-fsmr'):
            kw = dict(method=method, triplet=triplet)
            x = a.solve(count, conv_tol=1e-9, **kw)
            y = b.solve(count, conv_tol=1e-9, **kw)
            assert x.residuals.max() < 1e-9
            assert_allclose(x.energies, y.energies, atol=1e-8, rtol=0.)
            assert_allclose(a.total_energies(x), b.total_energies(y), atol=1e-8, rtol=0.)
            assert_allclose(x.active_character, y.active_character, atol=1e-7, rtol=0.)
            assert_allclose(a.simple_strengths(x), b.simple_strengths(y), atol=1e-7, rtol=0.)
            if triplet or method != 'steom':
                continue
            signs = np.sign(np.sum(x.vectors*y.vectors, axis=(1, 2)))
            for left, l2 in (('exact', True), ('inverse', False)):
                d = a.densities(x, left=left, l2=l2)
                e = b.densities(y, left=left, l2=l2)
                assert_allclose(d.right*signs[:, None, None], e.right, atol=1e-7, rtol=0.)
                assert_allclose(d.left*signs[:, None, None], e.left, atol=1e-7, rtol=0.)
                assert_allclose(d.state, e.state, atol=1e-7, rtol=0.)
                assert_allclose(d.ground, e.ground, atol=ground_tol, rtol=0.)
                assert_allclose(d.ground_amplitude*signs, e.ground_amplitude, atol=1e-7, rtol=0.)
                for z in (d.right, d.left, d.state):
                    assert_allclose(np.trace(z, axis1=1, axis2=2), 0., atol=1e-10)
            p, q = a.properties(x), b.properties(y)
            assert_allclose(p.oscillator, q.oscillator, atol=1e-7, rtol=0.)
            assert_allclose(p.ground_dipole, q.ground_dipole, atol=ground_tol, rtol=0.)
            assert_allclose(p.state_dipoles, q.state_dipoles, atol=1e-7, rtol=0.)


def test_automatic_and_adaptive(refs):
    dense, ref = refs
    kw = dict(nroots=2, average='both', target=.002, add=2, conv_tol=1e-9, min_singles=0.)
    model = neutral.prepare(ref, cache=True, mode='projected', **kw)
    target = local.prepare(dense, **kw)
    assert len(model.ip.steps) > 1
    for name in ('hole_occupations', 'particle_occupations'):
        assert_allclose(getattr(model, name), getattr(target.singles, name), atol=1e-8, rtol=0)
    _compare(model, target, 4)
    o, v = ref.singles.shape
    a, b = model.active_occ.shape[1], model.active_vir.shape[1]
    assert model.cache_bytes == 2*8*o*v*(v*a+o*b+a*b)
    model.clear_cache()
    assert model.cache_bytes == 0



def test_no_global_intermediates(solver, monkeypatch):
    from electrolites import _local_eom_pno, _local_eom_space, _local_eom_ri_action
    from pyscf.cc import eom_rccsd
    source = pair.from_dlpno(solver)
    n, v = source.singles.shape
    opts = dict(active=(2, 2), min_singles=0., conv_tol=1e-9)
    dense = local.prepare(le.back_transform(solver), **opts)
    expected = dense.solve(3)
    osc = dense.properties(expected).oscillator

    def forbidden(*args, **kwargs):
        raise AssertionError('unexpected full-space construction')

    def guard(function):
        def checked(*args, **kwargs):
            out = function(*args, **kwargs)
            shape = sorted(getattr(out, 'shape', ()))
            assert shape not in ([n, n, v, v], [n, v, v, v], [v]*4)
            return out
        return checked

    for owner, names in [(_local_eom_pno, ('_reference_eris', 'back_transform', '_rotate')),
                         (_local_eom_space, ('_rotate',)), (le, ('back_transform',)),
                         (_local_eom_ri_action, ('project',)), (eom_rccsd, ('_IMDS',)),
                         (le.LocalSpace, ('expand', 'compress', '_local')),
                         (steom, ('_cis_matrix', '_doubles', '_doubles_action')),
                         (steom.STEOM, ('singles_hamiltonian',)),
                         (type(source.cc), ('init_amps', 'ao2mo'))]:
        for name in names:
            monkeypatch.setattr(owner, name, forbidden)
    for name in ('empty', 'zeros', 'stack', 'einsum'):
        monkeypatch.setattr(np, name, guard(getattr(np, name)))
    model = neutral.prepare(source, tile=5, **opts)
    got = model.solve(3)
    assert_allclose(got.energies, expected.energies, atol=1e-8, rtol=0.)
    assert_allclose(model.properties(got).oscillator, osc, atol=1e-7, rtol=0.)
    assert source.cc.t2 is None and model.cache_bytes == 0


def test_full_limit(water):
    s = _dlpno(water, T_CUT_DO=0., T_CUT_MKN=0., T_CUT_DO_IJ=0., T_CUT_DO_UV=0.,
               T_CUT_DO_PRE=0., T_CUT_PAIRS=0., T_CUT_PNO=0., F_CUT=0.,
               T_CUT_CLMO=0., T_CUT_CPAO=0.)
    ref = pair.from_dlpno(s)
    opts = dict(active=(3, 2), conv_tol=1e-9)
    model = neutral.prepare(ref, full=True, mode='projected', cache=True, **opts)
    target = local.prepare(water, cutoff=0., **opts)
    # Separate DLPNO and canonical amplitude solves in this limit.
    assert_allclose(ref.occupied @ ref.singles, water.t1, atol=1e-8, rtol=0.)
    _compare(model, target, 4, ground_tol=3e-8)


@pytest.mark.parametrize('exclusion', ['omit', 'project'])
def test_exclusion(solver, exclusion):
    ref, dense = pair.from_dlpno(solver), le.back_transform(solver)
    kw = dict(active=(3, 2), charged_solver='dense', charged_indices={'IP': [0, 1, 2]},
              exclusion=exclusion, conv_tol=1e-9)
    initial = local.prepare(dense, **kw)
    weights = [h.singles_weight for h in (initial.singles.ip, initial.singles.ea)]
    kw['min_singles'] = float((min(map(min, weights))+min(map(max, weights)))/2)
    target = local.prepare(dense, **kw)
    model = neutral.prepare(ref, mode='projected', cache=True, **kw)
    assert not all(h.charged.used.all() for h in (model.ip, model.ea))
    assert model.active_occ.shape == target.singles.active_occ.shape
    _compare(model, target)


def test_input_errors(solver):
    ref = pair.from_dlpno(solver)
    with pytest.raises(TypeError, match='from_dlpno'):
        neutral.prepare(solver)
    with pytest.raises(ValueError, match='explicit spaces'):
        neutral.prepare(ref, full=True, spaces=('IP', 'EA'))
    with pytest.raises(ValueError, match='active hole'):
        neutral.prepare(ref, active=(2, 1), core=1)
    with pytest.raises(ValueError, match='separate core'):
        neutral.prepare(ref, active=(1, 1), core=1)
    with pytest.raises(ValueError, match='ground occupied frame'):
        spaces = [replace(ref.local_space(sec), occupied=np.eye(4)) for sec in ('IP', 'EA')]
        neutral.prepare(ref, active=(2, 2), spaces=spaces)
    with pytest.raises(RuntimeError, match='target'):
        neutral.prepare(ref, active=(2, 2), max_steps=0, target=1e-9)
    model = neutral.prepare(ref, active=(2, 2))
    with pytest.raises(ValueError, match='more roots'):
        model.solve(100)
    with pytest.raises(ValueError, match='method'):
        model.solve(method='ee')
    with pytest.raises(ValueError, match='expected'):
        model.matvec(np.zeros(5))
    with pytest.raises(RuntimeError, match='singles roots'):
        model.solve(2, max_cycle=1)
    with pytest.raises(ValueError, match='valence'):
        model.solve(2, valence=True)
    with pytest.raises(NotImplementedError):
        model.densities(model.solve(1, triplet=True))

def test_rotate_pairs_and_transpose(refs):
    dense, ref = refs
    o, v = ref.singles.shape
    spaces = tuple(_random_space(ref, sector) for sector in ('IP', 'EA'))
    rng = np.random.default_rng(372)
    active = tuple(np.linalg.qr(rng.normal(size=(n, 2)))[0] for n in (o, v))
    kw = dict(spaces=spaces, active=active, charged_solver='dense', min_singles=0.)
    model = neutral.prepare(ref, tile=7, **kw)
    target = local.prepare(dense, **kw)
    _history(model.ip, target.ip, target.singles.ip)
    _history(model.ea, target.ea, target.singles.ea)
    x = rng.normal(size=(3, o, v))
    for triplet in (False, True):
        for method in ('steom', 'ih-fsmr'):
            j = target.singles.singles_hamiltonian(triplet, method)
            for left in (False, True):
                y = model.matvec(x, triplet=triplet, left=left, method=method)
                z = x.reshape(len(x), -1) @ (j if left else j.T)
                assert_allclose(y.reshape(len(x), -1), z, atol=1e-10, rtol=0.)
    assert model.cache_bytes == 0
