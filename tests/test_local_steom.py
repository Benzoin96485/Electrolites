"""Projected charged solves, neutral STEOM and bt-PNO limits."""
from copy import copy
from itertools import combinations

import numpy as np
from numpy.testing import assert_allclose
from pyscf.cc import dfccsd
import pytest
from scipy.linalg import expm

from electrolites import local_eom as le, local_steom as local, steom
from electrolites.dlpno.reference_cpu import CPUDLPNO
import test_steom
from test_steom import normal_exponential, ccsd
from test_local_eom import WATER, _mf
fock_space = test_steom.fock_space
water = test_steom.water


def _terms(a, hbar, ref, no, active, energies, allowed, ip):
    """Independently compress the spin-orbital commutator by determinant."""
    occ, vir = range(2*no), range(2*no, len(a))
    if ip:
        ops = [a[i] for i in occ]
        ops += [a[b].T @ a[j] @ a[i] for i, j in combinations(occ, 2) for b in vir
                if b//2-no in allowed[(i//2)*no+j//2]]
        idx = active
    else:
        ops = [a[b].T for b in vir]
        ops += [a[b].T @ a[c].T @ a[i] for b, c in combinations(vir, 2) for i in occ
                if b//2-no in allowed[i//2] and c//2-no in allowed[i//2]]
        idx = [x-2*no for x in active]
    ket = np.column_stack([op @ ref for op in ops])
    sigma = hbar @ ket - np.column_stack([op @ (hbar @ ref) for op in ops])
    e, x = np.linalg.eig(ket.T @ sigma)
    sel = np.flatnonzero(np.min(abs(e[:, None] - energies), axis=1) < 1e-8)
    assert len(sel) == len(active)
    # Intermediate normalization on the active spin orbitals, then remove I.
    root = (x[:, sel] @ np.linalg.inv(x[np.ix_(idx, sel)])).real
    root[idx] = 0.
    return [(sum(t*op for t, op in zip(col, ops)), a[i].T if ip else a[i])
            for col, i in zip(root.T, active)]


@pytest.mark.parametrize('fixed', [False, True])
def test_projected_fock_space(fock_space, fixed):
    c, a, hbar, ref = fock_space
    no, nv = c.t1.shape
    source = c
    if fixed:
        # Force a nonzero right ground residual as in a truncated reconstruction.
        c = copy(c)
        e = [[sum(a[2*(no+b)+s].T @ a[2*i+s] for s in (0, 1))
              for b in range(nv)] for i in range(no)]
        t = sum(c.t1[i, b]*e[i][b] for i, b in np.ndindex(no, nv))
        t += sum(.5*c.t2[i, j, b, d]*(e[i][b] @ e[j][d])
                 for i, j, b, d in np.ndindex(no, no, nv, nv))
        hbar = expm(.2*t) @ hbar @ expm(-.2*t)
        c.t1, c.t2 = .8*c.t1, .8*c.t2
        c.e_corr = c.energy(c.t1, c.t2)
        c.converged = False
        mask = np.ones((no, no), bool)
        source = le.BackTransformed(c, np.eye(no), (np.eye(nv),)*4,
                                    mask, mask, 'zero', c.e_tot, c.e_tot)
    ip, ea = [[0], [0, 1], [0, 1], [1]], [[0], [0, 1]]
    spaces = [le.LocalSpace(sec, np.eye(no), tuple(np.eye(nv)[:, p] for p in allowed))
              for sec, allowed in (('IP', ip), ('EA', ea))]
    model = local.prepare(source, active=(1, 1), spaces=spaces, charged_solver='dense',
                          min_singles=0., conv_tol=1e-10)
    for record in (model.ip, model.ea):
        step = record.steps[-1]
        assert step.size < step.full_size
        assert max(step.full_residual) > 1e-5
        assert max(step.projected_residual) < 1e-10
    holes, parts = [2, 3], [4, 5]
    terms = _terms(a, hbar, ref, no, holes, model.singles.ip.energies, ip, True)
    terms += _terms(a, hbar, ref, no, parts, model.singles.ea.energies, ea, False)
    x = normal_exponential(terms, len(ref))
    label = [(i, b) for i in range(2*no) for b in range(2*no, len(a))]
    s = np.column_stack([a[b].T @ a[i] @ ref for i, b in label])
    pm = np.diag([float(i in holes and b in parts) for i, b in label])
    outer = np.eye(len(ref)) - s @ s.T
    matrices = {'steom': s.T @ np.linalg.solve(x, hbar @ x @ s),
                'ih-fsmr': s.T @ hbar @ (s + outer @ x @ s @ pm)}
    for method, mat in matrices.items():
        w = np.linalg.eigvals(mat) - ref @ hbar @ ref
        assert np.max(abs(w.imag)) < 1e-10
        one = model.solve(no*nv, method=method).energies
        three = model.solve(no*nv, method=method, triplet=True).energies
        assert_allclose(np.sort(w.real), np.sort(np.r_[one, three, three, three]),
                        atol=1e-9, rtol=0)


def _compare(model, canonical, roots, tol):
    for case in (dict(), dict(triplet=True), dict(method='ih-fsmr')):
        left = model.solve(roots, **case)
        right = canonical.solve(roots, **case)
        assert_allclose(left.energies, right.energies, rtol=0, atol=tol)
        assert_allclose(left.active_character, right.active_character, rtol=0, atol=10*tol)
        if not case:
            prop, ref = model.properties(left), steom.properties(canonical, right)
            assert_allclose(prop.oscillator, ref.oscillator, rtol=0, atol=20*tol)
            assert_allclose(prop.state_dipoles, ref.state_dipoles, rtol=0, atol=100*tol)
            assert_allclose(model.simple_strengths(left),
                            steom.oscillator_strengths(canonical._cc, right), rtol=0, atol=20*tol)
            density = model.densities(left)
            for x in (density.right, density.left, density.state):
                assert_allclose(np.trace(x, axis1=1, axis2=2), 0., atol=1e-10)


@pytest.mark.parametrize('options', [dict(active=(2, 2)), dict(average='both')])
def test_untruncated(water, options):
    m = local.prepare(water, nroots=2, cutoff=0., conv_tol=1e-9, **options)
    ref = steom.prepare(water, nroots=2, conv_tol=1e-9, **options)
    _compare(m, ref, 3, 1e-8)


def test_energy_selected_roots(water):
    kw = dict(active=(2, 2), cutoff=1e-4, charged_solver='dense', min_singles=0.)
    m = local.prepare(water, charged_indices={'IP': [0, 1], 'EA': [0, 1]}, **kw)
    for trace in (m.ip, m.ea):
        mat = le.Problem(water, trace.space.sector).matrix(trace.space)
        w = np.sort(np.linalg.eigvals(mat).real)[:2]
        assert_allclose(trace.steps[0].energies, w, atol=1e-10, rtol=0)
    with pytest.raises(ValueError, match='distinct'):
        local.prepare(water, charged_indices={'EA': [0, 0]}, **kw)
    with pytest.raises(ValueError, match='fixed dense'):
        local.prepare(water, charged_indices={'IP': [0, 1]}, target=.01, **kw)


def test_refine_and_rotate(water):
    kw = dict(active=(2, 2), conv_tol=1e-9)
    start = local.prepare(water, cutoff=1e-4, **kw)
    both = [start.ip.space, start.ea.space]
    rng = np.random.default_rng(713)
    spaces = []
    for s in both:
        assert s.size < s.full_size
        blocks = tuple(q @ np.linalg.qr(rng.normal(size=(q.shape[1],)*2))[0] for q in s.blocks)
        spaces.append(le.LocalSpace(s.sector, s.occupied, blocks))
    rotated = local.prepare(water, spaces=spaces, charged_solver='dense', **kw)
    _compare(start, rotated.singles, 3, 1e-8)
    final = local.prepare(water, spaces=both, target=1e-7, add=2, **kw)
    _compare(final, steom.prepare(water, **kw), 3, 1e-7)
    for trace in (final.ip, final.ea):
        assert trace.steps[0].size < trace.steps[-1].size
        assert trace.steps[-1].full_residual.max() <= 1e-7
        assert min(trace.steps[-1].subspace_overlap) > .9
    with pytest.raises(RuntimeError, match='exceeds target'):
        local.prepare(water, spaces=both, target=1e-7, max_steps=0, **kw)


def test_core_cvs():
    c = ccsd('O 0 0 0; H .01 -.757 .587; H 0 .757 .587', 'sto-3g')
    kw = dict(active=(1, 2), core=0, conv_tol=1e-9)
    model = local.prepare(c, cutoff=1e-4, target=1e-7, **kw)
    _compare(model, steom.prepare(c, **kw), 2, 1e-7)
    iv = model.ip.right[0]
    assert np.max(abs(iv[1:c.nocc])) < 1e-13
    assert np.max(abs(iv[c.nocc:].reshape(c.nocc, c.nocc, -1)[1:, 1:])) < 1e-13
    u = np.eye(c.nocc)
    u[:2, :2] = np.array([[1., 1.], [-1., 1.]])/np.sqrt(2)
    mixed = le.pno_space(c, 'IP', cutoff=.1, rotation=u)
    with pytest.raises(ValueError, match='separate core'):
        local.prepare(c, spaces=(mixed, le.full_space(c, 'EA')), **kw)


def test_real_bt_and_stored_domains():
    mf = _mf(WATER, 'def2-svp')
    driver = CPUDLPNO(mf, triples=None, auxbasis='def2-svp-ri',
                      ORCA_COMPAT=True, T_CUT_PNO=1e-5)
    driver.kernel()
    ref = le.back_transform(driver)
    opts = dict(active=(3, 2))
    model = local.prepare(ref, **opts)
    bt = local.prepare(ref, bt=True, **opts)
    for a, b in ((model.ip, bt.ip), (model.ea, bt.ea)):
        assert a.steps[0].size < b.steps[0].size == b.steps[0].full_size
        assert a.steps[0].full_residual.max() > 1e-4
    result = bt.solve(3)
    assert_allclose(bt.total_energies(result), result.energies + ref.e_reference)
    assert abs(ref.e_corrected-ref.e_reference) > 1e-5
    assert not ref.cc.converged
    with pytest.raises(RuntimeError, match='converge CCSD'):
        steom.prepare(ref.cc)
    with pytest.raises(ValueError, match='ground-state DLPNO'):
        local.prepare(ref, cutoff=1e-4)
    c = dfccsd.DFCCSD(mf, frozen=1)
    with pytest.raises(RuntimeError, match='converge CCSD'):
        local.prepare(c, **opts)
