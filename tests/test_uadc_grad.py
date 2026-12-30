"""Independent tests of the spin-block ADC(2) energy Lagrangian."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.linalg import block_diag
from pyscf import gto
from pyscf.adc import uadc, uadc_amplitudes, uadc_ea, uadc_ee, uadc_ip

from benchmarks import radc_grad as rb
from benchmarks.radc_grad import central
from benchmarks.uadc_cvs import spin_orbital
from benchmarks.uadc_grad import ORIGIN, directional, options, probes, radical, reference, solver
from electrolites import radc_grad, uadc_grad, uadc_population
from electrolites import _uadc_response as spin


def _rotation(kind, rotations):
    """Transform each physical configuration by its determinant minor."""
    def wedge(c):
        i, j = np.tril_indices(len(c), -1)
        k, m = i[:, None], j[:, None]
        return c[k, i]*c[m, j]-c[k, j]*c[m, i]

    i, j, a, b = rotations
    kron = np.kron
    if kind == 'ee':
        return block_diag(kron(i, a), kron(j, b), kron(wedge(i), wedge(a)),
                          kron(kron(i, j), kron(a, b)), kron(wedge(j), wedge(b)))
    if kind == 'ip':
        return block_diag(i, j, kron(a, wedge(i)), kron(b, kron(j, i)),
                          kron(a, kron(i, j)), kron(b, wedge(j)))
    return block_diag(a, b, kron(i, wedge(a)), kron(j, kron(a, b)),
                      kron(i, kron(b, a)), kron(j, wedge(b)))


@pytest.mark.parametrize('kind', ['ip', 'ea', 'ee'])
def test_spin_bilinear(kind):
    """Rediagonalize occupied/virtual spin blocks, rotating arbitrary trial vectors.

    Include repeated occupied and virtual energies. Neither the PySCF
    calculation nor the rotations use the response implementation.
    """
    rng = np.random.default_rng(460)
    eps = [np.array(x) for x in ([-1., -.54, -.54], [-1.3, -.4],
                                 [.1, .1, .35], [.17, .21, .21, .37])]
    n = sum(map(len, eps))
    a, b = np.tril_indices(n)
    idx = np.empty((n, n), dtype=int)
    idx[a, b] = idx[b, a] = np.arange(len(a))
    order = np.cumsum([0]+list(map(len, eps)))
    labels = {k: slice(i, j) for k, i, j in zip('oOvV', order, order[1:])}

    def eri():
        x = rng.normal(scale=.08, size=(len(a), len(a)))
        return (x+x.T)[idx[:, :, None, None], idx]

    g, dg = eri(), eri()
    df = [rng.normal(scale=.25, size=(len(e),)*2) for e in eps]
    df = [.5*(x+x.T) for x in df]
    u = rng.normal(size=len(_rotation(kind, [np.eye(len(e)) for e in eps])))
    u /= np.linalg.norm(u)
    module = {'ip': uadc_ip, 'ea': uadc_ea, 'ee': uadc_ee}[kind]

    def lagrangian(step):
        e, rot = zip(*(np.linalg.eigh(np.diag(y)+step*x) for y, x in zip(eps, df)))
        c = block_diag(*rot)
        h = np.einsum('pqrs,pi,qj,rk,sl->ijkl', g+step*dg, c, c, c, c, optimize=True)
        eris = SimpleNamespace()
        for s in (0, 1):
            for t in (0, 1):
                for key in ('oooo', 'ovvo', 'oovv', 'ovoo', 'ovvv'):
                    tag = (key[:2].upper() if s else key[:2])+(key[2:].upper() if t else key[2:])
                    block = h[tuple(labels[k] for k in tag)]
                    if key == 'ovvv':
                        ii, jj = np.tril_indices(block.shape[-1])
                        block = block[:, :, ii, jj]
                    setattr(eris, tag, block)
        adc = SimpleNamespace(method='adc(2)', method_type=kind, nocc_a=3, nocc_b=2,
                              nvir_a=3, nvir_b=4, _nocc=(3, 2), _nvir=(3, 4), _scf=None,
                              mo_energy_a=np.r_[e[0], e[2]], mo_energy_b=np.r_[e[1], e[3]],
                              stdout=sys.stdout, verbose=0, approx_trans_moments=True,
                              with_df=None, f_ov=None, compute_properties=False)
        adc.t1, adc.t2, _ = uadc_amplitudes.compute_amplitudes(adc, eris)
        emp = uadc_amplitudes.compute_energy(adc, adc.t1, adc.t2, eris)
        vec = _rotation(kind, rot).T @ u
        action = module.matvec(adc, module.get_imds(adc, eris), eris)(vec.copy())
        return emp+vec @ action, adc, eris

    energy, adc, eris = lagrangian(0.)
    excluded = ((), ())
    es = (adc.mo_energy_a, adc.mo_energy_b)
    t, w, den = spin.amplitudes(eris, es, adc._nocc, excluded, np)
    for k, row in zip(spin._PAIRS, adc.t2[0]):
        assert_allclose(t[k], row, atol=1.e-14)
    bar = np.zeros_like(g)

    def add(s, p, t, q, value, start=0):
        tag = (p.upper() if s else p)+(q.upper() if t else q)
        ranges = [labels[k] for k in tag]
        pos = ranges[0].start+start
        ranges[0] = slice(pos, pos+len(value))
        bar[tuple(ranges)] += value

    oo, vv = spin.densities(t, w, den, excluded, kind, u[:, None], add, np)
    bare = sum(e @ d.diagonal() for e, d in zip(eps, oo+vv))+np.vdot(g, bar)
    assert_allclose(bare, energy, atol=1.e-12, rtol=0.)
    slope = sum(np.vdot(f, d) for f, d in zip(df, oo+vv))+np.vdot(dg, bar)
    assert_allclose(slope, central(lambda h: lagrangian(h)[0], 2.e-4), atol=1.e-10, rtol=0.)


@pytest.fixture(scope='module')
def mf():
    return reference(radical())[0]


@pytest.mark.parametrize('name,jk,fit', [('NH2', False, False), ('NH2', True, True),
                                         ('CH2', False, True), ('CH2', True, True)])
def test_determinant_directions(name, jk, fit):
    mol = radical(name)
    systems = [s for s in options(name, False, jk) if s['fit'] == fit]
    field, motion, op = probes(mol)
    fd = directional(mol, systems, jk=jk, field=field)
    gd = directional(mol, systems, jk=jk, motion=motion)
    dd = directional(mol, systems, jk=jk, potential=op)
    mf = reference(mol, jk=jk)[0]
    for opt, f, g, d in zip(systems, fd, gd, dd, strict=True):
        a = solver(mf, **opt)
        r = uadc_grad.kernel(a, origin=ORIGIN, root_tol=1.e-8)
        assert r.backend == 'cpu' and r.correlation_fitted == fit and r.reference_fitted == jk
        assert_allclose([r.field_derivative @ field, -r.reference_dipole @ field],
                        f, atol=2.e-7, rtol=0.)
        assert_allclose([np.vdot(r.gradient, motion), np.vdot(r.reference_gradient, motion)],
                        g, atol=2.e-7, rtol=0.)
        assert_allclose([np.vdot(r.dm1, op), np.vdot(r.reference_dm1, op)], d,
                        atol=2.e-7, rtol=0.)
        assert_allclose(np.vdot(r.relative_gradient, motion), g[0]-g[1], atol=2.e-7, rtol=0.)
        assert_allclose(r.gradient.sum(0), 0., atol=1.e-9)
        assert_allclose(np.cross(mol.atom_coords(), r.gradient).sum(0), 0., atol=2.e-8)
        assert max(r.root_residual, r.density_error, r.z_residual, r.orbital_residual) < 1.e-8


@pytest.mark.parametrize('kind,sign', [('ip', -1), ('ea', 1), ('ee', 0)])
def test_resolved_populations(mf, kind, sign):
    a = solver(mf, kind, properties=True)
    initial = a._adc_es.U.copy()
    fixed = uadc_population.solve(a, indices=(0, 1))
    relaxed = uadc_population.solve(a, indices=(0, 1), relaxed=True)
    for i in (0, 1):
        r = uadc_grad.kernel(a, i)
        q = uadc_grad.kernel(a, i, origin=ORIGIN, gradient=False)
        assert q.gradient is q.reference_gradient is q.relative_gradient is None
        assert_allclose(q.dm1, r.dm1, atol=1.e-10, rtol=0.)
        assert_allclose(q.dipole-r.dipole, sign*ORIGIN, atol=1.e-10)
        assert_allclose(q.reference_dipole, r.reference_dipole, atol=1.e-10)
        delta = (i*sign, (1-i)*sign)
        assert_allclose(r.delta_occupations, delta, atol=1.e-10)
        assert_allclose(np.einsum('spq,pq->s', r.difference_dm1, mf.get_ovlp()),
                        delta, atol=1.e-10)
        assert np.linalg.norm(fixed[i].excited-r.dm1) > 1.e-4
        state = relaxed[i].to_cpu()
        assert_allclose(state.excited, r.dm1, atol=1.e-10)
        assert_allclose(state.ground, r.reference_dm1, atol=1.e-10)
        assert_allclose(state.fixed_excited, fixed[i].excited, atol=1.e-12)
        assert_allclose(state.fixed_ground, fixed[i].ground, atol=1.e-12)
        assert_allclose(state.ndo(relaxed=False).occupations, fixed[i].ndo().occupations,
                        atol=1.e-12)
        assert state.analyze()['density'] == 'relaxed'
        assert state.analyze(relaxed=False)['density'] == 'fixed'
        key = 'dyson' if sign else 'transition_0k'
        assert_allclose(state.analyze()['lowdin'][key], fixed[i].analyze()['lowdin'][key])
        assert_allclose(r.spin_dm1, r.dm1[0]-r.dm1[1])
        for resolved in (False, True):
            ndo = r.ndo(spin_resolved=resolved)
            pos, neg = ndo.split()
            diff = r.difference_dm1
            assert_allclose(pos-neg, diff if resolved else diff.sum(0), atol=1.e-11)
            out = r.analyze(methods=('mulliken', 'lowdin', 'hirshfeld'),
                            spin_resolved=resolved, level=1)
            assert out['density'] == 'relaxed' and out['spin_resolved'] is resolved
            assert out['index'] == i and out['sector'] == kind.upper()
            assert_allclose(out['attachment_weight']-out['detachment_weight'], sign, atol=1.e-10)
            for method in ('mulliken', 'lowdin', 'hirshfeld'):
                p = out[method]
                tol = 4.e-4 if method == 'hirshfeld' else 1.e-10
                assert_allclose(p['charges'].sum(), -sign, atol=tol, rtol=0.)
                assert_allclose(p['delta_spin'].sum(), delta[0]-delta[1], atol=tol, rtol=0.)
                assert_allclose(p['detachment']-p['attachment'], p['delta_charges'], atol=1.e-11)
                if resolved:
                    assert_allclose(p['attachment_spin']-p['detachment_spin'], p['delta_spin'],
                                    atol=1.e-11)
    assert np.array_equal(initial, a._adc_es.U)


@pytest.mark.parametrize('kind', ['ip', 'ea', 'ee'])
def test_reverse_spins(mf, kind):
    flip = mf.copy()
    flip.nelec = mf.nelec[::-1]
    for key in ('mo_coeff', 'mo_energy', 'mo_occ'):
        setattr(flip, key, np.asarray(getattr(mf, key))[::-1].copy())
    x = uadc_grad.kernel(solver(mf, kind, frozen=((0, 1, 2), (6,))))
    y = uadc_grad.kernel(solver(flip, kind, frozen=((6,), (0, 1, 2))))
    assert_allclose(y.energy, x.energy, atol=1.e-10, rtol=0.)
    assert_allclose(y.dm1[::-1], x.dm1, atol=1.e-9)
    assert_allclose(y.gradient, x.gradient, atol=1.e-9)
    assert_allclose(y.relative_dipole, x.relative_dipole, atol=1.e-9)
    assert_allclose(y.delta_occupations[::-1], x.delta_occupations)


@pytest.mark.parametrize('kind', ['ip', 'ea', 'ee'])
@pytest.mark.parametrize('fit', [False, True])
def test_closed_shell_limit(kind, fit):
    mean = rb.reference(rb.water())[0]
    matched = radc_grad.kernel(rb.solver(mean, kind, fit=fit))
    a = solver(mean.to_uhf(), kind, fit=fit, nroots=6)
    es = a._adc_es
    idx = int(abs(es.E-matched.omega).argmin())
    if kind != 'ee':
        with pytest.raises(ValueError, match='centroid'):
            uadc_grad.kernel(a, idx)
    r = uadc_grad.kernel(a, idx, group_degenerate=True)
    assert_allclose(r.energy, matched.energy, atol=1.e-10, rtol=0.)
    assert_allclose(r.total_dm1, matched.dm1, atol=1.e-9)
    assert_allclose(r.spin_dm1, 0., atol=1.e-9)
    assert_allclose(r.gradient, matched.gradient, atol=1.e-9)
    if kind != 'ee':
        assert r.indices == (0, 1)
        es.U[:, :2] = es.U[:, :2] @ np.array([[.72, -1.], [.4, .13]])
        q = uadc_grad.kernel(a, idx, group_degenerate=True)
        assert_allclose(q.dm1, r.dm1, atol=1.e-9)
        assert_allclose(q.gradient, r.gradient, atol=1.e-9)
        es.U[:, 1] = es.U[:, 0]
        with pytest.raises(ValueError, match='dependent'):
            uadc_grad.kernel(a, idx, group_degenerate=True)


@pytest.mark.parametrize('kind,n', [('ip', 4), ('ea', 4), ('ee', 3)])
def test_minimal(kind, n):
    mean = rb.reference(gto.M(atom='H 0 0 0; H 0 0 .75', basis='sto-3g', verbose=0))[0]
    a = solver(mean.to_uhf(), kind, nroots=n)
    r = uadc_grad.kernel(a, index=n-1, group_degenerate=True, origin='charge')
    assert_allclose(r.dipole, 0., atol=1.e-10)
    assert_allclose(r.gradient.sum(0), 0., atol=1.e-10)


def test_native_multicore(mf):
    core = ((0, 1), (0, 1))
    a = solver(mf, 'ip', core=core)
    es = a._adc_es
    u = uadc_grad._expand_cvs(es.U, es._nocc, es._nvir, es.ncvs)
    independent = spin_orbital(mf, core)
    selected = u[independent.rows]
    assert_allclose(selected.T @ selected, np.eye(4), atol=1.e-10)
    assert_allclose(independent.matrix @ selected, selected*es.E, atol=1.e-9)
    r = uadc_grad.kernel(a)
    assert abs(r.density_error) < 1.e-9


@pytest.mark.parametrize('kind', ['ip', 'ea'])
def test_incomplete_spin_pairs(kind):
    # Each root includes half of a separate pair. Total counts are integral.
    es = SimpleNamespace(method_type=kind, _nocc=(2, 2), _nvir=(2, 2))
    u = np.zeros((24, 2))
    u[:2] = u[2:4] = np.eye(2)/np.sqrt(2)
    with pytest.raises(ValueError, match='incomplete'):
        uadc_grad._change(es, u, np)


def test_neutral_centroid():
    """Break spherical symmetry and differentiate a threefold-degenerate EE line."""
    from benchmarks.adc_df import independent
    from benchmarks.uadc_population import control

    mol = gto.M(atom='He 0 0 0', basis='cc-pvdz', verbose=0)
    a = control(reference(mol)[0], 'ee', nroots=9)
    es = a._adc_es
    i = int(es.P.argmax())
    r = uadc_grad.kernel(a, i, group_degenerate=True)
    assert len(r.indices) == 3 and r.analyze()['index'] is None
    group = list(r.indices)
    op = probes(mol)[-1]

    def centroid(h):
        mf = reference(mol, potential=h*op)[0]
        x = independent(mf, None, 'ee', nroots=9)
        assert np.ptp(x.energy[group]) > 1.e-7
        return mf.e_tot+x.mp2+x.energy[group].mean()

    assert_allclose(np.vdot(op, r.dm1), central(centroid, 4.e-4), atol=2.e-7, rtol=0.)
    rot = np.linalg.qr(np.random.default_rng(83).normal(size=(3, 3)))[0]
    es.U[:, group] = es.U[:, group] @ rot
    es.P, es.X = es.get_properties(9)
    state, = uadc_population.solve(a, group, group_degenerate=True, relaxed=True)
    assert_allclose(state.excited, r.dm1, atol=1.e-10, rtol=0.)
    assert state.dm_0k is None


def test_frozen_splits_one_spin():
    """Freezing one alpha p orbital alone makes its projector undefined."""
    mol = gto.M(atom='He 0 0 0', basis='cc-pvdz', verbose=0)
    a = solver(reference(mol)[0], 'ip', frozen=((2,), ()))
    with pytest.raises(ValueError, match='projector splits'):
        uadc_grad.kernel(a, group_degenerate=True)


def test_guards(mf):
    with pytest.raises(TypeError):
        uadc_grad.kernel(mf)
    with pytest.raises(RuntimeError, match='run'):
        uadc_grad.kernel(uadc.UADC(mf))
    a = solver(mf, 'ip', frozen=((0,), (0,)))
    with pytest.raises(ValueError, match='buffer'):
        uadc_grad.kernel(a, index=3)
    with pytest.raises(ValueError, match='reference'):
        uadc_grad.kernel(a, reference='bogus')
    a._adc_es.U[-1, 0] += .1
    with pytest.raises(RuntimeError, match='residual'):
        uadc_grad.kernel(a)
    a.frozen = ((1,), (0,))
    with pytest.raises(ValueError, match='frozen'):
        uadc_grad.kernel(a)
    mean = reference(mf.mol, field=np.array([.001, -.001, .001]))[0]
    a = solver(mean, 'ee')
    with pytest.raises(NotImplementedError, match='standard'):
        uadc_grad.kernel(a)
    assert np.isfinite(uadc_grad.kernel(a, gradient=False).dm1).all()


def test_native_mp2_derivatives():
    from benchmarks.uadc_grad import native_references
    native_references()


def test_second_root_and_frozen_virtual(mf):
    opts = [dict(kind=k, frozen=((0, 1, 2), (0, 1, 6))) for k in ('ip', 'ea', 'ee')]
    _, motion, op = probes(mf.mol)
    g = directional(mf.mol, opts, motion=motion, index=1)
    d = directional(mf.mol, opts, potential=op, index=1)
    for s, gd, dd in zip(opts, g, d, strict=True):
        r = uadc_grad.kernel(solver(mf, **s), index=1)
        assert_allclose(np.vdot(r.gradient, motion), gd[0], atol=2.e-7, rtol=0.)
        assert_allclose(np.vdot(r.dm1, op), dd[0], atol=2.e-7, rtol=0.)
