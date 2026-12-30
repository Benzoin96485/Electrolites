"""Restricted ADC Lagrangian checks with host integrals and independent energies."""
import sys
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import gto, lib, mp
from pyscf.adc import radc, radc_ea, radc_ee, radc_ip

from benchmarks.radc_cvs import CO
from benchmarks.radc_grad import ORIGIN, central, directional, reference, solver, water
from electrolites import adc_population, radc_grad
from electrolites._radc_response import densities, normalize


@pytest.mark.parametrize('kind', ['ip', 'ea', 'ee'])
def test_random_lagrangian(kind):
    """Finite derivatives in an arbitrary basis, even at repeated orbital energies.

    Diagonalize occupied/virtual Fock blocks at each stencil point and
    transform the test vector along with the integral tensor. The vector
    need not be an eigenvector of the physical problem.
    """
    rng = np.random.default_rng(432)
    o, v = 2, 4
    n = o+v
    eps = np.array([-1.1, -1.1, .2, .25, .25, .71])
    df = rng.normal(size=(n, n))
    df[:o, o:] = df[o:, :o] = 0.
    df = .5*(df+df.T)
    i, j = np.tril_indices(n)
    index = np.zeros((n, n), int)
    index[i, j] = index[j, i] = np.arange(len(i))

    def eri():
        a = rng.normal(scale=.17, size=(len(i), len(i)))
        return (a+a.T)[index[:, :, None, None], index]

    g, dg = eri(), eri()
    size, dims, module = {'ip': (o, (v, o, o), radc_ip), 'ea': (v, (o, v, v), radc_ea),
                          'ee': (o*v, (o, o, v, v), radc_ee)}[kind]
    u = rng.normal(size=size+np.prod(dims))
    if kind == 'ee':
        d = u[size:].reshape(dims)
        d[:] = .5*(d+d.transpose(1, 0, 3, 2))
    u = normalize(kind, u[:, None], o, v, np)[:, 0]

    def transform(a, cs):
        for c in cs:
            a = np.tensordot(a, c, axes=(0, 0))
        return a

    def lagrangian(step):
        f = np.diag(eps)+step*df
        eo, co = np.linalg.eigh(f[:o, :o])
        ev, cv = np.linalg.eigh(f[o:, o:])
        c = np.zeros_like(f)
        c[:o, :o], c[o:, o:] = co, cv
        h = transform(g+step*dg, (c,)*4)
        i = SimpleNamespace(oooo=h[:o, :o, :o, :o], ovoo=h[:o, o:, :o, :o],
                            ovvo=h[:o, o:, o:, :o], oovv=h[:o, :o, o:, o:],
                            ovvv=lib.pack_tril(h[:o, o:, o:, o:].reshape(-1, v, v))
                            .reshape(o, v, -1))
        gap = eo[:, None]-ev
        w = i.ovvo.transpose(0, 3, 1, 2)
        t = w/(gap[:, None, :, None]+gap[None, :, None, :])
        adc = SimpleNamespace(method='adc(2)', _nocc=o, _nvir=v, mo_energy=np.r_[eo, ev],
                              t1=(None,), t2=(t,), stdout=sys.stdout, verbose=0)
        singles = {'ip': 'o', 'ea': 'v', 'ee': 'ov'}[kind]
        doubles = {'ip': 'voo', 'ea': 'ovv', 'ee': 'oovv'}[kind]
        cs = dict(o=co, v=cv)
        y = transform(u[:size].reshape(o, v) if kind == 'ee' else u[:size],
                      [cs[k] for k in singles])
        r = transform(u[size:].reshape(dims), [cs[k] for k in doubles])
        vector = np.r_[y.ravel(), r.ravel()]
        action = module.matvec(adc, module.get_imds(adc, i), i)(vector.copy())
        dual = 2*r-r.swapaxes(-1, -2)
        if kind == 'ee':
            dual *= .5
        return ((2*t-t.swapaxes(2, 3))*w).sum()+np.r_[y.ravel(), dual.ravel()] @ action

    bar = np.zeros_like(g)

    def add(key, val, start=0):
        sel = dict(o=slice(None, o), v=slice(o, None))
        bar[tuple(sel[x] for x in key)] += val

    gap = eps[:o, None]-eps[o:]
    den = gap[:, None, :, None]+gap[None, :, None, :]
    w = g[:o, o:, :o, o:].transpose(0, 2, 1, 3)
    oo, vv = densities(w/den, w, den, [], kind, u[:, None], add, np)
    assert_allclose(eps @ np.r_[oo.diagonal(), vv.diagonal()]+np.vdot(g, bar),
                    lagrangian(0.), atol=2.e-13, rtol=0.)
    slope = np.vdot(oo, df[:o, :o])+np.vdot(vv, df[o:, o:])+np.vdot(dg, bar)
    assert_allclose(slope, central(lagrangian, 2.e-4), atol=2.e-10, rtol=0.)


@pytest.mark.parametrize('kind, published', [('ip', -.08976170), ('ea', -.06581230)])
def test_lih_derivative(kind, published, monkeypatch):
    """Rehn et al. (2024), SI Table 1, first charged states."""
    mf, _ = reference(gto.M(atom='Li 0 0 0; H 0 0 1.3', basis='sto-3g', verbose=0))
    r = radc_grad.kernel(solver(mf, kind))
    assert_allclose(r.gradient[1, 2], published, atol=1.e-8, rtol=0.)
    assert_allclose(r.gradient.sum(0), 0., atol=1.e-11)
    # PySCF 2.13's default Krylov cutoff drops the last MP2 response
    # direction on LiH. Varying only the CPHF tolerance does not help.
    monkeypatch.setattr(lib, 'krylov', partial(lib.krylov, lindep=1.e-26))
    assert_allclose(r.reference_gradient, mp.MP2(mf).run().nuc_grad_method().kernel(),
                    atol=1.e-10, rtol=0.)


@pytest.mark.parametrize('jk,fit', [(False, False), (False, True), (True, True)])
def test_independent_response(jk, fit):
    mol = water()
    mf, _ = reference(mol, jk=jk)
    systems = [dict(kind=k, frozen=(0, 1, 2), fit=fit) for k in ('ip', 'ea', 'ee')]
    systems.append(dict(kind='ip', core=(0,), frozen=(1, 2), fit=fit))
    field = np.array([.1, .37, -.26])
    motion = np.array([[.31, -.25, .12], [.48, -.32, .19], [.12, .23, -.38]])
    a = np.random.default_rng(475).normal(size=(mol.nao, mol.nao))
    op = .05*(a+a.T)
    fd = directional(mol, systems, jk=jk, field=field)
    gd = directional(mol, systems, jk=jk, motion=motion)
    od = directional(mol, systems, jk=jk, potential=op)
    for s, f, g, d in zip(systems, fd, gd, od, strict=True):
        adc = solver(mf, **s)
        u = adc._adc_es.U.copy()
        r = radc_grad.kernel(adc, origin=ORIGIN, root_tol=1.e-8)
        assert r.backend == 'cpu' and r.correlation_fitted == fit and r.reference_fitted == jk
        assert_allclose([r.field_derivative @ field, -r.reference_dipole @ field],
                        f, atol=7.e-8, rtol=0.)
        assert_allclose([np.vdot(r.gradient, motion), np.vdot(r.reference_gradient, motion)],
                        g, atol=7.e-8, rtol=0.)
        assert_allclose([np.vdot(r.dm1, op), np.vdot(r.reference_dm1, op)],
                        d, atol=7.e-8, rtol=0.)
        assert_allclose(r.relative_dipole @ field, -f[0]+f[1], atol=7.e-8, rtol=0.)
        assert_allclose(np.vdot(r.relative_gradient, motion), g[0]-g[1], atol=7.e-8, rtol=0.)
        assert_allclose(r.gradient.sum(0), 0., atol=1.e-10)
        assert_allclose(np.cross(mol.atom_coords(), r.gradient).sum(0), 0., atol=1.e-8)
        assert np.array_equal(adc._adc_es.U, u)
        assert max(r.density_error, r.root_residual, r.z_residual, r.orbital_residual) < 1.e-8


@pytest.mark.parametrize('kind,charge', [('ip', 1), ('ea', -1), ('ee', 0)])
def test_origin_and_relaxation(kind, charge):
    mf, _ = reference(water())
    a = solver(mf, kind, properties=True, frozen=(0, 6))
    fixed, = adc_population.solve(a)
    x = radc_grad.kernel(a)
    y = radc_grad.kernel(a, origin=ORIGIN, gradient=False)
    assert_allclose(y.dipole, x.dipole-charge*ORIGIN, atol=1.e-10)
    assert_allclose(y.reference_dipole, x.reference_dipole, atol=1.e-10)
    assert_allclose(y.dm1, x.dm1, atol=1.e-10)
    assert_allclose(np.vdot(x.difference_dm1, mf.get_ovlp()), -charge, atol=1.e-10)
    assert y.gradient is y.reference_gradient is y.relative_gradient is None
    assert np.linalg.norm(x.dm1-fixed.excited.sum(axis=0)) > 1.e-4
    ndo = x.ndo()
    a, d = ndo.split()
    assert_allclose(a-d, x.difference_dm1, atol=1.e-11)
    assert_allclose(ndo.coefficients.T @ mf.get_ovlp() @ ndo.coefficients,
                    np.eye(mf.mol.nao), atol=1.e-12)
    tables = x.analyze(methods=('mulliken', 'lowdin', 'hirshfeld'), level=1)
    assert_allclose(tables['attachment_weight']-tables['detachment_weight'], -charge,
                    atol=1.e-10)
    for name in ('mulliken', 'lowdin', 'hirshfeld'):
        p = tables[name]
        assert_allclose(p['delta_charges'], p['detachment']-p['attachment'], atol=1.e-11)
        assert_allclose(p['charges'].sum(), charge,
                        atol=2.e-4 if name == 'hirshfeld' else 1.e-11, rtol=0.)


@pytest.mark.parametrize('kind', ['ip', 'ea', 'ee'])
def test_minimal_hydrogen(kind):
    mf, _ = reference(gto.M(atom='H 0 0 0; H 0 0 .75', basis='sto-3g', verbose=0))
    a = solver(mf, kind, nroots=2)
    for index in (0, 1):
        r = radc_grad.kernel(a, index, origin='charge')
        assert_allclose(r.dipole, 0., atol=1.e-12)
        assert_allclose(r.gradient.sum(0), 0., atol=1.e-12)
        assert r.z_residual <= 1.e-9


def test_degenerate_ea_pair():
    mf, _ = reference(gto.M(atom=CO, basis='sto-3g', verbose=0))
    a = solver(mf, 'ea', frozen=(0, 9))
    with pytest.raises(ValueError, match='centroid'):
        radc_grad.kernel(a)
    r = radc_grad.kernel(a, group_degenerate=True)
    assert r.indices == (0, 1)
    u = a._adc_es.U
    u[:, :2] = u[:, :2] @ np.array([[2., .53], [.1, -.35]])
    s = radc_grad.kernel(a, 1, group_degenerate=True)
    assert_allclose(s.gradient, r.gradient, atol=1.e-10)
    assert_allclose(s.dm1, r.dm1, atol=1.e-10)
    u[:, 1] = u[:, 0]
    with pytest.raises(ValueError, match='dependent'):
        radc_grad.kernel(a, group_degenerate=True)


def test_split_projector():
    mf, _ = reference(gto.M(atom=CO, basis='sto-3g', verbose=0))
    virtuals = np.flatnonzero(mf.mo_occ == 0)
    assert abs(mf.mo_energy[virtuals[0]]-mf.mo_energy[virtuals[1]]) < 1.e-8
    a = solver(mf, 'ip', frozen=(int(virtuals[0]),))
    with pytest.raises(ValueError, match='splits nearly degenerate'):
        radc_grad.kernel(a, group_degenerate=True)


def test_selection_and_stale_results():
    mf, _ = reference(water())
    with pytest.raises(TypeError):
        radc_grad.kernel(mf)
    with pytest.raises(RuntimeError, match='run'):
        radc_grad.kernel(radc.RADC(mf))
    a = solver(mf, 'ip', frozen=(0,))
    for kwargs in (dict(index=-1), dict(index=True), dict(group_degenerate=1), dict(gradient='no'),
                   dict(reference='full-cvs'),
                   dict(z_tol=0.), dict(root_tol=float('inf')), dict(origin=[np.nan, 0., 0.])):
        with pytest.raises(ValueError):
            radc_grad.kernel(a, **kwargs)
    with pytest.raises(ValueError, match='buffer'):
        radc_grad.kernel(a, 2)
    a._adc_es.U[-1, 0] += .05
    with pytest.raises(RuntimeError, match='residual'):
        radc_grad.kernel(a)
    a.frozen = (1,)
    with pytest.raises(ValueError, match='frozen'):
        radc_grad.kernel(a)


def test_modified_hcore():
    mf, _ = reference(water(), field=np.array([.002, -.003, .004]))
    a = solver(mf, 'ee')
    with pytest.raises(NotImplementedError, match='standard'):
        radc_grad.kernel(a)
    assert np.isfinite(radc_grad.kernel(a, gradient=False).dipole).all()
