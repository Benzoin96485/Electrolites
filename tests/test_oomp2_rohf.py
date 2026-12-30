"""Optimized common ROHF orbitals and the fixed doubles-only limit."""
import json

import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy.linalg import expm
from pyscf import scf

from benchmarks import oomp2_rohf as native
from benchmarks import oomp2_rohf_response as fd
from electrolites.oomp2 import MP2, OOMP2
from test_oomp2 import brute


@pytest.mark.parametrize('name,kind,nf', [
    ('nh2', 'bare', 0), ('nh2', 'scaled', 1), ('o2', 'sigma2', 2),
    ('h3', 'sigma', 0), ('nh2', 'sos', 1)])
def test_common_rotations(name, kind, nf):
    mf = fd.reference(fd.molecule(name))
    kw = fd.OPTIONS[kind]
    x = OOMP2(mf, fd.AUX, frozen=nf, **kw)
    x._setup()
    na, nd = x.nocc
    rng = np.random.default_rng(103)
    c = x._c0[0]
    z = rng.standard_normal((c.shape[1], c.shape[1]))
    c = c @ expm(.012*(z-z.T))
    r, (g,), _, _ = x._orbital_model([c])
    assert not x.rohf_singles
    actual = brute(mf.mol, [c, c], x.nocc, semicanonical_core=True, frozen=nf, **kw)
    assert abs(r['e_tot']-actual) < 1.e-9
    assert abs(g+g.T).max() < 2.e-13
    # Probe vd, vs and sd separately. Check redundant occupied and
    # unoccupied rotations as well, including core-active directions.
    for i, j in ((slice(na, None), slice(nd)), (slice(na, None), slice(nd, na)),
                 (slice(nd, na), slice(nd)), (slice(nd), slice(nd)),
                 (slice(na, None), slice(na, None))):
        a = np.zeros_like(g)
        a[i, j] = z[i, j]
        k = (a-a.T)/np.linalg.norm(a)
        target = .5*np.sum(k*g)
        values = []
        for h in (-.002, -.001, .001, .002):
            v = c @ expm(h*k)
            values.append(x._evaluate([v, v], density=False)['e_tot'])
        assert abs(fd.slope(values, .001)-target) < 8.e-9
        if i == j:
            assert abs(target) < 1.e-10
    if nf:
        unrelaxed = x._evaluate([c, c])
        raw = sum(u @ t @ u.T for u, t in zip(unrelaxed['u'], unrelaxed['grad']))
        assert abs((raw-g)[x._rotations(0)]).max() > 1.e-7


@pytest.mark.parametrize('name,fit,nf,kinds,fixed', [
    ('nh2', True, 1, ['bare', 'small', 'scaled'], False),
    ('h3', False, 0, ['sigma', 'sigma2'], False),
    ('nh2', False, 1, ['bare', 'kappa'], True),
    ('h3', True, 0, ['small', 'sigma'], True)])
def test_response(name, fit, nf, kinds, fixed):
    errors = fd.finite(name, kinds, frozen=nf, fit=fit, fixed=fixed)
    assert max(max(x.values()) for x in errors) < 5.e-8


def test_singles_choice_reference_and_restart():
    mf = fd.reference(fd.molecule('nh2'), True)
    full = MP2(mf, fd.AUX, frozen=1).run()
    fixed = fd.solve(mf, 'bare', 1, fixed=True)
    assert len(full.e_singles) == 2 and sum(full.e_singles) < -.001
    assert fixed.e_singles == ()
    assert abs(full.e_tot-fixed.e_tot-sum(full.e_singles)) < 1.e-12
    opt = fd.solve(mf, 'bare', 1)
    assert opt.e_singles == () and opt.e_tot < fixed.e_tot-1.e-5
    c = opt.mo_spatial
    assert c.shape == mf.mo_coeff.shape and opt.mo_coeff.shape == (2, *c.shape)
    assert_allclose(c.T @ opt.s1 @ c, np.eye(c.shape[1]), rtol=0, atol=1.e-10)
    for n, a in zip(mf.mol.nelec, opt.mo_coeff):
        assert_allclose(a[:, :n] @ a[:, :n].T, c[:, :n] @ c[:, :n].T,
                        rtol=0, atol=1.e-10)
    # Different gauges of the doubly occupied, singly occupied and
    # virtual spaces include deliberate mixing of the spatial core.
    rng = np.random.default_rng(49)
    na, nd = mf.mol.nelec
    z = np.zeros((c.shape[1],)*2)
    for i, j in [(0, nd), (nd, na), (na, len(z))]:
        z[i:j, i:j] = rng.standard_normal((j-i, j-i))
    again = OOMP2(mf, fd.AUX, frozen=1)
    again.kernel(c @ expm(z-z.T))
    assert again.converged and again.cycles == 0
    assert_allclose(again.gradient(), opt.gradient(), rtol=0, atol=2.e-9)
    assert_allclose(again.make_rdm1(), opt.make_rdm1(), rtol=0, atol=2.e-10)
    # Non-Aufbau storage of the initial ROHF orbitals.
    rev = mf.copy()
    rev.mo_coeff = np.asarray(mf.mo_coeff)[:, ::-1]
    rev.mo_occ = np.asarray(mf.mo_occ)[::-1]
    rev.mo_energy = np.asarray(mf.mo_energy)[::-1]
    alt = fd.solve(rev, 'bare', 1)
    assert abs(alt.e_tot-opt.e_tot) < 1.e-11
    assert_allclose(alt.gradient(), opt.gradient(), rtol=0, atol=2.e-8)


def test_options_and_stale_solution():
    mf = fd.reference(fd.molecule('h3'))
    for value in (1, 'yes'):
        with pytest.raises(ValueError, match='boolean'):
            MP2(mf, fd.AUX, rohf_singles=value)
    with pytest.raises(ValueError, match='only'):
        MP2(mf.to_uhf(), fd.AUX, rohf_singles=False)
    with pytest.raises(ValueError, match='fixed-orbital'):
        OOMP2(mf, fd.AUX, rohf_singles=True)
    x = fd.solve(mf, 'bare')
    x.c_os = .8
    with pytest.raises(ValueError, match='changed'):
        x.gradient()
    old = x.mo_spatial
    for c in (x.mo_coeff, 1j*old, np.full_like(old, np.nan), .9*old):
        with pytest.raises(ValueError, match='mo_coeff'):
            x.kernel(c)
        assert not x.converged and x.mo_spatial is None
    x.max_cycle = 0
    x.kernel()
    assert not x.converged
    with pytest.raises(ValueError, match='converge'):
        x.dipole()
    y = fd.solve(mf, 'kappa', fixed=True)
    y.rohf_singles = True
    with pytest.raises(ValueError, match='changed'):
        y.make_rdm1()


def test_zero_correlation_and_closed_limit():
    mf = fd.reference(fd.molecule('nh2'), True)
    for cls in (MP2, OOMP2):
        x = cls(mf, fd.AUX, rohf_singles=False, c_os=0., c_ss=0., frozen=1).run()
        assert x.converged and x.e_corr == 0.
        assert abs(mf.e_tot-x.e_tot) < 1.e-9
        assert_allclose(x.gradient(), mf.nuc_grad_method().kernel(), rtol=0, atol=2.e-8)
    m = fd.reference(fd.molecule('h2o'))
    a = fd.solve(m, 'sigma2')
    b = fd.solve(scf.hf.RHF(m.mol).run(conv_tol=1.e-12), 'sigma2')
    assert abs(a.e_tot-b.e_tot) < 1.e-10
    assert_allclose(a.make_rdm1().sum(axis=0), b.make_rdm1(), rtol=0, atol=2.e-8)
    assert_allclose(a.gradient(), b.gradient(), rtol=0, atol=2.e-8)


def test_native_inputs_and_gradients():
    data = json.loads(native.PATH.read_text())['cases']
    assert native.audit(data) == 72
    assert len(data) == 232 and sum('energy' in v for v in data.values()) == 216
    for name, nf, mode, tag in [('nh2', 1, 'core', 'fc'), ('o2', 0, 'new', 'ae'),
                                ('h3', 0, 'new', 'ae')]:
        row = data[f'{mode}-{name}-bare']
        mf = fd.reference(fd.molecule(name), True)
        slopes = native.energies(data, name, tag, False)
        err = native.exported(mf, row, 'bare', nf, slopes)
        assert max(err[k] for k in ('derivative', 'without', 'energy', 'spin', 'density',
                                    'chain_error', 'modified_error', 'half_step')) < 3.e-8
        assert abs(err['reported']-err['native']) > 1.e-5
        assert err['orbital'] > 1.e-4 and err['printed'] < 1.e-9
        assert fd.solve(mf, 'bare', nf).e_tot < row['energy']-1.e-9
        ref = data[f'fixd{tag}-{name}-0']
        fix = fd.solve(mf, 'bare', nf, fixed=True)
        assert abs(fix.e_tot-ref['energy']) < 2.e-9
        _, der = native.energies(data, name, tag, True)
        # SCF noise in the two native H3 stencils is visible at 1.1e-8.
        assert abs(fix.gradient()[0, 2]-der[0]) < 3.e-8
        assert abs(fix.gradient()[0, 2]-der[1]) < 1.5e-8


@pytest.mark.parametrize('name,fit,nf,kind,fixed', [
    ('nh2', True, 1, 'kappa', False), ('nh2', False, 1, 'scaled', False),
    ('o2', True, 2, 'sigma2', False), ('h3', False, 0, 'sigma', False),
    ('nh2', True, 1, 'small', True), ('hh', False, 0, 'bare', False)])
def test_cuda(name, fit, nf, kind, fixed):
    cp = pytest.importorskip('cupy')
    if not cp.is_available():
        pytest.skip('CUDA device required')
    pytest.importorskip('gpu4pyscf')
    mol = fd.molecule(name)
    cpu = fd.reference(mol, fit)
    gpu = fd.reference(mol, fit, gpu=True) if name == 'nh2' else cpu.to_gpu()
    a, b = [fd.solve(m, kind, nf, fixed) for m in (cpu, gpu)]
    assert abs(a.e_tot-b.e_tot) < 4.e-9
    assert_allclose(a.make_rdm1(), cp.asnumpy(b.make_rdm1()), rtol=0, atol=8.e-8)
    assert_allclose(a.gradient(), b.gradient(), rtol=0, atol=8.e-8)
    if not fixed:
        assert isinstance(b.mo_spatial, cp.ndarray)
        b.kernel(b.mo_spatial)
        assert b.converged and b.cycles == 0
