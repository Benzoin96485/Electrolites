"""Relaxed CC3 polarizability against energies of SCF and CC runs in a field."""
import sys
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import cc, scf

sys.path.insert(0, str(Path(__file__).parent))
from test_cc3_response import Reference                     # noqa: E402
from test_cc_triples import CHAIN, WATER, _run              # noqa: E402

from electrolites.cc3_relaxed import dipole, polarizability     # noqa: E402
from electrolites.cc3_response import CC3                   # noqa: E402
from electrolites.cc_triples import IterativeCC             # noqa: E402
from electrolites.multipole import with_field               # noqa: E402

FIVE = '; '.join(CHAIN.split('; ')[:5])


def in_field(mf, field, limit=5e-10):
    """The same SCF solved in a field until the gradient is at rounding level."""
    f = with_field(mf, efield=field)
    f.conv_tol, f.conv_tol_grad, f.max_cycle, f.diis_space = 1e-14, 1e-11, 200, 14
    f.kernel(dm0=mf.make_rdm1())
    assert abs(f.get_grad(f.mo_coeff, f.mo_occ)).max() < limit
    f.converged = True
    return f


def energy(mf, field, frozen):
    """Another implementation (RHF: spin-adapted, UHF: PySCF)."""
    c = IterativeCC(in_field(mf, field, 5e-11), 'cc3', frozen=frozen)
    c.conv_tol, c.conv_tol_normt = 1e-13, 1e-11
    c.run()
    return c.e_tot


@pytest.mark.parametrize('atom, kind, kw, frozen, axis', [
    (CHAIN, 'rhf', {}, None, (1, 0, 0)), (FIVE, 'uhf', dict(spin=1), None, (.6, 0, .8)),
    (WATER, 'rhf', dict(basis='6-31g'), 1, (0, .6, .8)),
    (WATER, 'uhf', dict(basis='6-31g', charge=1, spin=1), 1, (0, 0, 1))])
def test_energy_differences(atom, kind, kw, frozen, axis):
    mf, u = _run(atom, kind=kind, **kw), np.array(axis, float)
    r = polarizability(mf, frozen=frozen or 0, tol=1e-10)
    assert max(r['residual'], r['orbital_residual']) < 1e-8
    e0, curve, slope = energy(mf, 0*u, frozen), [], []
    assert abs(e0-r['e_tot']) < 1e-9
    for h in (.004, .008):
        p, m = (energy(mf, s*h*u, frozen) for s in (1, -1))
        curve.append((2*e0-p-m)/h**2)
        slope.append((m-p)/(2*h))
    assert_allclose((4*slope[0]-slope[1])/3, u @ r['dipole'], atol=3e-7)
    # the error of the extrapolation falls with h**4
    assert_allclose((4*curve[0]-curve[1])/3, u @ r['alpha'] @ u, atol=2e-5)


@pytest.mark.parametrize('kind, kw, method, frozen', [
    ('rhf', {}, 'cc3', 1), ('uhf', dict(charge=1, spin=1), 'cc3', 1),
    ('uhf', dict(charge=1, spin=1), 'ccsd', [[0], [0, 11]]), ('rhf', {}, 'ccsd', [0, 11, 12])])
def test_dipole_differences(kind, kw, method, frozen):
    """First differences of the dipole. Frozen core and frozen virtual orbitals."""
    mf = _run(WATER, basis='6-31g', kind=kind, **kw)
    opt = dict(frozen=frozen, tol=1e-10)
    r = polarizability(mf, method, **opt)
    axes = np.eye(3) if kind == 'rhf' else np.array([[.48, .6, .64]])
    a = np.array([[(dipole(CC3(in_field(mf, h*v), method, **opt))
                    - dipole(CC3(in_field(mf, -h*v), method, **opt)))/(2*h)
                   for v in axes] for h in (.002, .004)])
    assert_allclose((4*a[0]-a[1])/3, axes @ r['alpha'], atol=1e-6)
    assert abs(r['alpha']-CC3(mf, method, **opt).polarizability()['alpha']).max() > 1e-3


def test_fitted_integrals():
    """Exchange and correlation with different fitting sets."""
    mf = _run(WATER, aux='def2-universal-jkfit')
    opt = dict(frozen=1, auxbasis='weigend', tol=1e-10)
    r = polarizability(mf, **opt)
    v, a = np.array([0, 0, 1.]), []
    for h in (.002, .004):
        p, m = (dipole(CC3(in_field(mf, s*h*v), **opt)) for s in (1, -1))
        a.append((p-m)/(2*h))
    assert_allclose((4*a[0]-a[1])/3, r['alpha'][2], atol=1e-6)


def test_ccsd_module():
    from electrolites.cc_polarizability import relaxed_polarizability
    mf = _run(WATER)
    ref = relaxed_polarizability(cc.CCSD(mf, frozen=1).run(conv_tol=1e-12, conv_tol_normt=1e-10))
    r = polarizability(mf, 'ccsd', frozen=1)
    assert_allclose(r['alpha'], ref['alpha'], atol=1e-5)


@pytest.mark.parametrize('kind, spin', [('rhf', 0), ('uhf', 2)])
def test_two_electrons(kind, spin):
    """Full CI does not depend on the orbitals: sum over all states."""
    mf = _run('H 0 0 0; H 0 .3 .8', basis='6-31g', kind=kind, spin=spin)
    calc = CC3(mf, tol=1e-10)
    r, ref = polarizability(calc), Reference(calc)
    e, c = np.linalg.eigh(ref.ham)
    d = np.array([c.T @ x @ c[:, 0] for x in ref.fields])[:, 1:]
    assert_allclose(r['alpha'], (2*d/(e[1:]-e[0])) @ d.T, atol=1e-8)
    fixed = calc.scf_dipole-np.array([c[:, 0] @ x @ c[:, 0] for x in ref.fields])
    assert_allclose(r['dipole'], fixed, atol=1e-8)


def test_gradient_code():
    """The dipole of the determinant projection, frozen core, open shell."""
    from electrolites import projected_grad
    from electrolites.projected_triples import ProjectedTriples
    mf = _run(WATER, kind='uhf', charge=1, spin=1)
    p = ProjectedTriples(mf, 'cc3', frozen=1, device='cpu')
    p.conv_tol, p.conv_tol_residual = 1e-13, 1e-11
    p.kernel()
    ref = projected_grad.kernel(p, gradient=False, tol=1e-10, z_tol=1e-11)
    assert_allclose(dipole(CC3(mf, frozen=1, tol=1e-10)), ref.dipole, atol=1e-8)


def test_spin_cases_and_rotation():
    """RHF against UHF, and LiH along z against an oblique axis."""
    u = np.array([2., 1., -2.])/3
    a, b, c = (polarizability(_run([('Li', (0, 0, 0)), ('H', 1.6*x)], basis='6-31g', kind=k),
                              frozen=1, tol=1e-9)
               for x, k in ((np.array([0, 0, 1.]), 'rhf'), (u, 'rhf'), (u, 'uhf')))
    a = a['alpha']
    assert abs(a[0, 0]-a[1, 1]) < 1e-7
    assert_allclose(b['alpha'], a[0, 0]*(np.eye(3)-np.outer(u, u))+a[2, 2]*np.outer(u, u),
                    atol=1e-7)
    assert_allclose(c['alpha'], b['alpha'], atol=1e-7)
    r, s = (polarizability(_run(CHAIN, kind=k), tol=1e-10) for k in ('rhf', 'uhf'))
    assert_allclose(r['alpha'], s['alpha'], atol=1e-8)
    assert_allclose(r['dipole'], s['dipole'], atol=1e-8)


def test_separated_systems():
    a, b = '; '.join(CHAIN.split('; ')[:4]), 'H 0 0 9000; H 0 .2 9000.9'
    both, one, two = (polarizability(_run(x), tol=1e-10) for x in (a+'; '+b, a, b))
    assert_allclose(both['alpha'], one['alpha']+two['alpha'], atol=1e-6)


def test_errors():
    mf = _run(CHAIN)
    calc = CC3(mf)
    with pytest.raises(ValueError, match='options belong'):
        polarizability(calc, frozen=1)
    with pytest.raises(ValueError, match='options belong'):
        polarizability(calc, 'ccsd')
    with pytest.raises(TypeError):
        polarizability(mf, freq=.1)
    with pytest.raises(TypeError, match='CC3 object'):
        dipole(mf)
    with pytest.raises(ValueError, match='relativistic'):
        polarizability(scf.RHF(mf.mol).x2c().run())
    with pytest.raises(ValueError, match='degenerate'):      # one of two equal atoms
        polarizability(_run('He 0 0 0; He 0 0 40', basis='6-31g'), frozen=1)
    calc.max_memory = 1
    with pytest.raises(MemoryError):
        polarizability(calc)


@pytest.mark.parametrize('kind, kw', [('rhf', {}), ('uhf', dict(charge=1, spin=1))])
def test_gpu(kind, kw):
    try:
        import cupy
        cupy.cuda.runtime.getDeviceCount()
    except Exception:
        pytest.skip('no GPU')
    mf = _run(WATER, basis='6-31g', kind=kind, **kw)
    ref = polarizability(mf, frozen=1, tol=1e-9)
    for x in (mf, mf.to_gpu()):
        r = polarizability(x, frozen=1, tol=1e-9, device='gpu')
        assert r['backend'] == 'gpu'
        assert_allclose(r['alpha'], ref['alpha'], atol=1e-7)
        assert_allclose(r['dipole'], ref['dipole'], atol=1e-8)
