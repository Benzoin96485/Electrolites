"""Direct RPA energies, densities and gradients (docs/M3_RPA.md), on the host.

    pytest tests/test_rpa.py
"""
import numpy as np
import pytest
from pyscf import df, dft, gto, scf
from pyscf.gw import rpa as cpu_rpa
from pyscf.gw import urpa as cpu_urpa

from electrolites.rpa import RPA, SIGMA, _spline, correlation, quadrature

WATER = 'O 0 0 .05; H 0 -.757 .587; H .1 .79 .55'
JK = 'def2-universal-jkfit'


def solve(xc=None, atom=WATER, charge=0, spin=0, basis='6-31g', fit=None,
          field=None, unrestricted=None, unit='Angstrom'):
    mol = gto.M(atom=atom, basis=basis, charge=charge, spin=spin, unit=unit, verbose=0)
    u = bool(spin) if unrestricted is None else unrestricted
    if xc is None:
        mf = (scf.UHF if u else scf.RHF)(mol)
    else:
        mf = (dft.UKS if u else dft.RKS)(mol, xc=xc)
        mf.grids.level = 1
    if fit:
        mf = mf.density_fit(auxbasis=fit)
    if field is not None:
        h = mf.get_hcore() + np.einsum('x,xij->ij', field, mol.intor('int1e_r'))
        mf.get_hcore = lambda *args: h
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-13, 1e-9, 200
    mf.kernel()
    assert mf.converged
    return mf


def central(e, h):
    return (8 * (e(h) - e(-h)) - e(2 * h) + e(-2 * h)) / (12 * h)


OH2P = dict(charge=1, spin=1)
CASES = {
    'RHF': (dict(), dict()),
    'RKS frozen core': (dict(xc='pbe'), dict(frozen=1)),
    'RKS fitted hybrid': (dict(xc='pbe0', fit=JK), dict()),
    'RKS meta-GGA, fitted exchange energy': (dict(xc='tpss'), dict(exx='fit')),
    'UHF frozen core': (OH2P, dict(frozen=1)),
    'UKS LDA': (dict(xc='lda,vwn', **OH2P), dict()),
    'UKS fitted hybrid': (dict(xc='pbe0', fit=JK, **OH2P), dict(frozen=1)),
    'UKS range-separated': (dict(xc='camb3lyp', **OH2P), dict()),
    'RKS sigma-functional': (dict(xc='pbe'), dict(sigma='PBE_S1')),
    'RKS sigma-functional P1': (dict(xc='pbe'), dict(sigma='PBE_P1')),
}


@pytest.mark.parametrize('name', CASES)
def test_dipole_and_gradient(name):
    ref, opts = CASES[name]
    mp = RPA(solve(**ref), **opts).run()
    mol = mp.mol

    def energy(f):
        return RPA(solve(field=[0, 0, f], **ref), **opts).run().e_tot
    nuc = mol.atom_charges() @ mol.atom_coords()[:, 2]
    assert mp.dip_moment()[2] == pytest.approx(nuc - central(energy, 2e-3), abs=5e-8)

    g = mp.gradient(grid_response=True)
    assert abs(g.sum(axis=0)).max() < 1e-10
    x0 = mol.atom_coords()

    def moved(h):
        x = x0.copy()
        x[2, 1] += h
        atom = [(mol.atom_symbol(i), x[i]) for i in range(3)]
        return RPA(solve(atom=atom, unit='Bohr', **ref), **opts).run().e_tot
    for h in (4e-3, 2e-3):
        assert g[2, 1] == pytest.approx(central(moved, h), abs=5e-8)


@pytest.mark.parametrize('ref', [dict(xc='pbe'), dict(xc='pbe0', **OH2P)])
@pytest.mark.parametrize('frozen', [None, 1])
def test_energy(ref, frozen):
    mf = solve(**ref)
    mp = RPA(mf, frozen=frozen, exx='fit').run()
    p = (cpu_urpa.URPA if ref.get('spin') else cpu_rpa.RPA)(mf, frozen=frozen)
    p.with_df = df.DF(mf.mol, auxbasis=mp.auxbasis)
    p.kernel()
    assert abs(mp.e_corr - p.e_corr) < 1e-10
    assert abs(mp.e_hf - p.e_hf) < 1e-9
    exact = mp.plasmon_energy()
    err = [abs(e - exact) for _, e, _ in mp.quadrature_report((5, 10, 20, 40, 80))]
    assert err[0] > err[1] > err[2] and max(err[3:]) < 2e-9


def test_exact_exchange_energy():
    mf = solve('pbe')
    ref = scf.RHF(mf.mol).energy_tot(mf.make_rdm1())
    assert RPA(mf).run().e_hf == pytest.approx(ref, abs=1e-10)


@pytest.mark.parametrize('ref', [dict(), OH2P])
def test_second_order_is_direct_mp2(ref):
    mf = solve(**ref)
    mp = RPA(mf, frozen=1, sigma='second-order', nw=60).run()
    w = mp._ints
    b = np.concatenate([x.reshape(-1, x.shape[2]) for x in w['b']])
    d = np.concatenate([x.ravel() for x in w['gap']])
    # sum over spin orbitals; a restricted pair stands for four spin pairs
    e2 = -.5 * w['fac']**2 * ((b @ b.T)**2 / (d[:, None] + d)).sum()
    assert mp.e_corr == pytest.approx(e2, abs=1e-10)
    # and the coupling expansion of dRPA itself
    lam, grid = 1e-3, quadrature(60)
    small = [correlation([x * np.sqrt(t) for x in w['b']], w['gap'], w['fac'], grid)
             for t in (lam, 2 * lam)]
    assert (8 * small[0] - small[1]) / (4 * lam**2) == pytest.approx(e2, rel=1e-3)


def test_closed_shell_limit():
    r, u = (RPA(solve('pbe', unrestricted=x), frozen=1).run() for x in (False, True))
    assert abs(r.e_tot - u.e_tot) < 1e-10
    assert abs(r.make_rdm1() - u.make_rdm1().sum(axis=0)).max() < 1e-7
    assert abs(r.gradient() - u.gradient()).max() < 1e-7


def test_degenerate_orbitals():
    """Rotations among the pi orbitals of N2 leave the densities unchanged."""
    mf = solve(atom='N 0 0 0; N 0 0 1.1')
    d0 = RPA(mf).make_rdm1()
    e = mf.mo_energy
    pair = next(i for i in range(6) if abs(e[i] - e[i+1]) < 1e-9)
    c, s = np.cos(.4), np.sin(.4)
    mf.mo_coeff[:, pair:pair+2] = mf.mo_coeff[:, pair:pair+2] @ [[c, -s], [s, c]]
    d1 = RPA(mf).make_rdm1()
    assert abs(d0 - d1).max() < 1e-8


def test_one_electron_self_correlation():
    mf = solve(atom='H 0 0 0', spin=1, basis='cc-pvdz')
    mp = RPA(mf, nw=60).run()
    # one spin-up electron and no exchange in the kernel: E_c is not zero
    assert mp.e_corr < -5e-3
    assert mp.e_corr == pytest.approx(mp.plasmon_energy(), abs=1e-10)
    assert abs(mp.gradient()).max() < 1e-10
    d = mp.make_rdm1()
    assert abs(d[1]).max() < 1e-12
    assert (d[0] * mf.get_ovlp()).sum() == pytest.approx(1, abs=1e-10)


def test_h2_dissociation():
    """dRPA on restricted PBE orbitals removes most of the exact-exchange
    error of stretched H2. The gap is then 1e-3 Eh, which 40 points at the
    default scale do not resolve."""
    atom = RPA(solve('pbe', atom='H 0 0 0', spin=1, basis='cc-pvdz')).run()
    mp = RPA(solve('pbe', atom='H 0 0 0; H 0 0 5', basis='cc-pvdz')).run()
    exact = mp.plasmon_energy()
    assert abs(mp.quadrature_report()[-1][2]) > 1e-5
    assert abs(mp.e_corr - exact) > 1e-3
    mp.kernel(nw=200, x0=.1)
    assert mp.e_corr == pytest.approx(exact, abs=1e-9)
    assert mp.e_hf - 2 * atom.e_hf > .2
    assert abs(mp.e_tot - 2 * atom.e_tot) < .02


def test_unrelaxed_density_trace():
    mf = solve('pbe', **OH2P)
    s = mf.get_ovlp()
    for relaxed in (False, True):
        d = RPA(mf, frozen=1).make_rdm1(relaxed)
        assert np.einsum('sij,ij->s', d, s) == pytest.approx([5, 4], abs=1e-9)


def test_errors():
    mf = solve()
    with pytest.raises(ValueError):
        RPA(mf, sigma='nothing').run()
    with pytest.raises(ValueError):
        RPA(mf, exx='nothing').run()
    with pytest.raises(ValueError):
        RPA(mf, frozen=7).run()
    with pytest.raises(ValueError):
        quadrature(0)
    with pytest.raises(NotImplementedError):
        RPA(scf.ROHF(gto.M(atom='H', spin=1, verbose=0)).run()).run()
    with pytest.raises(NotImplementedError):
        RPA(solve(field=[0, 0, 0])).gradient()
    raw = scf.RHF(mf.mol)
    raw.max_cycle = 1
    raw.kernel()
    with pytest.raises(ValueError):
        RPA(raw).run()


def test_sigma_nodes():
    """All sets: ordered nodes, h = 0 at both ends, continuous h, H = int h."""
    assert set(SIGMA) == {'PBE_S1', 'PBE_S2', 'PBE_W1', 'PBE_P1', 'PBE0_S1', 'PBE0_S2', 'PBE0_W1',
                          'PBE0_W2', 'PBE0_W3', 'TPSS_W1', 'B3LYP_W1'}
    for name, (x, y) in SIGMA.items():
        h, x, y = _spline(name), np.array(x), np.array(y)
        assert len(x) == len(y) and (np.diff(x) > 0).all() and x[0] == y[0] == y[-1] == 0
        assert abs(h(x) - y).max() < 1e-12
        assert abs(h(x[1:-1] * (1 - 1e-9)) - y[1:-1]).max() < 1e-7
        assert abs(h.derivative()(x[-1])) < 1e-10
        t = np.linspace(x[1], x[2], 2001)
        assert abs(np.trapezoid(h(t), t) - h.integrate(x[1], x[2])) < 1e-9
    # the first interval of P1 is linear and joins the spline with the same slope
    h = _spline('PBE_P1')
    assert abs(h(5e-5) - .5 * h(1e-4)) < 1e-15
    assert abs(np.diff(h.derivative()([1e-4 * (1 - 1e-9), 1e-4]))) < 1e-7
