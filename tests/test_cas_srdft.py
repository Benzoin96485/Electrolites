"""Long-range CASSCF/short-range DFT and complex-translated MC-PDFT."""
import numpy as np
import pytest
from scipy.linalg import expm
from scipy.special import erf

from pyscf import dft, fci, gto, lib, mcpdft, mcscf, scf
from pyscf.dft import numint

from electrolites import ct_mcpdft
from electrolites.cas_srdft import CASsrDFT, ShortRangeXC, _numint, _spin_dm, _SpinSolver

WATER = 'O 0 0 .1173; H 0 .7572 -.4692; H 0 -.7572 -.4692'
GWS = 'GGA_X_PBE_ERF_GWS,GGA_C_PBE_ERF_GWS'


def _mol(atom, basis='6-31g', **kwargs):
    return gto.M(atom=atom, basis=basis, verbose=0, **kwargs)


def _run(mc, mu=.4, xc='srPBE', mo=None, **kwargs):
    level = kwargs.pop('level', 2)
    grids = dft.gen_grid.Grids(mc.mol)
    grids.level = level
    sr = CASsrDFT(mc, mu, xc, grids=grids, **kwargs).run(mo)
    assert sr.converged
    return sr


class _Libxc:
    """libxc of PySCF that announces exact exchange for every functional."""

    def __getattr__(self, key):
        return getattr(dft.libxc, key)

    def is_hybrid_xc(self, xc):
        return True


def _kohn_sham(mf, mu, xc='srPBE', lr=1, hyb=0, level=2):
    """PySCF's own range-separated KS with the same functional and grid."""
    ks = (dft.ROKS if mf.mol.spin else dft.RKS)(mf.mol)
    if hasattr(mf, 'with_df'):
        ks = ks.density_fit(auxbasis=mf.with_df.auxbasis)
    ks.xc, ks.grids.level = GWS, level
    ks._numint = _numint(ShortRangeXC(xc, mu), False)
    ks._numint.rsh_and_hybrid_coeff = lambda *a, **k: (mu, lr, hyb)
    ks._numint.libxc = _Libxc()
    ks.conv_tol = 1e-12
    ks.kernel(mf.make_rdm1())
    assert ks.converged
    return ks


@pytest.fixture(scope='module')
def water():
    return scf.RHF(_mol(WATER)).run(conv_tol=1e-12)


@pytest.fixture(scope='module')
def o2():
    return scf.ROHF(_mol('O 0 0 0; O 0 0 1.21', spin=2)).run(conv_tol=1e-12)


# ------------------------------------------------------------- functionals
def _density(n=300, seed=1, polarized=True):
    rng = np.random.default_rng(seed)
    rho = np.zeros((2, 4, n))
    rho[:, 0] = 10 ** (rng.random((2, n)) * 4 - 3)
    rho[:, 1:] = (rng.random((2, 3, n)) - .5) * 3 * rho[:, :1] ** (4 / 3)
    return rho if polarized else rho.sum(axis=0)


def test_srlda_exchange_closed_form():
    n = 10 ** np.linspace(-3, 1.5, 40)
    for mu in (.05, .4, 1.5):
        f = ShortRangeXC('srLDA', mu)
        a = mu / (2 * (3 * np.pi ** 2 * n) ** (1 / 3))
        g = 1 - 8 / 3 * a * (np.sqrt(np.pi) * erf(.5 / a) + (2 * a - 4 * a ** 3)
                             * np.exp(-.25 / a ** 2) - 3 * a + 4 * a ** 3)
        ref = -.75 * (3 / np.pi * n) ** (1 / 3) * g
        assert abs(f._libxc(f.codes[0], n, 0)[0] - ref).max() < 1e-9


def test_functional_limits_and_mu():
    """mu reaches every component; PBE and PW92 at 0, 1/mu^2 at infinity."""
    rho, ni = _density(), numint.NumInt()
    pbe = ni.eval_xc_eff('PBE,PBE', rho, 1, spin=1)[0]
    assert abs(ShortRangeXC('srPBE', 1e-8).eval(rho, 1)[0] - pbe).max() < 2e-6
    lda = ni.eval_xc_eff('LDA,PW', rho[:, 0], 1, spin=1)[0]
    assert abs(ShortRangeXC('srLDA', 1e-8).eval(rho[:, 0], 1)[0] - lda).max() < 2e-7
    for xc, r in (('srPBE', rho), ('srLDA', rho[:, 0])):
        e3, e4 = (ShortRangeXC(xc, mu).eval(r, 1)[0] * mu ** 2 for mu in (3e3, 3e4))
        assert abs(e3 / e4 - 1).max() < 2e-3
    # two different libxc codes for the same uniform-gas correlation
    flat = rho * np.array([1, 0, 0, 0])[:, None]
    for mu in (.1, .4, 2.):
        a, b = ShortRangeXC('srLDA', mu), ShortRangeXC('srPBE', mu)
        assert abs(a._libxc(a.codes[1], rho[:, 0], 1)[0]
                   - b._libxc(b.codes[1], flat, 1)[0]).max() < 1e-9


def _published_srpbe(rho, mu, kappa=.804, alpha_c=2.78):
    """srPBE energy per electron written out from Goll, Werner and Stoll:
    Eqs. (4), (5) of the 2005 article, Eqs. (3), (4), (6) of the 2006 article.
    The uniform-gas parts are those of srLDA."""
    b0, beta0, gamma = .06672455060314922 * np.pi ** 2 / 3, .06672455060314922, \
        (1 - np.log(2)) / np.pi ** 2

    def b_toulouse(m):
        e = np.exp(1 / (4 * m ** 2))
        c1, c2 = 1 + 22 * m ** 2 + 144 * m ** 4, 2 * m ** 2 * (-7 + 72 * m ** 2)
        c3 = -864 * m ** 4 * (-1 + 2 * m ** 2)
        c4 = m ** 2 * (-3 - 24 * m ** 2 + 32 * m ** 4
                       + 8 * m * np.sqrt(np.pi) * erf(1 / (2 * m)))
        return (-c1 + c2 * e) / (c3 + 54 * c4 * e)

    lda = ShortRangeXC('srLDA', mu)
    n, ex = rho[:, 0].sum(axis=0), 0
    for r in rho:                               # Eq. (4): doubled spin densities
        kf = (3 * np.pi ** 2 * 2 * r[0]) ** (1 / 3)
        s, m = np.linalg.norm(2 * r[1:], axis=0) / (2 * kf * 2 * r[0]), mu / (2 * kf)
        b = b0 / (7 / 81) * b_toulouse(m) * np.exp(-19 * m ** 2)
        ex = ex + r[0] / n * lda._libxc(lda.codes[0], 2 * r[0], 0)[0] * (
            1 + kappa - kappa / (1 + b * s ** 2 / kappa))
    ec = lda._libxc(lda.codes[1], rho[:, 0], 1)[0]
    ec0 = numint.NumInt().eval_xc_eff(',PW', rho[:, 0], 1, spin=1)[0]
    zeta = (rho[0, 0] - rho[1, 0]) / n
    phi = ((1 + zeta) ** (2 / 3) + (1 - zeta) ** (2 / 3)) / 2
    ks = np.sqrt(4 * (3 * np.pi ** 2 * n) ** (1 / 3) / np.pi)
    t2 = (np.linalg.norm(rho[:, 1:].sum(axis=0), axis=0) / (2 * phi * ks * n)) ** 2
    beta = beta0 * (ec / ec0) ** alpha_c
    a = beta / (gamma * (np.exp(-ec / (gamma * phi ** 3)) - 1))
    h = gamma * phi ** 3 * np.log(1 + beta * t2 / gamma * (1 + a * t2)
                                  / (1 + a * t2 + a ** 2 * t2 ** 2))
    return ex + ec + h


@pytest.mark.parametrize('mu', [.1, .4, 1., 3.])
def test_srpbe_against_the_published_equations(mu):
    rho = _density()
    # exp(1/4m^2) of the printed form overflows at high density and small mu
    kf = (6 * np.pi ** 2 * rho[:, 0].max(axis=0)) ** (1 / 3)
    rho = rho[..., mu / (2 * kf) > .03]
    assert rho.shape[-1] > 50
    e = ShortRangeXC('srPBE', mu).eval(rho, 1)[0]
    assert abs(e - _published_srpbe(rho, mu)).max() < 1e-12
    # the test resolves the printed kappa = 0.840 and the exponent of 2005
    if mu <= 1:
        assert abs(e - _published_srpbe(rho, mu, kappa=.84)).max() > 1e-6
        assert abs(e - _published_srpbe(rho, mu, alpha_c=2.83)).max() > 1e-6


@pytest.mark.parametrize('xc', ['srLDA', 'srPBE'])
def test_functional_potential(xc):
    rho = _density(60)[:, :1 if xc == 'srLDA' else 4]
    f = ShortRangeXC(xc, .5)

    def energy(r):
        return f.eval(r if xc == 'srPBE' else r[:, 0], 1)[0] * r[:, 0].sum(axis=0)

    v = f.eval(rho if xc == 'srPBE' else rho[:, 0], 1)[1].reshape(rho.shape)
    for s, k in np.ndindex(rho.shape[:2]):
        h = np.zeros_like(rho)
        h[s, k] = 1e-4 * rho[s, 0]
        fd = (energy(rho + h) - energy(rho - h)) / (2 * h[s, k])
        assert abs(fd - v[s, k]).max() < 1e-6


# --------------------------------------------------- spin-density operator
@pytest.mark.parametrize('norb,nelec', [(4, (3, 1)), (4, (3, 2)), (3, (2, 0)), (4, (2, 2))])
def test_spin_operator(norb, nelec):
    """The spin-free operator equals the projected spin-density operator."""
    rng = np.random.default_rng(3)
    v = rng.random((norb, norb))
    v = v + v.T
    solver = lib.set_class(fci.direct_spin1.FCI(), (_SpinSolver, fci.direct_spin1.FCISolver))
    solver.v_act = v
    shape = [fci.cistring.num_strings(norb, n) for n in nelec]
    unit = np.eye(np.prod(shape)).reshape(-1, *shape)
    zero = np.zeros((norb,) * 4)
    op = np.array([solver.contract_2e(zero, c, norb, nelec).ravel() for c in unit])
    bare = np.array([fci.direct_uhf.contract_1e((v, -v), c, norb, nelec).ravel() for c in unit])
    s2 = np.array([fci.spin_op.contract_ss(c, norb, nelec).ravel() for c in unit])
    s = (nelec[0] - nelec[1]) / 2
    w, u = np.linalg.eigh(s2)
    p = u[:, abs(w - s * (s + 1)) < 1e-8]
    assert abs(op - op.T).max() < 1e-12 and abs(op @ s2 - s2 @ op).max() < 1e-12
    assert abs(p.T @ (op - bare) @ p).max() < 1e-12
    c = (p @ rng.random(p.shape[1])).reshape(shape)
    c /= np.linalg.norm(c)
    a, b = fci.direct_spin1.make_rdm1s(c, norb, nelec)
    assert abs(_spin_dm(*fci.direct_spin1.make_rdm12(c, norb, nelec), nelec)
               - (a - b)).max() < 1e-12


# ------------------------------------------------------------ exact limits
@pytest.mark.parametrize('xc,hyb', [('srLDA', 0), ('srPBE', 0), ('srPBE0', .25)])
def test_closed_shell_determinant(water, xc, hyb):
    sr = _run(mcscf.CASSCF(water, 5, 10), xc=xc)
    ks = _kohn_sham(water, .4, xc, hyb=hyb)
    assert abs(sr.e_tot - ks.e_tot) < 1e-8
    assert abs(sr.dm - ks.make_rdm1()).max() < 1e-5
    assert abs(sr.dip_moment() - ks.dip_moment(unit='au', verbose=0)).max() < 1e-5


def test_high_spin_determinant(o2):
    for xc, hyb in (('srPBE', 0), ('srPBE0', .25)):
        sr = _run(mcscf.CASSCF(o2, 2, 2), xc=xc)
        assert abs(sr.e_tot - _kohn_sham(o2, .4, xc, hyb=hyb).e_tot) < 1e-8


def test_density_fitting(water):
    mf = scf.RHF(water.mol).density_fit().run(conv_tol=1e-12)
    sr = _run(mcscf.CASSCF(mf, 5, 10))
    ref = _kohn_sham(mf, .4)
    assert abs(sr.e_tot - ref.e_tot) < 1e-8
    cas, exact = _run(mcscf.CASSCF(mf, 4, 4)), _run(mcscf.CASSCF(water, 4, 4))
    assert 0 < abs(cas.e_tot - exact.e_tot) < 1e-3


def test_mu_to_zero(water):
    """Kohn-Sham: a determinant for any active space."""
    sr = _run(mcscf.CASSCF(water, 4, 4), 1e-5)
    pbe = dft.RKS(water.mol, xc='PBE')
    pbe.grids.level = 2
    pbe.run(conv_tol=1e-11)
    assert abs(sr.e_tot - pbe.e_tot) < 2e-5
    assert abs(sr.e_tot - _kohn_sham(water, 1e-5).e_tot) < 1e-8
    occ = np.linalg.eigvalsh(sr.mc.fcisolver.make_rdm1(sr.ci, 4, 4))
    assert abs(occ - [0, 0, 2, 2]).max() < 1e-6


@pytest.mark.parametrize('spin', [0, 2])
def test_mu_to_infinity(spin):
    """CASSCF, approached as 1/mu^2."""
    mf = scf.RHF(_mol('C 0 0 0; H 0 0.86 .6; H 0 -.86 .6', spin=spin)).run(conv_tol=1e-12)
    mc = mcscf.CASSCF(mf, 4, 4)
    if not spin:
        mc.fix_spin_(ss=0)
    mc.conv_tol = 1e-12
    e = mc.kernel()[0]
    d = [_run(mcscf.CASSCF(mf, 4, 4).fix_spin_(ss=spin / 2 * (spin / 2 + 1)), mu,
              mo=mc.mo_coeff).e_tot - e for mu in (1e3, 2e3)]
    assert 1e-8 < abs(d[0]) < 1e-4 and abs(d[0] / d[1] - 4) < .02
    assert abs((4 * d[1] - d[0]) / 3) < 1e-7


def test_h2_dissociation():
    """Two atoms with a spin-independent functional; closed-shell KS fails."""
    def h2(r):
        mf = scf.RHF(_mol(f'H 0 0 0; H 0 0 {r}', '6-311g')).run()
        return mf, _run(mcscf.CASSCF(mf, 2, 2), level=3).e_tot

    atom = scf.ROHF(_mol('H', '6-311g', spin=1)).run()
    e_atom = _run(mcscf.CASSCF(atom, 1, (1, 0)), level=3, spin_density=False).e_tot
    curve = [h2(r)[1] for r in (.74, 1.5, 3.)]
    mf, far = h2(12.)
    assert curve[0] < curve[1] < curve[2] < far
    assert abs(far - 2 * e_atom) < 1e-6
    assert _kohn_sham(mf, .4, level=3).e_tot > far + .05


# ------------------------------------------------------------- stationarity
def _states(name, water, o2):
    if name == 'singlet':
        return mcscf.CASSCF(water, 4, 4), {}
    if name == 'triplet':
        return mcscf.CASSCF(o2, 4, 6), {}
    if name == 'triplet, hybrid':
        return mcscf.CASSCF(o2, 4, 6), {'xc': 'srPBE0'}
    if name == 'triplet, density only':
        return mcscf.CASSCF(o2, 4, 6), {'spin_density': False}
    mf = water if name == 'singlet average' else o2
    s = mf.mol.spin / 2
    mc = mcscf.CASSCF(mf, 4, 4 if mf is water else 6).fix_spin_(ss=s * (s + 1))
    return mc.state_average_([.5, .3, .2]), {}


@pytest.mark.parametrize('name', ['singlet', 'triplet', 'triplet, hybrid',
                                  'triplet, density only', 'singlet average',
                                  'triplet average'])
def test_stationary_and_gradient(name, water, o2):
    """Gradient against finite differences away from the solution, zero at it."""
    mc, kwargs = _states(name, water, o2)
    sr = _run(mc, **kwargs)
    g = sr.gradient()
    assert abs(g['orbital']).max() < 2e-5
    assert max(abs(x).max() for x in g['ci']) < 2e-5
    assert abs(sr.energy(sr.mo_coeff, sr.ci) - sr.e_tot) < 1e-9
    assert abs(sr.weights @ sr.e_states - sr.e_tot) < 1e-10

    rng = np.random.default_rng(5)
    nmo = sr.mo_coeff.shape[1]
    x = rng.random((nmo, nmo)) - .5
    mo = sr.mo_coeff @ expm(.1 * (x - x.T))
    cis = sr._list(sr.ci)
    kick = [rng.random(c.shape) - .5 for c in cis]
    q = np.linalg.qr(np.array([(c + .3 * k).ravel() for c, k in zip(cis, kick)]).T)[0].T
    cis = [v.reshape(c.shape) for v, c in zip(q, cis)]

    def wrap(c):
        return list(c) if sr.averaged else c[0]

    g = sr.gradient(mo, wrap(cis))
    r = rng.random(g['orbital'].size) - .5
    rot = sr.mc.unpack_uniq_var(r)
    d = [rng.random(c.shape) - .5 for c in cis]
    d = [y - np.vdot(c, y) * c for c, y in zip(cis, d)]
    for h, tol in ((1e-3, 1e-4), (1e-4, 1e-6)):
        e = [sr.energy(mo @ expm(t * rot), wrap(cis)) for t in (h, -h)]
        assert abs((e[0] - e[1]) / (2 * h) - g['orbital'] @ r) < tol
        e = [sr.energy(mo, wrap([(c + t * y) / np.linalg.norm(c + t * y)
                                 for c, y in zip(cis, d)])) for t in (h, -h)]
        assert abs((e[0] - e[1]) / (2 * h)
                   - sum(np.vdot(a, y) for a, y in zip(g['ci'], d))) < tol


def test_state_average(water):
    """One nonzero weight is the state-specific result; state energies."""
    def cas():
        return mcscf.CASSCF(water, 4, 4).fix_spin_(ss=0)

    one = _run(cas())
    sa = _run(cas().state_average_([1., 0.]))
    assert abs(sa.e_tot - one.e_tot) < 1e-8
    assert abs(sa.e_states[0] - sa.e_states_ss[0]) < 1e-9
    assert sa.e_states[1] > sa.e_states[0]
    # the linearized and the state-density energies differ at second order
    sa = _run(cas().state_average_([.5, .5]))
    assert 1e-5 < abs(sa.e_states - sa.e_states_ss).max() < .1


def test_casci_and_invariance(water):
    """CASCI with fixed orbitals; rotations of active orbitals; rigid motion."""
    sr = _run(mcscf.CASSCF(water, 4, 4))
    ci = _run(mcscf.CASCI(water, 4, 4), mo=sr.mo_coeff)
    assert abs(ci.e_tot - sr.e_tot) < 1e-9
    mo = sr.mo_coeff.copy()
    x = np.random.default_rng(2).random((4, 4))
    mo[:, 3:7] = mo[:, 3:7] @ expm(x - x.T)
    assert abs(_run(mcscf.CASCI(water, 4, 4), mo=mo).e_tot - sr.e_tot) < 1e-9
    a = expm(np.array([[0, .3, -.5], [-.3, 0, .7], [.5, -.7, 0]]))
    mol = water.mol.set_geom_(water.mol.atom_coords() @ a + 1.3, unit='Bohr', inplace=False)
    moved = _run(mcscf.CASSCF(scf.RHF(mol).run(conv_tol=1e-12), 4, 4), level=5)
    assert abs(moved.e_tot - _run(mcscf.CASSCF(water, 4, 4), level=5).e_tot) < 2e-6


def test_rejected_input(water, o2):
    with pytest.raises(ValueError, match='short-range functional'):
        CASsrDFT(mcscf.CASSCF(water, 2, 2), xc='PBE')
    with pytest.raises(ValueError, match='mu must be'):
        CASsrDFT(mcscf.CASSCF(water, 2, 2), mu=0)
    with pytest.raises(ValueError, match='one-step'):
        CASsrDFT(mcscf.CASSCF(water, 2, 2).newton())
    mc = mcscf.CASCI(water, 4, 4)
    mc.fcisolver.nroots = 2
    with pytest.raises(ValueError, match='several roots'):
        CASsrDFT(mc)
    # the quartet ground state of N with Ms = 1/2
    atom = scf.RHF(_mol('N', spin=1)).run()
    with pytest.raises(ValueError, match='S = Ms'):
        CASsrDFT(mcscf.CASCI(atom, 3, 3)).run()
    # PySCF's penalty solver can end in the wrong spin
    with pytest.raises(ValueError, match='fix_spin_'):
        CASsrDFT(mcscf.CASCI(o2, 4, 4).fix_spin_(ss=6)).run()


# ------------------------------------------------------------ ctMC-PDFT
def test_translated_energy_density():
    """Real zeta against libxc, imaginary zeta by analyticity."""
    rng, ni = np.random.default_rng(0), numint.NumInt()
    n, z = 10 ** (rng.random(400) * 6 - 4), rng.random(400)
    z[:2] = 0, 1
    g = n ** (4 / 3) * rng.random(400) * 5
    rho = np.zeros((2, 4, 400))
    for s, y in enumerate((1 + z, 1 - z)):
        rho[s, 0], rho[s, 1] = n * y / 2, g * y / 2
    for xc, codes in (('LDA', ('LDA,', ',VWN')), ('PBE', ('PBE,', ',PBE'))):
        out = ct_mcpdft.energy_density(n, g * g, 1 - z * z, xc)
        for e, code in zip(out, codes):
            ref = n * ni.eval_xc(code, rho if xc == 'PBE' else rho[:, 0], spin=1, deriv=0)[0]
            assert abs(e / ref - 1).max() < 1e-6
        # polynomial continuation in zeta^2 from the real side
        t = np.cos(np.pi * (np.arange(14) + .5) / 14) * .3 + .3
        for part in (0, 1):
            y = np.array([ct_mcpdft.energy_density(n[2:], g[2:] ** 2, 1 - u + 0 * n[2:], xc)[part]
                          for u in t]) / n[2:] ** (4 / 3)
            fit = np.polynomial.polynomial.polyfit(t, y, 13)
            ref = ct_mcpdft.energy_density(n[2:], g[2:] ** 2, 1.1 + 0 * n[2:], xc)[part]
            assert abs(np.polynomial.polynomial.polyval(-.1, fit)
                       - ref / n[2:] ** (4 / 3)).max() < 1e-5


def test_ct_mcpdft():
    mf = scf.RHF(_mol('N 0 0 0; N 0 0 1.6')).run(conv_tol=1e-12)
    # one determinant: R <= 1, both translations are the KS functional
    hf = mcscf.CASCI(mf, 2, 4).run()
    rho = mf.make_rdm1()
    ks = dft.RKS(mf.mol, xc='PBE')
    ks.grids.level = 4
    ref = ks.energy_tot(rho)
    for f in ('tPBE', 'ctPBE'):
        assert abs(ct_mcpdft.energy(hf, f)['e_tot'] - ref) < 5e-6
    mc = mcscf.CASSCF(mf, 6, 6)
    mc.fcisolver.conv_tol = 1e-13
    mc = mc.state_average_([.5, .5]).run()
    for ot in ('tLDA', 'tPBE', 'tPBE0'):
        pd = mcpdft.CASCI(mf, {'tLDA': 'tLDA,VWN'}.get(ot, ot), 6, 6, grids_level=4)
        pd.fcisolver.nroots, pd.fcisolver.conv_tol = 2, 1e-13
        pd.kernel(mc.mo_coeff)
        for k in range(2):
            r = ct_mcpdft.energy(mc, ot, state=k)
            assert abs(r['e_tot'] - pd.e_tot[k]) < 1e-6
            assert abs(r['e_mcscf'] - mc.e_states[k]) < 1e-8
    a, b = (ct_mcpdft.energy(mc, f) for f in ('tPBE', 'ctPBE'))
    assert a['fraction_complex'] > .01 and 1e-5 < abs(a['e_tot'] - b['e_tot']) < 1e-2
    x = ct_mcpdft.energy(mc, 'ctPBE0', hybrid='exchange')
    assert abs(x['e_tot'] - b['e_tot'] - .25 * (x['e_x_exact'] - b['e_x'])) < 1e-9
    with pytest.raises(ValueError, match='functional'):
        ct_mcpdft.energy(mc, 'ctBLYP')


@pytest.mark.parametrize('atom,cas,ct', [('O', 51.5, 43.7), ('C', 36.4, 32.7),
                                         ('Si', 25.0, 19.3)])
def test_published_singlet_triplet_splitting(atom, cas, ct):
    """Rodrigues, Scott and Delcey (2023), Table 3, minimal CAS(2,2)/cc-pVDZ:
    reference value plus error, kcal/mol.  The open-shell singlet has R > 1."""
    mf = scf.ROHF(gto.M(atom=atom, basis='cc-pvdz', spin=2, verbose=0)).run(conv_tol=1e-11)
    e = []
    for nelec, ss in (((1, 1), 0), ((2, 0), 2)):
        mc = mcscf.CASSCF(mf, 2, nelec)
        mc.fcisolver.spin = nelec[0] - nelec[1]
        mc.fix_spin_(shift=.5, ss=ss)
        mc.conv_tol = 1e-10
        mc.kernel()
        e.append((mc.e_tot, ct_mcpdft.energy(mc, 'ctPBE')['e_tot'],
                  ct_mcpdft.energy(mc, 'tPBE')['e_tot']))
    gap = 627.5095 * (np.array(e[0]) - e[1])
    assert abs(gap[:2] - [cas, ct]).max() < .11
    assert gap[1] - gap[2] > 5                  # the real translation is far lower


# --------------------------------------- published variants, on-top functionals
def test_vwn5_correlation(o2):
    """VWN5 at mu = 0, derivatives, and the PW92 result at large mu."""
    rho = _density(200)[:, 0]
    f = ShortRangeXC('srLDA', .5, 'VWN5')
    ref = numint.NumInt().eval_xc_eff('LDA,VWN', rho, 1, spin=1)[0]
    assert abs(ShortRangeXC('srLDA', 1e-8, 'VWN5').eval(rho, 1)[0] - ref).max() < 2e-7
    v = f.eval(rho, 1)[1].reshape(rho.shape)
    for s in (0, 1):
        h = np.zeros_like(rho)
        h[s] = 1e-4 * rho[s]
        fd = [f.eval(rho + t * h, 1)[0] * (rho + t * h).sum(axis=0) for t in (1, -1)]
        assert abs((fd[0] - fd[1]) / (2 * h[s]) - v[s]).max() < 1e-6
    a, b = (ShortRangeXC('srLDA', 50., c).eval(rho, 1)[0] for c in ('PW92', 'VWN5'))
    assert abs(a - b).max() < 1e-7
    with pytest.raises(ValueError, match='PW92'):
        ShortRangeXC('srPBE', .4, 'VWN5')
    sr = _run(mcscf.CASSCF(o2, 4, 6), xc='srLDA', correlation='VWN5')
    assert abs(sr.gradient()['orbital']).max() < 2e-5


def test_spinfree_exchange(water, o2):
    """-1/4 Tr D K[D]: stationary, above the spin-resolved one, equal for singlets."""
    a, b = (_run(mcscf.CASSCF(o2, 4, 6), xc='srPBE0', exchange=x) for x in ('spin', 'spinfree'))
    assert b.e_tot - a.e_tot > 1e-2
    g = b.gradient()
    assert abs(g['orbital']).max() < 2e-5 and abs(g['ci'][0]).max() < 2e-5
    mo, c = b.mo_coeff, b.ci
    x = np.zeros((mo.shape[1],) * 2)
    x[1, 9], x[9, 1] = 1, -1
    h = 1e-3
    fd = [b.energy(mo @ expm(.1 * x + t * x), c) for t in (h, -h)]
    g = b.gradient(mo @ expm(.1 * x), c)['orbital'] @ b.mc.pack_uniq_var(x)
    assert abs(g) > 1e-3 and abs((fd[0] - fd[1]) / (2 * h) - g) < 1e-4
    a, b = (_run(mcscf.CASSCF(water, 4, 4), xc='srPBE0', exchange=x) for x in ('spin', 'spinfree'))
    assert abs(a.e_tot - b.e_tot) < 1e-9


@pytest.mark.parametrize('mu', [.05, .4, 2., 20.])
def test_short_range_translation(mu):
    """Real zeta against libxc for every component; smooth through zeta = 0."""
    rng = np.random.default_rng(0)
    n, z = 10 ** (rng.random(400) * 6 - 4), rng.random(400)
    z[:2] = 0, 1
    g = n ** (4 / 3) * rng.random(400) * 5
    rho = np.zeros((2, 4, 400))
    for s, y in enumerate((1 + z, 1 - z)):
        rho[s, 0], rho[s, 1] = n * y / 2, g * y / 2
    for xc in ('LDA', 'PBE'):
        f = ShortRangeXC('sr' + xc, mu)
        e = sum(ct_mcpdft.energy_density(n, g * g, 1 - z * z, xc, mu=mu, correlation='PW92'))
        assert abs(e / n - f.eval(rho if xc == 'PBE' else rho[:, 0], 1)[0]).max() < 5e-9
        t = np.cos(np.pi * (np.arange(14) + .5) / 14) * .3 + .3
        y = np.array([sum(ct_mcpdft.energy_density(n[2:], g[2:] ** 2, 1 - u + 0 * n[2:], xc, mu=mu))
                      for u in t]) / n[2:] ** (4 / 3)
        ref = sum(ct_mcpdft.energy_density(n[2:], g[2:] ** 2, 1.1 + 0 * n[2:], xc, mu=mu))
        fit = np.polynomial.polynomial.polyfit(t, y, 13)
        assert abs(np.polynomial.polynomial.polyval(-.1, fit) - ref / n[2:] ** (4 / 3)).max() < 1e-5


@pytest.mark.parametrize('mu', [0, .4])
@pytest.mark.parametrize('xc', ['LDA', 'PBE'])
def test_translated_derivatives(xc, mu):
    rng = np.random.default_rng(1)
    n, r = 10 ** (rng.random(300) * 5 - 4), 3 * rng.random(300)
    args = [n, n ** (8 / 3) * rng.random(300) * 20, r]
    for cplx in (True, False):
        out = ct_mcpdft.energy_derivatives(*args, xc, cplx, mu)
        for k in range(3):
            lo, hi = list(args), list(args)
            h = 1e-4 * args[k]
            lo[k], hi[k] = args[k] - h, args[k] + h
            e = [ct_mcpdft.energy_density(*x, xc, cplx, mu) for x in (hi, lo)]
            ok = abs(r - 1) > 1e-3
            for i in (0, 1):
                fd = (e[0][i] - e[1][i]) / (2 * h)
                assert abs((fd - out[i][k + 1]) * args[k] / n ** (4 / 3))[ok].max() < 1e-6


def test_translation_identities(water, o2):
    """Pi = 2 rho_a rho_b of a determinant: sr-ct equals the parent functional
    for closed shells, and sr-ctLDA also for high spin."""
    for xc in ('srLDA', 'srPBE', 'srPBE0'):
        for mu in (.4, 2.):
            sr = _run(mcscf.CASSCF(water, 5, 10), mu, xc)
            for cplx in (True, False):
                t = sr.translated(cplx)
                assert abs(t['e_states_ss'][0] - sr.e_tot) < 1e-7
                assert abs(t['e_states'][0] - sr.e_tot) < 1e-7
    for c in ('PW92', 'VWN5'):
        sr = _run(mcscf.CASSCF(o2, 2, 2), 1., 'srLDA', correlation=c)
        assert abs(sr.translated()['e_states_ss'][0] - sr.e_tot) < 1e-7


@pytest.mark.parametrize('functional,hybrid', [('ctLDA', 'mcscf'), ('ctPBE', 'mcscf'),
                                               ('tPBE', 'mcscf'), ('ctPBE0', 'mcscf'),
                                               ('ctPBE0', 'spinfree')])
def test_ci_linearization(functional, hybrid):
    """CI-ct: the derivative of the energy along a CI rotation, the energy at
    the expansion point, orthogonality, and the bound by the state energies."""
    mf = scf.RHF(_mol('N 0 0 0; N 0 0 1.6')).run(conv_tol=1e-12)
    mc = mcscf.CASCI(mf, 4, 4).fix_spin_(ss=0)
    mc.fcisolver.conv_tol = 1e-11
    mc.kernel()
    grids = dft.gen_grid.Grids(mf.mol)
    grids.level = 1
    e, ci = ct_mcpdft.ci_energies(mc, functional, grids, hybrid)
    c0 = mc.ci

    def direct(c):
        mc.ci = c
        return ct_mcpdft.energy(mc, functional, grids=grids, hybrid=hybrid)['e_tot']

    # <c|H|c> through the solver's inputs
    seen = {}
    solve = ct_mcpdft.solve_linearized
    try:
        ct_mcpdft.solve_linearized = lambda m, h, w, e0, k: seen.update(h=h, w=w, e0=e0) or (0, 0)
        ct_mcpdft.ci_energies(mc, functional, grids, hybrid)
    finally:
        ct_mcpdft.solve_linearized = solve

    def linear(c):
        a, b = fci.direct_spin1.make_rdm12(c, 4, mc.nelecas)
        return seen['e0'] + np.sum(seen['h'] * a) + .5 * np.sum(seen['w'] * b)

    assert abs(linear(c0) - direct(c0)) < 1e-9
    d = np.random.default_rng(0).random(c0.shape) - .5
    d -= np.vdot(c0, d) * c0
    d *= .3 / np.linalg.norm(d)
    h = 1e-3
    pts = [(c0 + t * d) / np.linalg.norm(c0 + t * d) for t in (h, -h)]
    fd, li = ((f(pts[0]) - f(pts[1])) / (2 * h) for f in (direct, linear))
    mc.ci = c0
    assert abs(fd - li) < 1e-6 and abs(fd) > 1e-4
    assert e[0] <= linear(c0) + 1e-10


def test_translated_average():
    """CI-sr-ct of a complete singlet space: the trace is the functional at the
    averaged densities; the states stay orthogonal."""
    mf = scf.RHF(_mol('C 0 0 .67; C 0 0 -.67; H 0 .93 1.23; H 0 -.93 1.23; '
                      'H 0 .93 -1.23; H 0 -.93 -1.23')).run(conv_tol=1e-12)
    sr = _run(mcscf.CASSCF(mf, 2, 2).fix_spin_(ss=0, shift=1.).state_average_([1 / 3] * 3))
    t = sr.translated()
    s = np.einsum('iab,jab->ij', *2 * (np.array(t['ci']),))
    assert abs(s - np.eye(3)).max() < 1e-8
    assert 1e-5 < abs(t['e_states'] - t['e_states_ss']).max() < .02
    mc = sr.mc
    a, b = mc.fcisolver.make_rdm12(sr.ci, 2, mc.nelecas)
    total = ct_mcpdft.on_top_xc(mc, sr.mo_coeff, a, b, sr.grids, 'PBE', mu=.4)
    ref = sr.e_lr + sr.e_srh + total[0] + total[1]
    assert abs(t['e_states'].mean() - ref) < 1e-9
    mc = mcscf.CASSCF(mf, 2, 2).fix_spin_(ss=0, shift=1.).state_average_([1 / 3] * 3)
    mc.kernel(sr.mo_coeff)
    e, ci = ct_mcpdft.ci_energies(mc, 'ctPBE')
    assert len(e) == 3 and np.all(np.diff(e) > 0)
    with pytest.raises(ValueError, match='spin free'):
        ct_mcpdft.ci_energies(mc, 'ctPBE0', hybrid='exchange')


def test_ct_rejects_wrong_spin(o2):
    """PySCF's spin penalty can converge a state of another spin."""
    mc = mcscf.CASCI(o2, 4, 4).fix_spin_(ss=6)
    mc.kernel()
    for f in (ct_mcpdft.energy, ct_mcpdft.ci_energies):
        with pytest.raises(ValueError, match='fix_spin_'):
            f(mc, 'ctLDA')


# ------------------------------------------------------------------- GPU
def _gpu():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def test_isolated_nan():
    """libxc exchange is NaN at this density, but regular next to it."""
    rho = np.array([.15468628347345834, -.12412456, .1391553, -.22590576])[:, None]
    f = ShortRangeXC('srPBE', 1000.)
    (e, v), (e1, v1) = (f.eval(rho * s, 0) for s in (1, 1 + 1e-6))
    assert e[0] < 0
    assert abs(e / e1 - 1).max() < 1e-5 and abs(v[0] / v1[0] - 1).max() < 1e-5


@pytest.mark.skipif(not _gpu(), reason='needs a GPU')
@pytest.mark.parametrize('df', [True, False])
@pytest.mark.parametrize('spin', [0, 2])
def test_gpu(df, spin):
    """Density-fitted CASSCF; exact CASCI (many direct J/K builds are slow
    for a small molecule on the GPU)."""
    from electrolites import casscf_gpu
    from gpu4pyscf import scf as gscf
    from pyscf.df import make_auxbasis
    mol = _mol('O 0 0 0; O 0 0 1.21', 'def2-svp', spin=2) if spin else _mol(WATER, 'def2-svp')
    ncas, ne = 4, 6 if spin else 4
    mf = (scf.ROHF if spin else scf.RHF)(mol)
    aux = make_auxbasis(mol) if df else None
    if df:
        mf = mf.density_fit(auxbasis=aux)
    mf.run(conv_tol=1e-12)
    gmf = (gscf.ROHF if spin else gscf.RHF)(mol).run(conv_tol=1e-11)
    kind = 'CASSCF' if df else 'CASCI'

    def cas(gpu):
        if gpu:
            return getattr(casscf_gpu, kind)(gmf, ncas, ne, auxbasis=aux, density_fit=df)
        return getattr(mcscf, kind)(mf, ncas, ne)

    for xc in ('srLDA', 'srPBE0'):
        cpu, gpu = (CASsrDFT(cas(g), xc=xc).run(mf.mo_coeff) for g in (0, 1))
        assert cpu.converged and gpu.converged
        assert abs(cpu.e_tot - gpu.e_tot) < 1e-7
        g = gpu.gradient()
        assert abs(g['orbital'] if df else g['ci'][0]).max() < 2e-5
        t, u = cpu.translated(), gpu.translated()
        assert abs(t['e_states_ss'] - u['e_states_ss']).max() < 1e-6
        assert abs(t['e_states'] - u['e_states']).max() < 1e-6
    a, b = (cas(g) for g in (0, 1))
    a.kernel(mf.mo_coeff)
    b.kernel(mf.mo_coeff)
    x, y = (ct_mcpdft.energy(m, 'ctPBE0', hybrid='exchange')['e_tot'] for m in (a, b))
    assert abs(x - y) < 1e-6
    x, y = (ct_mcpdft.ci_energies(m, 'ctPBE0')[0] for m in (a, b))
    assert abs(x - y).max() < 1e-6
