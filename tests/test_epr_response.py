"""EPR response: exact limits, finite fields with GHF/GKS, invariances, ORCA data."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from pyscf import dft, gto, scf
from pyscf.data import nist
from pyscf.scf import addons

from electrolites import epr_response as epr
from electrolites import somf, spin_spin

NH2 = 'N 0 0 0; H .1 .8 .62; H -.05 -.83 .55'
CH2 = 'C 0 0 0; H .1 .95 .32; H -.05 -1.0 .35'
ORIGIN = np.array([.3, -.2, .5])
DATA = Path(__file__).parents[1] / 'benchmarks' / 'data' / 'epr_response_orca7.json'
_cache = {}


def run(atom, spin, xc, basis='6-31g', **kw):
    key = str(atom), spin, xc, str(basis), str(kw)
    if key not in _cache:
        mol = gto.M(atom=atom, basis=basis, spin=spin, verbose=0, **kw)
        mf = scf.UHF(mol) if xc == 'HF' else dft.UKS(mol, xc=xc)
        if xc != 'HF':
            mf.grids.atom_grid = (30, 194)
            mf.grids.prune = None
        _cache[key] = mf.run(conv_tol=1e-13, conv_tol_grad=1e-8, max_cycle=100)
    return _cache[key]


def ghf_density(mf, perturbation):
    """Two-component density with a complex one-electron perturbation."""
    mol = mf.mol
    n = mol.nao
    g = dft.GKS(mol, xc=mf.xc) if hasattr(mf, 'xc') else scf.GHF(mol)
    if hasattr(mf, 'xc'):
        g.grids, g.collinear = mf.grids, 'col'
    h = np.kron(np.eye(2), mf.get_hcore()) + perturbation
    g.get_hcore = lambda *args: h
    dm = np.zeros((2*n, 2*n), complex)
    dm[:n, :n], dm[n:, n:] = mf.make_rdm1()
    g.conv_tol, g.conv_tol_grad, g.max_cycle = 1e-12, 1e-8, 100
    g.kernel(dm)
    assert g.converged
    return g.make_rdm1()


def derivative(mf, op, step):
    """Central differences at two steps and their extrapolation to zero."""
    d = [(ghf_density(mf, h*op) - ghf_density(mf, -h*op))/(2*h) for h in (step, step/2)]
    return d[0], d[1], (4*d[1] - d[0])/3


def assert_quadratic(estimates, exact, tol):
    """The error falls fourfold with half the step and vanishes on extrapolation."""
    e = [abs(np.asarray(x) - exact).max() for x in estimates]
    assert e[2] < tol
    assert e[1] < tol or 3.5 < e[0]/e[1] < 4.5


@pytest.mark.parametrize('atom,spin,xc', [(NH2, 1, 'HF'), (CH2, 2, 'pbe0'), (CH2, 2, 'camb3lyp')])
def test_finite_field(atom, spin, xc):
    """Orbital Zeeman x SOC and PSO x SOC against self-consistent GHF/GKS."""
    mf = run(atom, spin, xc)
    mol, s, n = mf.mol, spin/2, mf.mol.nao
    dm, dms = epr._densities(mf)
    with mol.with_common_orig(ORIGIN):
        zeeman = -.5*mol.intor('int1e_cg_irxp', comp=3, hermi=2)
    for soc in ('exact', 'spin-resolved'):
        z = epr._spin_orbit(mf, dm, dms, soc)
        r = epr.g_tensor(mf, ORIGIN, soc=soc, conv_tol=1e-10)
        exact = (r.contributions['soc_1e'] + r.contributions['soc_2e'])[1]
        ops = np.zeros((3, 2*n, 2*n), complex)
        ops[:, :n, :n], ops[:, n:, n:] = .5j*z
        d = derivative(mf, np.kron(np.eye(2), 1j*zeeman[1]), 2e-3)
        fac = 1e6*nist.G_ELECTRON/s
        assert_quadratic([fac*np.einsum('bij,ji->b', ops, x).real for x in d], exact, 2e-2)
    a = epr.hyperfine_soc(mf, [0], conv_tol=1e-10)
    z = epr._somf(mf, dm, 'exact')
    with mol.with_rinv_origin(mol.atom_coord(0)):
        pso = -mol.intor_asymmetric('int1e_prinvxp', 3)
    unit = (a.g_N[0]*nist.G_ELECTRON/2*nist.ALPHA**2*nist.E_MASS/(2*nist.PROTON_MASS)/s
            * nist.HARTREE2J/nist.PLANCK*1e-6)
    d = derivative(mf, np.kron(np.diag([.5, -.5]), 1j*z[1]), 50.)
    pso = np.array([np.kron(np.eye(2), 1j*p) for p in pso])
    assert_quadratic([unit*np.einsum('bij,ji->b', pso, x).real for x in d], a.A[0, 1], 1e-4)


@pytest.mark.parametrize('xc', ['HF', 'pbe0', 'camb3lyp'])
def test_spin_flip_density(xc):
    """The sum of both spin-flip sources is the GHF response to z s_x."""
    mf = run(CH2, 2, xc)
    n = mf.mol.nao
    z = epr._somf(mf, epr._densities(mf)[0], 'exact')
    f, _ = epr._flip_response(mf, z, epr._reference(mf)[1], np, 1e-10, 60)
    d = derivative(mf, np.kron(np.array([[0, .5], [.5, 0]]), 1j*z[2]), 100.)
    # A global spin rotation of the finite-field solution is symmetric.
    x = [2*(y[n:, :n] - y[n:, :n].T).imag for y in d]
    exact = f.sum(axis=0)[2]
    assert abs(x[2] - (exact - exact.T)).max() < 1e-4*abs(exact).max()


def test_one_electron_atom():
    """Dirac: g(1s) = 2/3 [1 + 2 sqrt(1 - (Z alpha)^2)]. SOMF keeps self-interaction."""
    basis = {'H': [[0, [.03*2.2**k, 1.]] for k in range(20)]}
    mf = run('H 0 0 0', 1, 'HF', basis)
    dirac = 1e6*(2/3*(1 + 2*np.sqrt(1 - nist.ALPHA**2)) - 2)
    for soc in ('1e', 'spin-resolved'):
        r = epr.g_tensor(mf, soc=soc, g_factor=2.)
        np.testing.assert_allclose(r.shift_ppm, dirac*np.eye(3), atol=2e-3)
        assert abs(r.contributions['gauge_2e']).max() < 1e-8
    assert epr.g_tensor(mf).contributions['gauge_2e'][0, 0] > 10


def test_gauge_limit():
    """Common origins and London orbitals share one limit in H2+."""
    basis = {'H': [[k, [a*b**i, 1.]] for k, a, b, n in
                   ((0, .04, 2.2, 13), (1, .05, 2.3, 12), (2, .1, 2.5, 5)) for i in range(n)]}
    mol = gto.M(atom='H 0 0 0; H 0 0 2', unit='B', charge=1, spin=1, basis=basis, verbose=0)
    mf = addons.remove_linear_dep_(scf.UHF(mol), 1e-7).run(conv_tol=1e-13)
    r = [epr.g_tensor(mf, o, soc='1e').shift_ppm for o in ((0, 0, 0), (.8, -.5, 3.), 'giao')]
    assert abs(r[0] - r[1]).max() < 2e-3
    assert abs(r[0] - r[2]).max() < 5e-3


@pytest.mark.parametrize('xc', ['HF', 'pbe', 'camb3lyp'])
def test_invariance(xc):
    """London orbitals are translation invariant; all tensors rotate covariantly."""
    q, _ = np.linalg.qr(np.random.default_rng(3).random((3, 3)))
    q *= np.linalg.det(q)
    mf = run(CH2, 2, 'HF' if xc == 'HF' else xc)
    x = mf.mol.atom_coords()
    moved = [[mf.mol.atom_symbol(i), y] for i, y in enumerate(x @ q.T + [2., -1., 3.])]
    other = run(moved, 2, xc, unit='B')
    tol = 1e-3 if xc == 'HF' else .5
    for kw in (dict(origin='giao'), dict(origin='spin'), dict(origin='nuclear')):
        a, b = epr.g_tensor(mf, **kw), epr.g_tensor(other, **kw)
        for k in a.contributions:
            # Single terms with London orbitals depend on the frame, not their sum.
            if kw['origin'] != 'giao':
                assert abs(q @ a.contributions[k] @ q.T - b.contributions[k]).max() < tol, k
        assert abs(q @ a.shift_ppm @ q.T - b.shift_ppm).max() < tol, kw
        np.testing.assert_allclose(a.principal, b.principal, atol=1e-6*tol)
    a, b = epr.hyperfine_soc(mf).A, epr.hyperfine_soc(other).A
    np.testing.assert_allclose(q @ a @ q.T, b, atol=1e-6 if xc == 'HF' else 1e-3)
    a, b = epr.zfs(mf), epr.zfs(other)
    np.testing.assert_allclose(q @ a.tensor_cm @ q.T, b.tensor_cm,
                               atol=1e-6 if xc == 'HF' else 1e-3)


def test_sum_over_states():
    """A pure functional gives the uncoupled orbital sums."""
    mf = run(CH2, 2, 'pbe')
    z = epr._somf(mf, epr._densities(mf)[0], 'exact')
    r = epr.zfs(mf, spin_spin=None)
    (ca, cb), (ea, eb), (na, nb) = mf.mo_coeff, mf.mo_energy, mf.mol.nelec

    def term(bra, ket, e_bra, e_ket, nv, no):
        m = np.einsum('pa,kpq,qi->kai', bra[:, nv:], z, ket[:, :no])
        return np.einsum('kai,lai,ai->kl', m, m, 1/(e_bra[nv:, None] - e_ket[:no]))

    s = 1.
    unit = nist.HARTREE2WAVENUMBER
    same = term(ca, ca, ea, ea, na, na) + term(cb, cb, eb, eb, nb, nb)
    np.testing.assert_allclose(r.contributions['soc_0'], -same/(4*s*s)*unit, atol=1e-8)
    np.testing.assert_allclose(r.contributions['soc_-1'],
                               term(cb, ca, eb, ea, nb, na)/(2*s*(2*s-1))*unit, atol=1e-8)
    np.testing.assert_allclose(r.contributions['soc_+1'],
                               term(ca, cb, ea, eb, na, nb)/(2*(s+1)*(2*s+1))*unit, atol=1e-8)


def test_coupled_equations_of_neese():
    """J. Chem. Phys. 127, 164112, Eqs. 27-38, solved as dense linear systems."""
    mf = run(CH2, 2, 'pbe0')
    n, ax, s = mf.mol.nao, .25, 1.
    z = epr._somf(mf, epr._densities(mf)[0], 'exact')
    eri = mf.mol.intor('int2e').reshape((n,)*4)
    o = [mf.mo_coeff[k][:, :mf.mol.nelec[k]] for k in (0, 1)]
    v = [mf.mo_coeff[k][:, mf.mol.nelec[k]:] for k in (0, 1)]
    e = [np.split(mf.mo_energy[k], [mf.mol.nelec[k]]) for k in (0, 1)]

    def ints(p, q, r, t, order):
        """(pq|rt), rows (a, i) and columns (b, j)."""
        x = np.einsum('pqrs,pi,qj,rk,sl->ijkl', eri, p, q, r, t, optimize=True)
        x = np.einsum(f'{order}->aibj', x)
        return ax*x.reshape(x.shape[0]*x.shape[1], -1)

    def rhs(a, i):
        return -np.einsum('pa,kpq,qi->aik', v[a], z, o[i]).reshape(-1, 3)

    def gap(a, i):
        return np.diag((e[a][1][:, None]-e[i][0]).ravel())
    want = {}
    # m = 0, Eqs. 33 and 34.  h stands for the real matrix z.
    want['soc_0'] = 0.
    for k in (0, 1):
        m = (gap(k, k) + ints(v[k], o[k], v[k], o[k], 'biaj')
             - ints(o[k], o[k], v[k], v[k], 'jiab'))
        # Eq. 30 contracted with h: sum U (i|h|a) = U . rhs
        want['soc_0'] = want['soc_0'] - rhs(k, k).T @ np.linalg.solve(m, rhs(k, k))/(4*s*s)
    # m = -1 (i alpha driven), Eqs. 37 and 38; m = +1 has the spins exchanged.
    for name, i, w in (('soc_-1', 0, 2*s*(2*s-1)), ('soc_+1', 1, 2*(s+1)*(2*s+1))):
        a = 1-i
        m = np.block([
            [gap(a, i) - ints(o[i], o[i], v[a], v[a], 'jiab'),
             ints(v[i], o[i], v[a], o[a], 'biaj')],
            [ints(v[a], o[a], v[i], o[i], 'biaj'),
             gap(i, a) - ints(o[a], o[a], v[i], v[i], 'jiab')]])
        drive = np.vstack([rhs(a, i), np.zeros_like(rhs(i, a))])
        # Eqs. 31 and 32: the reverse amplitudes enter with a minus sign and (a|h|i).
        left = np.vstack([rhs(a, i), rhs(i, a)])
        want[name] = left.T @ np.linalg.solve(m, drive)/w
    r = epr.zfs(mf, spin_spin=None)
    for name, x in want.items():
        np.testing.assert_allclose(r.contributions[name], .5*(x+x.T)*nist.HARTREE2WAVENUMBER,
                                   atol=1e-7, err_msg=name)


def test_spin_spin_two_electrons():
    """The determinant formula against the active-space integrals of a triplet."""
    mol = gto.M(atom=CH2, basis='6-31g', spin=2, verbose=0)
    mf = scf.ROHF(mol).run(conv_tol=1e-12)
    c = mf.mo_coeff[:, mf.mo_occ == 1]
    t = spin_spin.integrals(mol, c)
    d = .5*(t[:, :, 0, 0, 1, 1] - t[:, :, 0, 1, 1, 0])
    x = epr._spin_spin(mol, c @ c.T, 1., nist.G_ELECTRON)
    np.testing.assert_allclose(x, d, atol=1e-14)
    assert abs(np.trace(x)) < 1e-14
    uhf = run(CH2, 2, 'HF')
    np.testing.assert_allclose(epr._uno_spin_density(uhf, mf.make_rdm1().sum(axis=0)), c @ c.T,
                               atol=1e-8)


def test_pyscf_properties():
    """Spin-resolved Breit-Pauli terms of pyscf-properties, g = 2."""
    uhf = pytest.importorskip('pyscf.prop.gtensor.uhf')
    mf = run(NH2, 1, 'HF')
    ref = uhf.GTensor(mf)
    ref.dia_soc2e = ref.para_soc2e = 'SSO+SOO'
    ref.so_eff_charge, ref.gauge_orig, ref.cphf = False, ORIGIN, True
    mol = mf.mol
    dm = mf.make_rdm1()
    dia = uhf.dia(ref, dm, ORIGIN)
    r = epr.g_tensor(mf, ORIGIN, soc='spin-resolved', g_factor=2.)
    c = r.contributions
    np.testing.assert_allclose(c['mass'] + c['gauge_1e'] + c['gauge_2e'], 1e6*dia, atol=1e-5)
    mol.set_common_origin((0, 0, 0))


@pytest.mark.parametrize('name', ['NH2_PBE_cgo', 'NH2_HF_giao', 'CH2_HF_cgo_cp_direct'])
def test_orca(name):
    data = json.loads(DATA.read_text())
    c = next(x for x in data['cases'] if x['name'] == name)
    e = data['geometry'][c['molecule']]
    mol = gto.M(atom=e['atom'], unit='B', basis='def2-svp', charge=e['charge'],
                spin=e['multiplicity']-1, verbose=0)
    mf = scf.UHF(mol) if c['xc'] == 'HF' else dft.UKS(mol, xc=c['xc'])
    mf.run(conv_tol=1e-12, conv_tol_grad=1e-8)
    r = epr.g_tensor(mf, 'giao' if c['origin'] == 'giao' else ORIGIN)
    v = np.array(c['axes'])
    for k, o in (('mass', 'gRMC'), ('gauge_1e', 'gDSO(1el)'), ('soc_1e', 'gPSO(1el)'),
                 ('soc_2e', 'gPSO(2el)')):
        np.testing.assert_allclose(np.diag(v.T @ r.contributions[k] @ v), c['ppm'][o], atol=.3)
    for a, o in zip(epr.hyperfine_soc(mf).A, c.get('A_orb', ())):
        np.testing.assert_allclose(np.diag(np.array(o['axes']).T @ a @ o['axes']), o['value'],
                                   atol=2e-4)
    if 'D_cm' in c:
        z = epr.zfs(mf, spin_spin='direct')
        assert z.D_cm == pytest.approx(c['D_cm'], abs=3e-6)
        assert z.E_cm/z.D_cm == pytest.approx(c['E_over_D'], abs=3e-6)


@pytest.mark.parametrize('xc', ['HF', 'pbe0', 'camb3lyp'])
def test_gpu(xc):
    cp = pytest.importorskip('cupy')
    try:
        cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('no GPU')
    cpu = run(CH2, 2, xc)
    gpu = cpu.to_gpu()
    gpu.conv_tol, gpu.conv_tol_grad = 1e-12, 1e-8
    gpu.kernel(cp.asarray(cpu.make_rdm1()))
    tol = 1e-3 if xc == 'HF' else .5
    for origin in ('charge', 'giao'):
        if xc == 'camb3lyp' and origin == 'giao':
            with pytest.raises(NotImplementedError, match='range-separated'):
                epr.g_tensor(gpu, origin)
            continue
        np.testing.assert_allclose(epr.g_tensor(gpu, origin).shift_ppm,
                                   epr.g_tensor(cpu, origin).shift_ppm, atol=tol)
    np.testing.assert_allclose(epr.hyperfine_soc(gpu).A, epr.hyperfine_soc(cpu).A, atol=1e-4)
    np.testing.assert_allclose(epr.zfs(gpu).tensor_cm, epr.zfs(cpu).tensor_cm, atol=1e-5)


def test_unsupported():
    mf = run(NH2, 1, 'HF')
    with pytest.raises(ValueError, match='unpaired'):
        epr.zfs(mf)
    with pytest.raises(ValueError, match='origin'):
        epr.g_tensor(mf, 'mass')
    with pytest.raises(ValueError, match='soc'):
        epr.g_tensor(mf, soc='none')
    with pytest.raises(ValueError, match='formula'):
        epr.zfs(run(CH2, 2, 'HF'), formula='x')
    with pytest.raises(NotImplementedError, match='meta-GGA'):
        epr.hyperfine_soc(run(NH2, 1, 'tpss'))
    with pytest.raises(NotImplementedError, match='UHF'):
        epr.g_tensor(scf.ROHF(mf.mol).run())
    with pytest.raises(NotImplementedError, match='hcore'):
        epr.g_tensor(scf.UHF(mf.mol).x2c().run())
    fresh = scf.UHF(mf.mol)
    with pytest.raises(ValueError, match='converge'):
        epr.g_tensor(fresh)
    assert somf.PRESETS.keys() >= {'exact', 'ri1x', '1e'}


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', *sys.argv[1:]]))
