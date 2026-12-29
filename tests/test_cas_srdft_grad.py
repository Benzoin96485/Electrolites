"""Analytic CAS-srDFT forces against independent energy calculations."""
import numpy as np
import pytest
from pyscf import dft, gto, mcscf, scf
from pyscf.dft import numint

from benchmarks.cas_srdft_grad import finite_differences, overlaps, solve
from electrolites.cas_srdft import CASsrDFT
from electrolites.cas_srdft_grad import _fit_response


def test_water_potential_near_null_modes(monkeypatch):
    """Replay a real eight-vector step independently of SCF or device rounding."""
    import json
    from pathlib import Path
    from electrolites.cas_srdft import _PotentialDIIS

    path = Path(__file__).resolve().parents[1]/'benchmarks'/'data'/'cas_srdft_diis.json'
    values = json.loads(path.read_text())['gram']
    h = np.ones((9, 9))
    h[0, 0] = 0.
    i, j = np.tril_indices(8)
    h[i+1, j+1] = h[j+1, i+1] = values
    diis = _PotentialDIIS()
    diis._H = h.copy()
    # Unit vectors make the extrapolated vector equal to the coefficients.
    monkeypatch.setattr(diis, 'get_vec', lambda i: np.eye(8)[i])
    c = diis.extrapolate(8)
    assert abs(c.sum()-1) < 1.e-13 and np.linalg.norm(c) < 1.
    # Orthogonality to the seven independent sum-preserving directions.
    assert abs(np.diff(h[1:, 1:] @ c)).max() < 1.e-13


@pytest.mark.parametrize('duplicate', [False, True])
def test_potential_diis_factorization(monkeypatch, duplicate):
    from pyscf import lib
    from electrolites.cas_srdft import _PotentialDIIS

    # Three independent residuals of lengths 1, 2, 3 give coefficients
    # proportional to their inverse squares. A duplicate splits the weight.
    errors = np.diag([1., 2., 3.])
    if duplicate:
        errors = errors[[0, 1, 2, 0]]
    vectors = np.eye(len(errors))
    expected = np.array([1., .25, 1./9.])
    if duplicate:
        expected = np.array([.5, .25, 1./9., .5])
    expected /= expected.sum()

    def fail(self, nd=None):
        raise np.linalg.LinAlgError('simulated DIIS failure')

    diis = _PotentialDIIS()
    monkeypatch.setattr(lib.diis.DIIS, 'extrapolate', fail)
    for x, e in zip(vectors, errors):
        out = diis.update(x, xerr=e)
    np.testing.assert_allclose(out, expected, atol=3.e-14, rtol=0)
    assert abs(out.sum()-1) < 1.e-14
    diis._H[1, 1] = np.nan
    with pytest.raises(np.linalg.LinAlgError, match='simulated'):
        diis.extrapolate()


def test_potential_diis_stationarity(monkeypatch):
    from pyscf import lib
    from electrolites.cas_srdft import _PotentialDIIS

    original = lib.diis.DIIS.extrapolate
    calls = []

    def fail(self, nd=None):
        if isinstance(self, _PotentialDIIS):
            calls.append(nd)
            raise np.linalg.LinAlgError('simulated DIIS failure')
        return original(self, nd)

    ref = solve('water-df')
    expected = ref.nuc_grad_method().kernel()
    monkeypatch.setattr(lib.diis.DIIS, 'extrapolate', fail)
    sr = solve('water-df')
    assert sr.converged and len(calls) > 1
    assert abs(sr.e_tot - ref.e_tot) < 1.e-10
    np.testing.assert_allclose(sr.nuc_grad_method().kernel(), expected, atol=3.e-8, rtol=0)


@pytest.mark.parametrize('rank', [3, 5])
def test_metric_frechet(rank):
    rng = np.random.default_rng(231)
    u = np.linalg.qr(rng.normal(size=(5, 5)))[0]
    metric = (u*np.array([.04, .15, .9, 2.5, 4.1])) @ u.T
    dv = rng.normal(size=(5, 5))
    dv = dv + dv.T
    raw, db = rng.normal(size=(2, 5, 2, 2))
    gamma, lam = _fit_response(metric, raw, rank, lambda x: x[None], np)
    deriv = np.sum(gamma[0]*db)-.5*np.sum(lam[0]*dv)

    def energy(t):
        w, c = np.linalg.eigh(metric+t*dv)
        v = c[:, -rank:].T @ (raw+t*db).reshape(5, -1)
        return .5*np.sum(v**2/w[-rank:, None])

    slopes = [(energy(h)-energy(-h))/(2*h) for h in (2.e-5, 1.e-5)]
    assert deriv == pytest.approx((4*slopes[1]-slopes[0])/3, abs=3.e-7)
    if rank < 5:
        # Freezing the retained subspace omits off-diagonal blocks.
        flat = gamma.reshape(5, -1)
        assert abs(np.sum((lam[0]-flat @ flat.T)*dv)) > .01


@pytest.mark.parametrize('case', ['h2', 'beh', 'lih-sa', 'water', 'o2', 'o2-free', 'water-df'])
def test_reoptimized_energies(case):
    sr = solve(case, level=0)
    grad = sr.nuc_grad_method()
    g = grad.kernel()
    assert g.shape == (sr.base.mol.natm, 3)
    assert all(v < 2.e-5 for v in grad.residuals.values())
    assert abs(g.sum(axis=0)).max() < 1.e-9
    np.testing.assert_allclose(sum(grad.components.values()), g, atol=1.e-12)
    x = np.zeros_like(g)
    x[1, 2] = 1.
    steps, value, overlap = finite_differences(case, sr, x, level=0)
    assert overlap > .999
    assert abs(value-g[1, 2]) < 3.e-7, (steps, g)
    if case == 'lih-sa':
        assert sr.averaged and np.allclose(sr.weights, [.7, .3])
        assert abs(sr.weights @ sr.e_states-sr.e_tot) < 1.e-11


def _quadrature(sr, mol, coords, weights):
    f = sr.functional
    ao = numint.eval_ao(mol, coords, deriv=int(f.xctype == 'GGA'))
    d, m = sr.dm, sr.spin_dm
    densities = [.5*(d+m), .5*(d-m)] if sr.spin_density else [d]
    rho = np.array([numint.eval_rho(mol, ao, dm, xctype=f.xctype, hermi=1) for dm in densities])
    total = rho.sum(axis=0)
    e = f.eval(rho if sr.spin_density else rho[0], int(sr.spin_density))[0]
    return weights @ (e*(total if total.ndim == 1 else total[0]))


def _fixed_parts(sr, t):
    """Change each explicit AO term separately, with no variational relaxation."""
    ref = sr.base.mol
    xyz = ref.atom_coords()
    xyz[1, 2] += t
    mol = ref.set_geom_(xyz, unit='Bohr', inplace=False)
    mc, mo = sr.mc, sr.mo_coeff
    ca = mo[:, mc.ncore:mc.ncore+mc.ncas]
    d1, d2 = mc.fcisolver.make_rdm12(sr.ci, mc.ncas, mc.nelecas)
    da = ca @ d1 @ ca.T
    d, m = sr.dm, sr.spin_dm
    # Independent dense ERIs are practical for these small tests only.
    full = mol.intor('int2e')
    with mol.with_range_coulomb(sr.mu):
        lr = mol.intor('int2e')
    short = full-lr

    def j(eri, p):
        return .5*np.einsum('ijkl,ij,kl', eri, p, p)

    def k(eri, p):
        return .5*np.einsum('ijkl,ik,jl', eri, p, p)

    def mean(p):
        return j(lr, p)-.5*k(lr, p)

    active = np.einsum('ijkl,iu,jv,kw,lx->uvwx', lr, ca, ca, ca, ca, optimize=True)
    elr = mean(d)-mean(da)+.5*np.sum(active*d2)
    ex = -sr.functional.hyb*sum(k(short, x) for x in (.5*(d+m), .5*(d-m)))
    # Reorthogonalize in the displaced overlap *only*. All energy
    # integrals and the grid used in this metric term stay at R0.
    w, u = np.linalg.eigh(mo.T @ mol.intor_symmetric('int1e_ovlp') @ mo)
    normed = mo @ (u/np.sqrt(w)) @ u.T
    overlap = sr.energy(normed, sr.ci)
    grids = []
    for obj in (ref, mol):
        grid = dft.gen_grid.Grids(obj)
        grid.level = sr.grids.level
        grid.build(sort_grids=False)
        grids.append(grid)
    old, new = grids
    return dict(one_electron=np.sum(d*scf.hf.get_hcore(mol)), nuclear=mol.energy_nuc(),
                overlap=overlap, long_range=elr, sr_hartree=j(short, d), sr_exchange=ex,
                sr_xc_ao=_quadrature(sr, mol, old.coords, old.weights),
                sr_xc_points=_quadrature(sr, ref, new.coords, old.weights),
                sr_xc_weights=_quadrature(sr, ref, old.coords, new.weights))


@pytest.mark.parametrize('case', ['water', 'o2'])
def test_independent_term_derivatives(case):
    sr = solve(case, level=0)
    grad = sr.nuc_grad_method()
    g = grad.kernel()
    slopes = []
    for h in (.0002, .0001):
        plus, minus = (_fixed_parts(sr, v) for v in (h, -h))
        assert plus.keys() == grad.components.keys()
        slopes.append({key: (plus[key]-minus[key])/(2*h) for key in plus})
    for key, part in grad.components.items():
        value = (4*slopes[1][key]-slopes[0][key])/3
        assert part[1, 2] == pytest.approx(value, abs=1.5e-7), key
    assert abs(grad.components['sr_xc_weights'][1, 2]) > .01
    assert abs(grad.components['sr_xc_points'][1, 2]) > .01
    # A stale, unrelated last CI solver potential must never enter Pulay.
    old = sr.mc.v_c
    sr.mc.v_c = np.zeros_like(old)
    np.testing.assert_allclose(grad.kernel(atmlst=[1, 0]), g[[1, 0]], atol=1.e-10, rtol=0.)
    assert not np.any(sr.mc.v_c)
    sr.mc.v_c = old


def test_large_mu_limit():
    mol = gto.M(atom='H 0 0 0; H .2 0 1.3', basis='6-31g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-12)
    mc = mcscf.CASSCF(mf, 2, 2).run(conv_tol=1.e-12, conv_tol_grad=1.e-8)
    ref = mc.nuc_grad_method().kernel()
    sr = CASsrDFT(mc, xc='srLDA', mu=1.e4)
    sr.grids.level = 0
    sr.run(mc.mo_coeff, mc.ci)
    np.testing.assert_allclose(sr.nuc_grad_method().kernel(), ref, rtol=0., atol=3.e-7)


def test_individually_optimized_root():
    # Minimal H2 has a complete two-orbital active space. Test an excited
    # state optimized in its own field, distinct from a root of an average.
    def run(z):
        mol = gto.M(atom=[['H', (0, 0, 0)], ['H', (0, 0, z)]],
                    unit='Bohr', basis='sto-3g', verbose=0)
        mf = scf.RHF(mol).run(conv_tol=1.e-12)
        mc = mcscf.CASSCF(mf, 2, 2).fix_spin_(ss=0, shift=1.).state_specific_(1)
        sr = CASsrDFT(mc)
        sr.grids.level = 1
        sr.conv_tol_v = 1.e-7
        sr.run()
        assert sr.converged
        return sr

    sr = run(2.4)
    g = sr.nuc_grad_method().kernel()
    plus, minus = run(2.4005), run(2.3995)
    assert min(overlaps(sr, plus)+overlaps(sr, minus)) > .999
    assert abs(g[1, 2]-(plus.e_tot-minus.e_tot)/.001) < 5.e-8


def test_variational_guards():
    sr = solve('h2', level=0)
    grad = sr.nuc_grad_method()
    with pytest.raises(NotImplementedError, match='CASCI'):
        CASsrDFT(mcscf.CASCI(sr.base._scf, 2, 2)).nuc_grad_method().kernel()
    sr.mc.frozen = [0]
    with pytest.raises(NotImplementedError, match='frozen'):
        grad.kernel()
    sr.mc.frozen = None
    sr.converged = False
    with pytest.raises(ValueError, match='converge'):
        grad.kernel()
    sr.converged = True
    grad.stationarity_tol = 1.e-15
    with pytest.raises(ValueError, match='nonstationary'):
        grad.kernel()
    grad.stationarity_tol = 2.e-5
    sr.e_tot += .001
    with pytest.raises(ValueError, match='energy'):
        grad.kernel()
    sr.e_tot -= .001
    sr.ci *= 1.01
    with pytest.raises(ValueError, match='CI'):
        grad.kernel()
    sr.ci /= 1.01
    sr.dm[0, 0] += .01
    with pytest.raises(ValueError, match='density'):
        grad.kernel()
    sr.mu = .1
    with pytest.raises(ValueError, match='range'):
        grad.kernel()
    assert grad.de is None and grad.components is None
