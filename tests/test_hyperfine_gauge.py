"""Gauge correction of hyperfine tensors: gauge invariance, long-distance limit, exact
integrals and ORCA data. Lang et al., J. Phys. Chem. Lett. 11, 8735 (2020)."""
import json
from pathlib import Path

import numpy as np
import pytest
from pyscf import dft, gto, scf
from pyscf.data import nist
from pyscf.scf import addons

from benchmarks import dcdcas as cas_benchmark
from benchmarks import epr_response as benchmark
from electrolites import epr_response as epr

NH2 = 'N 0 0 .1; H .1 1.6 -.9; H 0 -1.4 -1.0'
DATA = Path(__file__).parents[1] / 'benchmarks/data/hyperfine_gauge_orca7.json'


def even(*shells):
    return [[k, [a * b**i, 1.]] for k, a, b, n in shells for i in range(n)]


def diatomic(symbol, basis, probe, charge=1):
    """One or three electrons in a good basis and a distant nucleus without functions."""
    mol = gto.M(atom=[[symbol, (0, 0, -1)], [symbol, (0, 0, 1)], ['GHOST', probe]], unit='B',
                basis={symbol: basis}, charge=charge, spin=1, verbose=0)
    mf = addons.remove_linear_dep_(scf.UHF(mol), 1e-7)
    return mf.run(conv_tol=1e-13, conv_tol_grad=1e-7)


def far_limit(mf, probe, soc, gauge_2e):
    """Orbital and gauge parts, and A = alpha^2 gamma (3 RR/R^2 - 1) g / 2 R^3, eq 14."""
    n = np.linalg.norm(probe)
    gn = {2: 2e6 * n**3 / epr._hyperfine_unit(nist.G_ELECTRON, .5)}
    orb = epr.hyperfine_soc(mf, [2], soc=soc, g_factors=gn).A[0].T
    gauge = epr.hyperfine_gauge(mf, [2], soc=soc, g_factors=gn, gauge_2e=gauge_2e,
                                grid=(100, 302)).A[0].T
    g = epr.g_tensor(mf, (0, 0, 0), soc=soc, gauge_2e=gauge_2e)
    shift = sum(v for k, v in g.contributions.items() if k != 'mass') / nist.G_ELECTRON
    return orb, gauge, (3 * np.outer(probe, probe) / n**2 - np.eye(3)) @ shift


def test_long_distance_limit():
    """Only orbital + gauge falls as R^-3 and reaches the g tensor, with an R^-2 error."""
    basis = even((0, .04, 2.2, 13), (1, .05, 2.3, 12), (2, .1, 2.5, 5))
    error, alone, flipped = [], [], []
    for scale in (12, 24):
        probe = scale * np.array([.5, 0, 1.])
        orb, gauge, ref = far_limit(diatomic('H', basis, probe), probe, '1e', False)
        size = np.linalg.norm(ref)
        error.append(np.linalg.norm(orb + gauge - ref) / size)
        alone.append(np.linalg.norm(orb - ref) / size)
        flipped.append(np.linalg.norm(orb + gauge.T - ref) / size)
    assert error[1] < .01 and 3.2 < error[0] / error[1] < 4.8
    assert min(alone) > .5 and min(flipped) > .1


def test_two_electron_part():
    """The mean-field electrons screen the nuclei: He2+ with the same exact operator in g."""
    basis = even((0, .12, 2.8, 8), (1, .15, 2.8, 6), (2, .4, 2.8, 2))
    probe = np.array([12., 0, 24.])
    mf = diatomic('He', basis, probe)
    for soc in ('exact', 'spin-resolved'):
        orb, gauge, ref = far_limit(mf, probe, soc, True)
        bare = epr.hyperfine_gauge(mf, [2], g_factors={2: 1.}, grid=(100, 302)).A[0].T
        bare = bare * 2e6 * np.linalg.norm(probe)**3 / epr._hyperfine_unit(nist.G_ELECTRON, .5)
        size = np.linalg.norm(ref)
        assert np.linalg.norm(orb + gauge - ref) < .05 * size
        assert np.linalg.norm(orb + bare - ref) > .2 * size


def test_gauge_transformation():
    """A_N -> A_N + grad(M.f) changes orbital and gauge terms by opposite amounts.

    f = d x r exp(-b r^2) is a local change of gauge and is not a shift of the origin.
    """
    basis = even((0, .04, 2., 15), (1, .05, 2.1, 13), (2, .08, 2.2, 8), (3, .15, 2.4, 4))
    probe = np.array([0, 0, 30.])
    mf = diatomic('H', basis, probe)
    mol, b, d = mf.mol, .3, np.array([.4, -1., .7])
    grids = dft.gen_grid.Grids(mol)
    grids.atom_grid, grids.prune = (120, 434), None
    grids.build(with_non0tab=False)
    r, w = grids.coords, grids.weights
    eps = np.array([[[(i-j)*(j-k)*(k-i)/2 for k in range(3)] for j in range(3)] for i in range(3)])
    s = r - np.array([.3, -.2, .5])                # off the inversion center
    e = np.exp(-b * np.einsum('gi,gi->g', s, s))
    # f_m = eps_mij d_i s_j e, and its gradient
    f = np.einsum('mij,i,gj->gm', eps, d, s) * e[:, None]
    grad = np.einsum('mij,i,g->gmj', eps, d, e) - 2 * b * np.einsum('gm,gj->gmj', f, s)
    ao = mol.eval_gto('GTOval_sph_deriv1', r)
    # A.p + p.A = -i X with X = <i| A.grad j> - <A.grad i| j>, times 1/2
    x = np.einsum('gi,gmk,kgj,g->mij', ao[0], grad, ao[1:], w, optimize=True)
    x = .5 * (x - x.transpose(0, 2, 1))
    dm, dms = epr._densities(mf)
    z = epr._spin_orbit(mf, dm, dms, '1e')
    resp = epr._response(mf, .5 * z, np, 1e-11, 60)[0].sum(axis=0)
    orbital = -np.einsum('apq,mpq->am', resp, x)
    # z_a gains i xi (r_A x A)_a, contracted with the spin density / 2
    rho = np.einsum('gi,ij,gj->g', ao[0], dms, ao[0]) * w
    gauge = 0.
    for k in range(2):
        ra = r - mol.atom_coord(k)
        xi = nist.ALPHA**2 / 2 / np.linalg.norm(ra, axis=1)**3
        gauge = gauge + .5 * np.einsum('g,g,aij,gi,gmj->am', rho, xi, eps, ra, grad, optimize=True)
    assert abs(gauge).max() > 1e-7
    assert abs(orbital + gauge).max() < 2e-4 * abs(gauge).max()


def test_integrals():
    """Quadrature against the exact radial integral, and convergence with the grid."""
    a = .7
    mol = gto.M(atom=[['He', (0, 0, 0)], ['GHOST', (0, 0, 60.)]], unit='B', verbose=0,
                basis={'He': [[1, [a, 1.]]]}, spin=0)
    v = epr.hyperfine_gauge_integrals(mol, 1, np.eye(3)) * 60**3
    # r_K = -R + r: the leading term is odd, the next one is <xi' [..]> over p functions
    s = 4 * np.sqrt(2 * a / np.pi) / 3                   # <1/r> of a p function
    for m, axis in enumerate(np.eye(3)):
        t = (np.eye(3) + 2 * np.outer(axis, axis)) / 5       # <n n> over a p function
        field = 3 * np.diag([0, 0, 1.]) - np.eye(3)
        # sum_A Z r_A,k/r^3 f_l with f = r_K/R^3 expanded: (r - 3 z e_z)/R^3
        tensor = -2 * s * t @ field
        ref = np.eye(3) * np.trace(tensor) - tensor
        np.testing.assert_allclose(v[:, :, m, m], ref, atol=3e-3 * abs(ref).max())
    mol = gto.M(atom=NH2, unit='B', basis='6-31g', spin=1, verbose=0)
    x, y = (epr.hyperfine_gauge_integrals(mol, 1, np.eye(mol.nao), grid=g)
            for g in (epr.GAUGE_GRID, (250, 974)))
    assert abs(x - y).max() < 1e-5 * abs(y).max()
    q = np.array([1., 2., 3.])
    z = [epr.hyperfine_gauge_integrals(mol, 0, np.eye(mol.nao), charges=c, grid=(50, 110))
         for c in (q, [0, 2, 0], [0, 0, 3], [9., 2, 3])]
    np.testing.assert_allclose(z[0], z[1] + z[2], atol=1e-12)
    np.testing.assert_allclose(z[0], z[3], atol=1e-12)       # own nucleus left out


@pytest.mark.parametrize('case', range(4))
def test_orca(case):
    """SCF part of ORCA 7: bare charges, along the axes of the total tensor."""
    c = json.loads(DATA.read_text())['cases'][case]
    mf = benchmark.gauge_reference(c)
    prefactor = 1e6 / (epr._hyperfine_unit(nist.G_ELECTRON, .5) / 2)
    r = epr.hyperfine_gauge(mf, g_factors=dict.fromkeys(range(mf.mol.natm), prefactor))
    assert not r.contributions['gauge_2e'].any()
    for a, o in zip(r.A, c['nuclei']):
        v = np.array(o['axes'])
        np.testing.assert_allclose(np.diag(v.T @ a @ v), o['gauge'], atol=2e-3)


def test_orca_cas():
    """The part printed for DCD-CAS(2), here with effective charges (at most 0.007 MHz)."""
    d = cas_benchmark.compare(cas_benchmark.load()['NH2'])['kramers']
    assert d['gauge'] < 1.5e-5


def test_gpu():
    cp = pytest.importorskip('cupy')
    try:
        cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('no GPU')
    mol = gto.M(atom=NH2, unit='B', basis='6-31g', spin=1, verbose=0)
    cpu = dft.UKS(mol, xc='pbe0').run(conv_tol=1e-12, conv_tol_grad=1e-8)
    gpu = cpu.to_gpu()
    gpu.conv_tol, gpu.conv_tol_grad = 1e-12, 1e-8
    gpu.kernel(cp.asarray(cpu.make_rdm1()))
    x, y = (epr.hyperfine_gauge(m, gauge_2e=True, grid=(60, 110)).contributions
            for m in (cpu, gpu))
    for k in x:
        np.testing.assert_allclose(x[k], y[k], atol=1e-6)


def test_unsupported():
    mf = scf.UHF(gto.M(atom=NH2, unit='B', basis='sto-3g', spin=1, verbose=0)).run()
    with pytest.raises(ValueError, match='charges'):
        epr.hyperfine_gauge(mf, charges=[1.])
    with pytest.raises(ValueError, match='atom index'):
        epr.hyperfine_gauge(mf, [5])
    with pytest.raises(NotImplementedError, match='gauge_2e'):
        epr.hyperfine_gauge(mf, soc='ri1x', gauge_2e=True)
