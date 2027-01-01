"""GFN1/2 COSMO with ORCA, xTB, PySCF and independent energy slopes."""
from importlib.util import find_spec
import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks import gfn0 as gas, gfn_cosmo as bench
from electrolites import gfn0_data, gfn_data, xtb


DATA = bench.load()
ORCA = json.loads(bench.ORCA.read_text())
CASES = bench.cases()


@pytest.fixture
def gfn():
    for dep in ('torch', 'dxtb', 'tad_mctc', 'tad_dftd4', 'dftd3'):
        if find_spec(dep) is None:
            pytest.skip('install electrolites[gfn]')
    if not gfn0_data.archive_path().is_file():
        pytest.skip('use python -m electrolites.gfn0_data --download for xTB COSMO tables')
    from electrolites.gfn import GFN
    return GFN


def _tblite_data():
    if not gfn_data.archive_path().is_file():
        pytest.skip('use python -m electrolites.gfn_data --download for spGFN or shared exponents')


def test_archive_and_energy_stencils():
    assert len(DATA) == 164
    count = 0
    for key, ref in DATA.items():
        np.testing.assert_allclose(ref['sp'], ref['energy'], rtol=0, atol=2.e-12)
        g = np.array(ref['gradient'])
        assert g.shape == gas.geom(bench.GEOMETRIES[CASES[key][1]])[1].shape
        if len(g) == 1:
            np.testing.assert_allclose(g, 0., rtol=0, atol=1.e-12)
            continue
        slopes = bench.fd5(ref)
        assert slopes.shape in ((1, 2), (1+g.size, 2))
        count += len(slopes)
        vector = np.r_[np.sum(g*gas.displacement(g.shape)), g.ravel()][:len(slopes)]
        assert np.max(abs(slopes-vector[:, None])) < 2.2e-7
    assert count == 244


def test_orca_7_driver_and_standalone_agree():
    assert len(ORCA) == 8
    for name, i, _, s, _, _ in bench.driver_cases():
        result = ORCA[f'{name}-external-{i}-cosmo']
        assert result['xtb'] == '6.8.0'
        assert result['keywords'].endswith(f'DDCOSMO({s})')
        ext = DATA[f'{i}_{name}_{s}']
        assert abs(ext['energy']-result['energy']) < 1.5e-9
        np.testing.assert_allclose(ext['gradient'], result['gradient'], atol=2.3e-9, rtol=0)
        slopes = np.array([(p-m)/(2*h) for h, m, p in result['fd_h1_x']])
        fd = (4*slopes[1:]-slopes[:-1])/3
        assert np.max(abs(fd-result['gradient'][1][0])) < 4.7e-7
        assert len(bench.fd5(ext)) == 1+np.size(result['gradient'])


@pytest.mark.parametrize('i', [1, 2])
def test_scc_charge_and_cavity_parameters(gfn, i):
    mol = gas.molecule(bench.GEOMETRIES['water'])
    default = gfn(mol, i, solvent='water').run()
    assert default.model == 'alpb'
    kw = dict(model='xtb-cosmo')
    named = gfn(mol, i, solvent='H2O', **kw).run()
    numeric = gfn(mol, i, solvent=80.2, **kw).run()
    conductor = gfn(mol, i, solvent='INF', **kw).run()
    assert np.max(abs(named.charges-default.charges)) > .001
    assert np.max(abs(conductor.charges-named.charges)) > 1.e-4
    np.testing.assert_allclose(named.charges, numeric.charges, atol=1.e-12, rtol=0)
    # GFN1 water supplied the generic COSMO tension vector. GFN2
    # water has its own values despite the identical permittivity.
    dc = named.components['cavity']-numeric.components['cavity']
    assert dc == pytest.approx(0. if i == 1 else .004296067044, abs=1.e-12)
    assert abs(named.e_tot-numeric.e_tot-dc) < 1.e-13
    assert abs(conductor.components['cavity']+.003910229370) < 1.e-12
    for mf in (named, numeric, conductor):
        assert 'shift' not in mf.components and 'hydrogen_bond' not in mf.components
        assert abs(mf.components['electrostatic_solvation']
                   -.5*mf.charges@mf._model.solvent.matrix.numpy()@mf.charges) < 1.e-14
    named.model = 'alpb'
    with pytest.raises(RuntimeError, match='model changed'):
        named.gradient()
    assert abs(named.kernel()-default.e_tot) < 1.e-12


def test_unsupported_options(gfn):
    mol = gas.molecule(bench.GEOMETRIES['water'])
    for x in (None, True, False, 0, 1., np.inf, np.nan, '80.2', 'unknown'):
        with pytest.raises(ValueError):
            gfn(mol, model='xtb-cosmo', solvent=x)
    with pytest.raises(ValueError, match='only ALPB'):
        gfn(mol, model='xtb-cosmo', solvent='water', state='reference')
    for invalid in (True, -1, 3):
        with pytest.raises(ValueError, match='GFN0'):
            gfn0_data.xtb_cosmo_parameters(4.5, gfn=invalid)
    for g in (1, 2):
        with pytest.raises(ValueError, match='only ALPB'):
            xtb.run(mol, g, backend='native', model='xtb-cosmo', solvent=4., state='bar1mol')


def _check_result(mf, ref):
    assert abs(mf.e_tot-ref['energy']) < 2.e-9
    np.testing.assert_allclose(mf.gradient(), ref['gradient'], rtol=0, atol=5.e-8)
    if 'charges' in ref:
        np.testing.assert_allclose(mf.charges, ref['charges'], rtol=0, atol=5.e-8)
    for name, value in ref['terms'].items():
        assert abs(mf.components[name]-value) < (2.e-12 if name == 'cavity' else 5.e-9)


@pytest.mark.parametrize('key', sorted(ORCA))
def test_against_orca_driver(gfn, key):
    ref = ORCA[key]
    mf = gfn(gas.molecule(bench.GEOMETRIES[ref['name']]), ref['gfn'],
             model='xtb-cosmo', solvent=ref['solvent']).run()
    _check_result(mf, ref)


@pytest.mark.parametrize('i', [1, 2])
def test_all_solvents(gfn, i):
    for s in (*gfn_data.SOLVENTS, *bench.DIELECTRICS):
        key = f'{i}_water_{s}'
        _check_result(bench.solve(CASES[key]), DATA[key])


@pytest.mark.parametrize('i', [1, 2])
def test_charges_elements_and_spin(gfn, i):
    if i == 1:
        _tblite_data()
    for key, case in CASES.items():
        if case[0] == i and case[1] != 'water':
            _check_result(bench.solve(case), DATA[key])


@pytest.mark.parametrize('i', [1, 2])
def test_iodine_surface_threshold(gfn, i):
    if i == 1:
        _tblite_data()
    case = (i, 'i2', 'water')
    mf = bench.solve(case)
    g = mf.gradient()
    direction = gas.displacement(g.shape)
    params = gfn0_data.xtb_cosmo_parameters('water', gfn=i)
    step = bench.gfn0_alpb.fixed_surface_step(bench.GEOMETRIES['i2'], 'water',
                                             parameters=params)
    assert step == 2.5e-5
    slopes = []
    for h in (1.e-4, step):
        points = [bench.solve(case, delta=k*h*direction) for k in (-2, -1, 1, 2)]
        energies = np.array([[p.e_tot, p.components['cavity']] for p in points])
        slopes.append(np.array([1., -8., 8., -1.])@energies/(12*h))
    # The SASA quadrature mask changes at the coarser step.
    change = slopes[0]-slopes[1]
    assert abs(change[0]) > 1.e-7
    assert abs(change[0]-change[1]) < 5.e-10
    assert abs(slopes[1][0]-np.sum(g*direction)) < 5.e-10


def test_multiple_stationary_solutions(gfn):
    _tblite_data()
    mol = gas.molecule(bench.GEOMETRIES['scf3'])
    direct = gfn(mol, 1, model='xtb-cosmo', solvent='water', expansion='shared').run()
    collapsed = bench.solve((1, 'scf3', 'water'))
    assert .92 < direct.charges[0] < .94
    assert -15.34 < collapsed.charges[0] < -15.33
    assert direct.e_tot-collapsed.e_tot == pytest.approx(58.583586, abs=1.e-6)
    assert direct.stability().stable
    mol = gas.molecule(bench.GEOMETRIES['oh'])
    lower = gfn(mol, 2, model='xtb-cosmo', solvent='water').run()
    equal = bench.solve((2, 'oh', 'water'))
    assert equal.e_tot-lower.e_tot == pytest.approx(.000282704, abs=1.e-9)
    np.testing.assert_allclose(equal.gradient(), lower.gradient(), atol=1.e-8, rtol=0)


def _point_model(x):
    import torch
    n = len(x)
    opts = dict(dtype=x.dtype, device=x.device)
    dr = x[:, None]-x[None]
    return SimpleNamespace(n=n, dr=dr, r=dr.norm(dim=-1), opts=opts,
                           eye=torch.eye(n, dtype=torch.bool, device=x.device),
                           value=lambda a: torch.as_tensor(a, **opts))


def test_spheres_and_buried_nuclear_site():
    torch = pytest.importorskip('torch')
    from electrolites._gfn_cosmo import _reaction
    radius = torch.tensor([2.5, 3.1], dtype=torch.float64)
    for distance in (30., 2.5):
        # The second case has a node coincident with the other nucleus.
        x = torch.tensor([[0., 0., 0.], [0., distance, 0.]], dtype=torch.float64,
                         requires_grad=True)
        k = _reaction(_point_model(x), radius)
        grad, = torch.autograd.grad(k.sum(), x)
        assert torch.isfinite(k).all() and torch.isfinite(grad).all()
        if distance == 30.:
            expected = -np.array([[1/2.5, 1/30.], [1/30., 1/3.1]])
            np.testing.assert_allclose(k.detach(), expected, rtol=0, atol=1.e-14)
            assert abs(float(grad[1, 1])-2/distance**2) < 1.e-14


def test_pyscf_independent_adjoint():
    """Use PySCF's unscaled spherical multipoles and explicit L derivatives."""
    torch = pytest.importorskip('torch')
    from pyscf.solvent import ddcosmo
    from pyscf.solvent.grad import ddcosmo_grad
    from pyscf.symm import sph
    from electrolites._gfn_cosmo import _reaction

    mol = gas.molecule(bench.GEOMETRIES['formate'])
    pcm = ddcosmo.ddCOSMO(mol)
    pcm.lebedev_order, pcm.lmax, pcm.eta = 17, 6, .2
    pcm.atom_radii = {'H': 2.48, 'C': 3.82, 'O': 3.19}
    radius = pcm.get_atomic_radii()
    grid, weight = ddcosmo.make_grids_one_sphere(pcm.lebedev_order)
    harmonics = np.vstack(sph.real_sph_vec(grid, 6, reorder_p=True))
    f = ddcosmo.make_fi(pcm, radius)
    n = mol.natm
    L = ddcosmo.make_L(pcm, radius, harmonics, f).reshape(49*n, 49*n)
    L1 = ddcosmo_grad.make_L1(pcm, radius, harmonics, f).reshape(n, 3, 49*n, 49*n)
    x = mol.atom_coords()
    u = np.maximum(1-f, 0)
    u1 = -ddcosmo_grad.make_fi1(pcm, radius)*(u > 0)
    vectors = x[:, None, None, :]+radius[:, None, None, None]*grid[:, None, :]-x
    distance = np.linalg.norm(vectors, axis=-1)
    rhs = -np.einsum('lg,ig,igj->ilj', harmonics*weight, u, 1/distance).reshape(-1, n)
    selector = np.zeros_like(rhs)
    selector[::49] = np.diag(np.sqrt(4*np.pi)/radius)
    direct = np.linalg.solve(L, rhs)
    response = selector.T@direct
    assert np.max(abs(response-response.T)) > 1.e-5

    charges = np.array([.61, -.81, -.85, .05])
    adjoint = np.linalg.solve(L.T, selector@charges)
    shift = .5*(response@charges+rhs.T@adjoint)
    phi = (1/distance)@charges
    relative = np.eye(n)[:, :, None]-np.eye(n)[:, None, :]
    phi1 = -np.einsum('aij,igjx,igj,j->axig', relative, vectors, distance**-3, charges)
    rhs1 = -np.einsum('lg,axig->axil', harmonics*weight, u1*phi+phi1*u).reshape(n, 3, -1)
    reference = .5*(rhs1-L1@(direct@charges))@adjoint

    coords = torch.tensor(x, requires_grad=True)
    q = torch.tensor(charges, requires_grad=True)
    k = _reaction(_point_model(coords), torch.tensor(radius))
    dx, dq = torch.autograd.grad(.5*q@k@q, (coords, q))
    np.testing.assert_allclose(k.detach(), response, atol=2.e-12, rtol=0)
    np.testing.assert_allclose(dq, shift, atol=2.e-12, rtol=0)
    np.testing.assert_allclose(dx, reference, atol=2.e-11, rtol=0)


@pytest.mark.parametrize('i,key,solvent,polarized', [
    (1, 'formate', 'acetonitrile', False), (2, 'water', 4.5, False),
    (1, 'amidogen', 'infinity', True), (2, 'amidogen', 'water', True)])
def test_native_relaxed_finite_difference(gfn, i, key, solvent, polarized):
    if polarized:
        _tblite_data()
    mol = gas.molecule(bench.GEOMETRIES[key])
    kwargs = dict(backend='native', model='xtb-cosmo', solvent=solvent,
                  spin_polarized=polarized)
    ref = xtb.run(mol, i, grad=True, **kwargs)
    assert ref.model == 'xtb-cosmo' and ref.state is None
    assert ref.gradient_method == 'analytic'
    np.testing.assert_allclose(ref.gradient.sum(0), 0., rtol=0, atol=1.e-10)
    moving = xtb.run(mol, i, grad='central', step=5.e-5, **kwargs)
    np.testing.assert_allclose(ref.gradient, moving.gradient, rtol=0, atol=3.e-9)


@pytest.mark.parametrize('i', [1, 2])
def test_executable_and_solution_difference(i, tmp_path):
    exe = os.environ.get('ELECTROLITES_XTB')
    if not exe:
        pytest.skip('set ELECTROLITES_XTB to an xtb 6.8.0 executable')
    mol = gas.molecule(bench.GEOMETRIES['formate'])
    kw = dict(backend='xtb', model='cosmo', solvent=4.5, accuracy=.001,
              executable=exe, scratch=tmp_path)
    r = xtb.solvation(mol, i, grad=True, **kw)
    assert r.solution.gradient_method == 'analytic'
    np.testing.assert_allclose(r.solution.gradient, DATA[f'{i}_formate_4.5']['gradient'],
                               rtol=0, atol=2.e-8)
    np.testing.assert_allclose(r.gradient, r.solution.gradient-r.gas.gradient)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('i', [1, 2])
def test_cuda(gfn, i):
    import torch
    if not torch.cuda.is_available():
        pytest.skip('requires CUDA')
    for name, s in [('water', 'water'), ('amidogen', 'acetonitrile'), ('formate', 4.5),
                    ('ammonium', 'infinity'), ('water_dimer', 'water')]:
        key = f'{i}_{name}_{s}'
        mf = bench.solve(CASES[key], device='cuda')
        assert mf._model.solvent.matrix.is_cuda
        _check_result(mf, DATA[key])
