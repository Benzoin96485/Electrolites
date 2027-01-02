"""ECP path currents against angular projectors and line quadrature."""
import numpy as np
from numpy.testing import assert_allclose
from pyscf import dft, scf
import pytest
from scipy.special import eval_legendre

from electrolites._ecp_current import moments
from electrolites import ops, stda
from test_magnetic_ecp import molecule


def _quadrature(mol, origin, k, pol, path, nrad=100, nang=302):
    """Project the nonlocal kernel directly on two independent angular grids."""
    grid = dft.gen_grid.MakeAngularGrid(nang)
    u, w = grid[:, :3], 4*np.pi*grid[:, 3]
    x, dx = np.polynomial.legendre.leggauss(nrad)
    r = (1+x)/(1-x)
    dr = 2*dx/(1-x)**2
    t, dt = np.polynomial.legendre.leggauss(3)
    result = np.zeros((3, mol.nao, mol.nao))

    def line(a, b):
        # At each node integrate (k.z)^p pol.dz independently of the AO formula.
        return sum(weight/2*((b-a) @ pol)*np.stack(
            [((a+(node+1)/2*(b-a)-origin) @ k)**p for p in range(3)])
            for node, weight in zip(t, dt))

    for atom, c in enumerate(mol.atom_coords()):
        terms = mol._ecp.get(mol.atom_symbol(atom))
        if not terms:
            continue
        channels = []
        for ell, table in terms[1]:
            if ell == -1:
                continue
            angular = (2*ell+1)/(4*np.pi)*eval_legendre(ell, u @ u.T)
            radial = sum(coeff*r**p*np.exp(-alpha*r**2)
                         for p, row in enumerate(table) for alpha, coeff in row)
            channels.append((angular, dr*radial))
        for i, radius in enumerate(r):
            z = c+radius*u
            ao = w[:, None]*mol.eval_gto('GTOval', z)
            start, end = z[None, :], z[:, None]
            weight = line(start, end) if path == 'straight' else line(start, c)+line(c, end)
            kernel = sum(angular*radial[i] for angular, radial in channels)
            result += ao.T @ (weight*kernel) @ ao
    return result


@pytest.mark.parametrize('path', ['center', 'straight'])
@pytest.mark.parametrize('cart', [True, False])
def test_grid(path, cart):
    mol = molecule(cart=cart)
    origin, k, pol = np.random.default_rng(9).normal(size=(3, 3))
    v, a, b = moments(mol, origin, path)
    for x in (v, a, b):
        assert_allclose(x, -x.swapaxes(-1, -2), atol=5.e-14)
    assert_allclose(b, b.swapaxes(0, 1), atol=5.e-14)
    actual = np.stack((np.einsum('i,iab->ab', pol, v), np.einsum('i,j,ijab->ab', k, pol, a),
                       np.einsum('i,j,k,ijkab->ab', k, k, pol, b)))
    reference = _quadrature(mol, origin, k, pol, path)
    assert_allclose(actual, reference, atol=2.e-10, rtol=0.)


def test_local_and_dipoles():
    for path in ('center', 'straight'):
        for x in moments(molecule(local=True), np.zeros(3), path):
            assert not x.any()
    mol = molecule()
    v, a, b = moments(mol, np.zeros(3), 'center')
    vv, aa, bb = moments(mol, np.ones(3), 'straight', False)
    assert aa is bb is None
    assert_allclose(vv, v, atol=1.e-13)
    assert abs(v).max() > .01


def _response(spin, full=False, gpu=False):
    mol = molecule(spin=spin)
    mf = (scf.UHF if spin else scf.RHF)(mol).run(conv_tol=1.e-12)
    assert mf.converged
    if gpu:
        mf = mf.to_gpu()
    td = mf.TDHF() if full else mf.TDA()
    td.nstates = 2
    td.conv_tol = 1.e-10
    td.kernel()
    return td


@pytest.mark.parametrize('spin,full', [(0, False), (0, True), (1, False), (1, True)])
def test_origin(spin, full):
    td = _response(spin, full)
    with pytest.raises(NotImplementedError, match='all-electron'):
        ops.analyze(td)
    with pytest.raises(NotImplementedError, match='plane-wave'):
        ops.analyze(td, ecp_path='center', semiclassical=True)
    shift = np.array([2.5, -.5, .98])
    pairs = {}
    for path in ('center', 'straight'):
        x = pairs[path] = ops.analyze(td, origin=np.zeros(3), ecp_path=path)
        y = ops.analyze(td, origin=shift, ecp_path=path)
        assert x['ecp_path'] == path and x['velocity_convention'] == 'nonlocal'
        assert_allclose(y['angular_momentum'], x['angular_momentum']-np.cross(shift, x['velocity']),
                        atol=1.e-10, rtol=0.)
        for key in ('velocity', 'velocity_ecp', 'R_velocity', 'f_second_velocity', 'f_velocity'):
            assert_allclose(x[key], y[key], rtol=0., atol=1.e-11)
    for key in ('velocity', 'quadrupole_velocity', 'f_velocity', 'f_length'):
        assert_allclose(pairs['center'][key], pairs['straight'][key], rtol=0., atol=1.e-11)


def test_simplified():
    td = _response(0)
    opts = dict(tda=False, nroots=3, ethresh=np.inf)
    a = stda.analyze(td._scf, **opts)
    b = stda.analyze(td._scf, **opts, ecp_path='center')
    assert_allclose(a['velocity']+b['velocity_ecp'], b['velocity'], atol=1.e-12)
    for key in ('energy', 'f_length', 'dipole'):
        assert_allclose(a[key], b[key], atol=1.e-12)
    assert abs(b['f_velocity']-a['f_velocity']).max() > 1.e-5


@pytest.mark.parametrize('spin,full', [(0, True), (1, False)])
def test_gpu_response(spin, full):
    cp = pytest.importorskip('cupy')
    try:
        cp.zeros(1)
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('GPU required')
    pytest.importorskip('gpu4pyscf')
    cpu, gpu = (_response(spin, full, device) for device in (False, True))
    for path in ('center', 'straight'):
        for evaluate in (lambda td: ops.analyze(td, ecp_path=path),
                         lambda td: stda.analyze(td._scf, nroots=2, ethresh=np.inf,
                                                 tda=not full, ecp_path=path)):
            a, b = evaluate(cpu), evaluate(gpu)
            assert b['backend'] == 'gpu'
            for key in ('energy', 'f_length', 'f_velocity', 'R_velocity', 'R_length',
                        'f_magnetic', 'f_second_velocity', 'f_adjusted'):
                assert_allclose(a[key], b[key], atol=1.e-8, rtol=0.)


def test_exact_position_closure():
    # x*s and x*p are both represented exactly by Cartesian p and d shells.
    # Form the commutator of the whole one-electron Hamiltonian independently.
    from pyscf import gto
    from test_magnetic_ecp import CHANNELS, LOCAL
    basis = [[ell, [.64, 1.]] for ell in range(3)]
    m = gto.M(atom='Li .13 .75 .2', basis=basis, spin=1, cart=True,
              ecp={'Li': [2, [LOCAL]+CHANNELS]}, verbose=0, parse_arg=False)
    v = -m.intor('int1e_ipovlp')
    h = scf.hf.get_hcore(m)
    r = m.intor('int1e_r')
    rinvh = r @ np.linalg.solve(m.intor('int1e_ovlp'), h)
    comm = rinvh-rinvh.swapaxes(-1, -2)
    assert abs((comm-v)[:, :4, :4]).max() > .01
    for path in ('center', 'straight'):
        correction, _, _ = moments(m, np.zeros(3), path)
        assert_allclose((v+correction)[:, :4, :4], comm[:, :4, :4], rtol=0., atol=2.e-12)


@pytest.mark.parametrize('key', ['iooh_td', 'te2h2_tda', 'hi_tda', 'chfcli_td'])
def test_canonical_control(key):
    import json
    from benchmarks import ecp_current as bench
    data = json.loads(bench.DATA.read_text())
    assert dict(bench.inputs(bench.CASES)) == {k: v['input'] for k, v in data.items()}
    result = bench.compare(key, data[key])
    canonical = result['canonical']
    assert canonical['scf'] < 1.e-8 and canonical['energy_ev'] < 2.e-6
    assert canonical['f_velocity'] < 7.e-6
    assert canonical['f_second_velocity'] < 8.e-6
    assert canonical['R_velocity_cgs'] < .01
    for path in ('straight', 'center'):
        assert result[path]['f_velocity'] > 1.e-4
        assert_allclose(result[path]['f_length'], canonical['f_length'], atol=1.e-12, rtol=0.)
