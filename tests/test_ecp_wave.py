"""Nonlocal finite-wavevector line currents from endpoint integrals."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import dft
from scipy.special import eval_legendre

from electrolites import ops, xas
from electrolites._ecp_current import moments
from electrolites._ecp_wave import Current, _degree
from test_ecp_current import _response
from test_magnetic_ecp import molecule


def _direct(mol, q, dm, path, nrad=100, nang=194):
    """Integrate the exact exponential on each segment, with no AO moments."""
    grid = dft.gen_grid.MakeAngularGrid(nang)
    u, w = grid[:, :3], 4*np.pi*grid[:, 3]
    x, dx = np.polynomial.legendre.leggauss(nrad)
    r = (1+x)/(1-x)
    dr = 2*dx/(1-x)**2

    def line(a, b):
        phase = np.exp(-.5j*((a+b) @ q))
        return (b-a)*(phase*np.sinc(((b-a) @ q)/(2*np.pi)))[..., None]

    result = np.zeros(3, dtype=complex)
    for i, center in enumerate(mol.atom_coords()):
        ecp = mol._ecp.get(mol.atom_symbol(i))
        if not ecp:
            continue
        projectors = []
        for ell, table in ecp[1]:
            if ell < 0:
                continue
            angular = (2*ell+1)/(4*np.pi)*eval_legendre(ell, u @ u.T)
            row = sum(coeff*r**p*np.exp(-alpha*r*r)
                      for p, terms in enumerate(table) for alpha, coeff in terms)
            projectors.append((angular, dr*row))
        for j, radius in enumerate(r):
            z = center+radius*u
            ao = w[:, None]*mol.eval_gto('GTOval', z)
            start, end = z[None, :], z[:, None]
            integral = line(start, end) if path == 'straight' else line(start, center)+line(center, end)
            kernel = sum(m*rad[j] for m, rad in projectors)
            result += np.einsum('ij,ijk->k', (ao @ dm @ ao.T)*kernel, integral)
    return 1j*np.cross(q, result)


def _current(mol, dm, path):
    def contract(t, odd):
        assert odd
        return np.einsum('kij,ij->k', t, dm)[None]
    c = Current(mol, path, contract, np)
    moments(mol, np.ones(3), path, True, record=c.record)
    return c


@pytest.mark.parametrize('path', ['center', 'straight'])
def test_endpoint_integral(path):
    mol = molecule()
    rng = np.random.default_rng(12)
    dm = rng.normal(size=(mol.nao, mol.nao))
    k = .43
    q = k*np.array([.36, -.48, .8])
    c = _current(mol, dm, path)
    directions = np.stack((q, -q))/k
    a, b = c.amplitude(0, directions, k, dm).T
    exact = _direct(mol, q, dm, path)
    assert_allclose(a, exact, rtol=0., atol=2.e-10)
    assert_allclose(a.conj(), b, rtol=0., atol=2.e-14)
    assert_allclose(q @ a, 0., atol=2.e-14)
    shift = np.array([.8, -.6, 2.])
    moved = _current(molecule(shift=shift), dm, path)
    new = moved.amplitude(0, directions, k, dm).T[0]
    assert_allclose(new, np.exp(-1j*q @ shift)*a, rtol=0., atol=2.e-12)


@pytest.mark.parametrize('spin', [0, 1])
def test_strengths(spin):
    td = _response(spin)
    window = (0, -1, -1, -1)
    if spin:
        window = (window, window)
    values = []
    for path in ('canonical', 'center', 'straight'):
        opts = dict(ecp_path=path, semiclassical=True, angular_points=26)
        a = ops.analyze(td, **opts)
        t = ops.transient(td, multipoles=True, **opts)
        b = xas.analyze(td._scf.TDA().set(nstates=2), window, transient=1, **opts)
        for val, ref in ((a, b), (t, b['transient'])):
            assert_allclose(val['f_semiclassical'], ref['f_semiclassical'], atol=3.e-10, rtol=0.)
            assert_allclose(val['f_semiclassical'], val['f_second_velocity'], atol=3.e-9, rtol=0.)
        values.append(a['f_semiclassical'])
    assert abs(values[0]-values[1]).max() > 1.e-5
    assert abs(values[1]-values[2]).max() > 1.e-11


def test_grid_options():
    td = _response(0)
    for grid in ((), (1, 302), (24, 100), (2., 6)):
        with pytest.raises(ValueError, match='ecp_grid'):
            ops.analyze(td, ecp_path='center', semiclassical=True, ecp_grid=grid)
    for path, semi in [('canonical', True), ('straight', False)]:
        with pytest.raises(ValueError, match='ecp_grid'):
            ops.analyze(td, ecp_path=path, semiclassical=semi, ecp_grid=(24, 110))
    with pytest.raises(MemoryError, match='quadrature'):
        ops.analyze(td, ecp_path='straight', semiclassical=True, ecp_grid=(10**7, 110))


def test_native_core():
    import json
    from benchmarks import ecp_wave as bench
    data = json.loads(bench.DATA.read_text())
    assert dict(bench.inputs()) == {k: v['input'] for k, v in data.items()}
    ref = data['io_tda6']
    errors = bench.compare('io_tda6', ref, grid=(48, 194))
    assert errors['canonical']['ground']['difference'] < 1.e-6
    for path in errors:
        assert errors[path]['ground']['energy_ev'] < 6.e-5
        assert 4.e-8 < errors[path]['ground']['higher_orders'] < 6.e-8
    td = bench.solve('io_tda6')
    td.nstates = 2
    opts = dict(ecp_path='straight', semiclassical=True)
    window = ((0, 0, -1, -1),)*2
    a = xas.analyze(td, window, **opts)
    b = xas.analyze(td, window, **opts, ecp_grid=(80, 434), angular_points=194)
    assert a['ecp_grid'] == (64, 302)
    assert b['ecp_grid'] == (80, 434)
    assert_allclose(a['f_semiclassical'], b['f_semiclassical'], atol=2.e-11, rtol=0.)


def test_local_and_tail():
    mol = molecule(local=True)
    dm = np.eye(mol.nao)
    for path in ('center', 'straight'):
        c = _current(mol, dm, path)
        assert not c.amplitude(0, np.eye(3), .01, dm).any()
    assert _degree(1.e-6) == 2
    with pytest.raises(NotImplementedError, match='wavevector'):
        _degree(8.1)


@pytest.mark.parametrize('spin', [0, 1])
def test_gpu_strengths(spin):
    cp = pytest.importorskip('cupy')
    try:
        cp.zeros(1)
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('GPU required')
    cpu, gpu = (_response(spin, gpu=x) for x in (False, True))
    for path in ('straight', 'center', 'canonical'):
        for func in (ops.analyze, ops.transient):
            opts = dict(ecp_path=path, semiclassical=True, angular_points=26)
            a, b = [func(td, **opts) for td in (cpu, gpu)]
            assert b['backend'] == 'gpu'
            for key in ('f_semiclassical', 'f_velocity', 'R_semiclassical', 'df_semiclassical'):
                assert_allclose(a[key], b[key], atol=1.e-8, rtol=0.)


def test_chiral_core():
    import json
    from benchmarks import ecp_wave as bench
    ref = json.loads(bench.DATA.read_text())['iooh_loc0']
    errors = bench.compare('iooh_loc0', ref)
    assert errors['canonical']['ground']['R_semiclassical_cgs'] < 1.e-5
    assert errors['canonical']['pairs']['R_semiclassical_cgs'] < .001
    for path in ('straight', 'center'):
        assert .75 < errors[path]['pairs']['R_semiclassical_cgs'] < .80
