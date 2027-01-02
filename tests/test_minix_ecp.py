"""Large-core conventions, moving AO and ECP centers in the 3c drivers."""
import json

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import gto
from pyscf.data.elements import ELEMENTS

pytest.importorskip('pyscf.dispersion')

from benchmarks import minix_ecp as bench  # noqa: E402
from benchmarks import minix_ecp_fd as displaced  # noqa: E402
from electrolites.composite_3c import (  # noqa: E402
    basis_3c,
    composite,
    corrections,
)

ROWS = json.loads(bench.DATA.read_text())['rows']
FD = json.loads(displaced.DATA.read_text())['rows']


def _mol(atoms, spin=0):
    return gto.M(atom=atoms, spin=spin, basis={'default': [[0, [1., 1.]]]},
                 verbose=0, parse_arg=False)


def _core(symbol, ecp):
    return gto.basis.load_ecp(ecp, symbol)[0] if isinstance(ecp, str) else ecp[0]


def test_all_heavy_atoms():
    syms = ELEMENTS[37:87]
    base, default = basis_3c(syms, 'HF-3c')
    _, dft = basis_3c(syms, 'PBEh-3c')
    for mode in ('orca7', 'def2'):
        shells, ecp = basis_3c(syms, 'HF-3c', minix_ecp=mode)
        assert shells == base
        if mode == 'def2':
            assert ecp == dft
        for z, sym in enumerate(syms, 37):
            if 49 <= z <= 54:
                assert _core(sym, ecp[sym]) == (46 if mode == 'orca7' else 28)
                assert default[sym] == dft[sym]
            elif 81 <= z <= 85:
                assert _core(sym, ecp[sym]) == (78 if mode == 'orca7' else 60)
                assert default[sym][0] == 78
            else:
                assert default[sym] == ecp[sym] == dft[sym]
    assert _core('Rn', default['Rn']) == 60


def test_mixed_cores_preserve_inputs():
    mol = _mol(bench.CASES['tli'][0])
    for mode, expected in [(None, [78, 28]), ('orca7', [78, 46]), ('def2', [60, 28])]:
        mf = composite(mol, 'HF-3c', minix_ecp=mode)
        assert [mf.mol.atom_nelec_core(i) for i in range(2)] == expected
        assert mf.mol.nelectron == 134 - sum(expected)
        assert_allclose(list(corrections(mf.mol, 'HF-3c').values()),
                        list(corrections(mol, 'HF-3c').values()), atol=1.e-14, rtol=0)
    assert not mol.has_ecp() and mol.nao == 2
    _, first = basis_3c(['Tl1', 'Tl2'], 'HF-3c')
    first['Tl1'][1][0][1][2][0][1] = 99.
    assert first['Tl2'] == basis_3c(['Tl'], 'HF-3c')[1]['Tl']


@pytest.mark.parametrize('symbol', ['In', 'I', 'Xe', 'Tl', 'Pb', 'Po', 'At'])
def test_channel_identity(symbol):
    """Evaluate radial potentials at points not used to determine parameters."""
    r = np.array([.31, .51, 1., 1.7, 3.1])

    def value(channel):
        return sum(c*r**(n-2)*np.exp(-e*r*r)
                   for n, terms in enumerate(channel) for e, c in terms)

    _, ecp = basis_3c([symbol], 'HF-3c', minix_ecp='orca7')
    raw = dict(gto.basis.load_ecp('stuttgartrlc', symbol)[1])
    channels = dict(ecp[symbol][1])
    tol = 1.e-7 if symbol == 'Xe' else 1.e-12
    assert set(channels) == {-1, 0, 1, 2}
    local = value(channels[-1])
    assert_allclose(local, value(raw[3]), rtol=0, atol=tol)
    for am in range(3):
        expected = value(raw[am])
        if symbol == 'Po' and am == 2:
            expected -= value(raw[4])
        assert_allclose(value(channels[am])+local, expected, rtol=0, atol=tol)


@pytest.mark.parametrize('key', sorted(ROWS))
def test_energies_and_derivatives(key):
    ref = ROWS[key]
    mode, name = key.split('_')
    mf = bench.solve(name, mode)
    mol = mf.mol
    assert mol.nao == ref['nao']
    for i in range(mol.natm):
        assert mol.atom_nelec_core(i) == ref['core'].get(mol.atom_symbol(i), 0)
    e = mf.components_3c()
    for part in ('total', 'scf', 'd3', 'gcp', 'srb'):
        bound = 8.e-8 if name in ('cdh2', 'hgh2') else 1.e-8
        assert abs(e[part]-ref[part]) < (bound if part in ('total', 'scf') else 1.e-9)
    grad = mf.nuc_grad_method().kernel()
    assert_allclose(grad.sum(axis=0), 0, atol=1.e-8)
    if name == 'rnhe':
        # The native gradient lacks the force balancing the He contribution.
        diff = grad - ref['gradient']
        isolated = FD[key]['gcp']
        assert abs(isolated['energy']-ref['gcp']) < 1.e-10
        assert_allclose(np.sum(ref['gradient'], axis=0), np.sum(isolated['gradient'], axis=0),
                        rtol=0., atol=3.e-12)
        assert_allclose(isolated['gradient'][0], 0., atol=1.e-12)
        gcp = corrections(mol, 'HF-3c', grad=True)['gcp'][1]
        assert_allclose(isolated['gradient'][1], gcp[1], rtol=0., atol=3.e-12)
        assert np.linalg.norm(diff[0]) > 3.e-6
        assert_allclose(diff[0], gcp[0], atol=1.e-8)
        assert_allclose(diff[1], 0, atol=1.e-8)
    else:
        assert_allclose(grad, ref['gradient'], rtol=0, atol=4.e-7)
    if key in FD:
        assert abs(e['total']-FD[key]['total']) < 1.e-8
        for atom in displaced.PROBES[key]:
            for h in displaced.STEPS:
                fd = displaced.slope(FD[key]['points'], atom, h)
                assert abs(fd - grad[atom, 2]) < 9.e-8
                tight = FD[key]['gradient'][atom][2]
                if name == 'rnhe' and atom == 0:
                    assert abs(tight - fd) > 3.e-6
                else:
                    assert abs(tight - fd) < 6.e-8


@pytest.mark.parametrize('method', ['HF-3c', 'PBEh-3c', 'B3LYP-3c'])
def test_hcore_motion(method):
    """Simultaneous displacement of two ECP centers and a light atom."""
    mf = composite(_mol('Tl 0 .3 -.2; I .1 0 2.9; He 1.6 1.4 -.1'), method)
    mol = mf.mol
    xyz = mol.atom_coords()
    v = np.random.default_rng(718).normal(size=xyz.shape)
    v /= np.linalg.norm(v)
    generator = mf.nuc_grad_method().hcore_generator()
    deriv = np.stack([generator(i) for i in range(mol.natm)])
    assert_allclose(deriv.sum(axis=0), 0., atol=1.e-9)
    h = .001
    values = [mf.get_hcore(mol.set_geom_(xyz+h*t*v, unit='Bohr', inplace=False))
              for t in (2, 1, -1, -2)]
    finite = np.einsum('t,tij->ij', [-1., 8., -8., 1.], values)/(12*h)
    assert_allclose(np.einsum('ta,taij->ij', v, deriv), finite, atol=2.e-8, rtol=0)


@pytest.mark.parametrize('name', ['xef2', 'pbh3', 'poh2'])
def test_own_energy_slopes(name):
    atom = 1
    mf = bench.solve(name, 'orca7')
    analytic = mf.nuc_grad_method().kernel()[atom, 2]
    scan = mf.as_scanner()
    xyz = mf.mol.atom_coords()
    h = .002
    dz = np.zeros_like(xyz)
    dz[atom, 2] = h
    values = []
    for t in (2, 1, -1, -2):
        values.append(scan(mf.mol.set_geom_(xyz+t*dz, unit='Bohr', inplace=False)))
        assert scan.converged
    fd = np.dot(values, [-1., 8., -8., 1.])/(12*h)
    assert abs(fd - analytic) < 2.e-8


@pytest.mark.parametrize('name', ['poh2', 'xef2', 'pbh3'])
def test_gpu(name):
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no GPU')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('no GPU')
    pytest.importorskip('gpu4pyscf')
    a = bench.solve(name, 'orca7', gpu=True)
    b = bench.solve(name, 'orca7')
    assert abs(a.e_tot-b.e_tot) < 5.e-8
    assert_allclose(cp.asnumpy(a.nuc_grad_method().kernel()), b.nuc_grad_method().kernel(),
                    atol=1.e-6, rtol=0.)
    assert a.to_cpu().mol.atom_nelec_core(0) == b.mol.atom_nelec_core(0)
