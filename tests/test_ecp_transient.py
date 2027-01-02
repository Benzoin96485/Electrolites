"""Nonlocal transition currents on explicit shells and excited pairs."""
import json

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from pyscf import tdscf

from benchmarks import ecp_transient as bench
from electrolites import _utd, ops, xas
from electrolites._ecp_current import moments
from test_ecp_current import _response


@pytest.mark.parametrize('method', ['cis', 'unrelaxed', 'quadratic'])
@pytest.mark.parametrize('spin', [0, 1])
def test_contractions(method, spin):
    td = _response(spin, method != 'cis')
    opts = dict(method=method, multipoles=True, return_density=True)
    canonical = ops.transient(td, ecp_path='canonical', **opts)
    dm = canonical['transition_density']
    assert canonical['velocity_convention'] == 'canonical'
    assert 'velocity_ecp' not in canonical
    s = td._scf.get_ovlp()
    assert_allclose(np.einsum('nij,ji->n', dm, s), 0., atol=2.e-12)
    with td.mol.with_common_orig(canonical['origin']):
        r = td.mol.intor('int1e_r')
    assert_allclose(canonical['dipole'], np.einsum('nij,xji->nx', dm, r), atol=1.e-11)
    p = -td.mol.intor('int1e_ipovlp')
    assert_allclose(canonical['velocity'], np.einsum('nij,xji->nx', dm, p), atol=1.e-11)
    shift = np.array([1.3, -.4, .7])
    for path in ('center', 'straight'):
        actual = ops.transient(td, ecp_path=path, **opts)
        dv = moments(td.mol, np.zeros(3), path, False)[0]
        expected = np.einsum('nij,xji->nx', dm, dv)
        assert abs(expected).max() > 1.e-7
        assert_allclose(actual['velocity_ecp'], expected, atol=1.e-11)
        assert_allclose(actual['velocity'], expected+canonical['velocity'], atol=1.e-11)
        assert_allclose(actual['transition_density'], dm, atol=1.e-11)
        b = ops.transient(td, ecp_path=path, origin=actual['origin']+shift, **opts)
        for name in ('dipole', 'velocity', 'f_second_velocity', 'R_velocity'):
            assert_allclose(actual[name], b[name], rtol=0., atol=3.e-11)
        assert_allclose(b['angular_momentum'],
                        actual['angular_momentum']-np.cross(shift, actual['velocity']), atol=3.e-11)


@pytest.mark.parametrize('spin', [0, 1])
def test_unwindowed(spin):
    td = _response(spin)
    probe = td._scf.TDA().set(nstates=2)
    window = (0, -1, -1, -1)
    if spin:
        window = (window, window)
    for path in ('center', 'straight', 'canonical'):
        args = dict(origin='mass', multipoles=True, ecp_path=path)
        pairs = xas.analyze(probe, window, transient='all', **args)
        ground = ops.analyze(td, **args)
        trans = ops.transient(td, 'all', **args)
        for a, b in [(ground, pairs), (trans, pairs['transient'])]:
            assert b['ecp_path'] == path
            for k in ('energy', 'f_length', 'f_velocity', 'f_second_velocity', 'R_velocity'):
                assert_allclose(a[k], b[k], rtol=0., atol=1.e-8)


def test_guards():
    td = _response(0)
    for func, args in [(ops.transient, (td,)), (xas.analyze, (td, (0, 0, -1, -1)))]:
        with pytest.raises(NotImplementedError, match='all-electron'):
            func(*args)
        with pytest.raises(ValueError, match='ecp_path'):
            func(*args, ecp_path='invalid')


@pytest.mark.parametrize('name', ['hio_tda', 'iooh_loc0', 'iooh_loc1', 'teo_tda', 'teo_td'])
def test_native(name):
    ref = json.loads(bench.DATA.read_text())[name]
    out = bench.compare(name, ref)
    c = out['canonical']
    assert c['energy_ev'] < 6.e-5
    assert c['f_length'] < 3.e-6
    assert c['f_velocity'] < 3.e-6
    if 'transient' in ref:
        assert c['esa_energy_ev'] < 4.e-6
        assert c['esa_f_velocity'] < 1.5e-5
        if name.startswith('teo'):
            assert c['esa_f_length'] > .1
        else:
            assert c['esa_f_length'] < 6.e-6
    if '_loc' in name:
        assert out['projected_eV'] > .18
    assert_allclose(out['center']['f_velocity'], out['straight']['f_velocity'], atol=1.e-13)
    assert_allclose(c['f_length'], out['center']['f_length'], atol=1.e-13)


@pytest.mark.parametrize('name', ['io_tda', 'io_td'])
def test_missing_root(name):
    ref = json.loads(bench.DATA.read_text())
    r = ref[name]
    td = bench.solve(name)
    a = bench.spectrum(name, td, 'canonical', r['origin'])
    # Independently build the entire UHF response from transformed ERIs,
    # then take the first hole from each spin, without using gen_vind.
    matrices = []
    for aa, ab, bb in tdscf.uhf.get_ab(td._scf):
        cross = ab[0, :, 0, :]
        matrices.append(np.block([[aa[0, :, 0, :], cross], [cross.T, bb[0, :, 0, :]]]))
    h, b = matrices
    if name.endswith('tda'):
        exact = np.linalg.eigvalsh(h)
    else:
        eigen = np.linalg.eigvals(np.block([[h, b], [-b, -h]]))
        assert abs(eigen.imag).max() < 1.e-10
        exact = np.sort(eigen.real[eigen.real > 0.])
    assert_allclose(a['energy'], exact[:6], rtol=0., atol=1.e-10)
    assert abs(a['root_residual']).max() < 1.e-10
    assert_array_equal(np.argsort(a['energy']), np.arange(6))
    if name.endswith('tda'):
        assert_array_equal(ref['io_tda5']['energy_ev'], r['energy_ev'])
    assert a['energy_ev'][4] < r['energy_ev'][4]-.13
    assert a['f_length'][4] > .007
    assert_allclose(a['energy_ev'][[0, 1, 2, 3, 5]], r['energy_ev'], rtol=0., atol=6.e-5)
    for n in (6, 8, 12, 16):
        native = ref[name+str(n)]
        assert_allclose(a['energy_ev'], native['energy_ev'][:6], rtol=0., atol=6.e-5)
        assert_allclose(a['f_length'], native['f_length'][:6], rtol=0., atol=2.e-6)


@pytest.mark.parametrize('species', ['io', 'teo'])
def test_origin_diagnostic(species):
    ref = json.loads(bench.DATA.read_text())
    names = [species+'_tda'+s for s in ('zero', 'shift')]
    a, b = (ref[name]['transient'] for name in names)
    assert_array_equal(a['pairs'], b['pairs'])
    assert_array_equal(a['f_velocity'], b['f_velocity'])
    assert np.max(np.abs(np.subtract(a['f_length'], b['f_length']))) > .05
    td = bench.solve(names[0])
    rows = []
    for name in names:
        r = bench.spectrum(name, td, 'center', ref[name]['origin'])['transient']
        assert_allclose(r['spin_overlap'].sum(axis=1), 0., atol=5.e-12)
        rows.append(r)
        cmp = bench.compare(name, ref[name])['canonical']
        assert cmp['diagnostic'] < 2.e-7
        assert cmp['esa_f_length'] > .1
    for key in ('initial', 'final', 'f_length', 'f_velocity', 'energy'):
        assert_allclose(rows[0][key], rows[1][key], atol=2.e-10, rtol=0.)
    # Each projected solve can reverse individual eigenvector signs.
    # Match one sign per line and require it for both vectors.
    left, right = [np.column_stack((s['dipole'], s['velocity'])) for s in rows]
    phase = np.where((left*right).sum(axis=1) < 0., -1., 1.)
    assert_allclose(left, phase[:, None]*right, atol=2.e-10, rtol=0.)


@pytest.mark.parametrize('spin', [0, 1])
def test_gpu_pairs(spin):
    cp = pytest.importorskip('cupy')
    try:
        cp.zeros(1)
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('GPU required')
    window = (0, -1, -1, -1)
    if spin:
        window = (window, window)
    for full in (False, True):
        pair = []
        for gpu in (False, True):
            if spin and full and gpu:
                mf = _response(spin, full=True)._scf.to_gpu()
                # Use a full-space GPU diagonalization on this small system.
                # GPU4PySCF 1.8.1's iterative solver can stall on the second root.
                td = mf.TDHF().set(nstates=2, conv_tol=1.e-10)
                channels, td.e, _, residual = _utd.read(td, False, 1.e-9, _utd._all_windows(mf))
                td.converged = residual < td.conv_tol
                td.xy = [(tuple((c.plus[i]+c.minus[i])/2 for c in channels),
                          tuple((c.plus[i]-c.minus[i])/2 for c in channels)) for i in range(2)]
            else:
                td = _response(spin, full=full, gpu=gpu)
            method = 'quadratic' if full else 'cis'
            t = ops.transient(td, method=method, multipoles=True, ecp_path='straight')
            probe = td._scf.TDHF() if full else td._scf.TDA()
            probe.nstates = 2
            s = xas.analyze(probe, window, multipoles=True, ecp_path='center',
                            transient=None if full else 'all')
            pair.append([s, t] if full else [s, t, s['transient']])
        for a, b in zip(*pair):
            assert b['backend'] == 'gpu'
            for k in ('energy', 'f_length', 'f_velocity', 'f_second_velocity', 'R_velocity'):
                assert_allclose(a[k], b[k], rtol=0., atol=2.e-7)
