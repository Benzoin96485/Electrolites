"""MRCC input physics, transport, result checks and opt-in live calculations."""
from copy import copy
import os
from pathlib import Path
import runpy
import sys

import numpy as np
from pyscf import ao2mo, cc, dft, fci, gto, mcscf, mp, scf
import pytest

from electrolites import mrcc


@pytest.fixture(scope='module')
def water():
    m = gto.M(atom='O 0 0 0; H .961 0 .02; H -.26 .904 .03', basis='sto-3g', verbose=0)
    return scf.RHF(m).run(conv_tol=1.e-13, conv_tol_grad=1.e-9)


def _read(path):
    """Independent dense decoder for small closed-shell MRCC integral files."""
    with (path/'fort.55').open() as stream:
        n, ne = map(int, next(stream).split())
        assert next(stream).split() == ['1']*n
        assert int(next(stream)) == 150000
        h = np.zeros((n, n))
        g = np.zeros((n,)*4)
        seen = set()
        core = None
        for row in stream:
            v, *idx = row.split()
            i, j, k, ell = (int(a)-1 for a in idx)
            key = (i, j, k, ell)
            assert key not in seen and core is None
            seen.add(key)
            x = float(v)
            if i < 0:
                assert key == (-1,)*4
                core = x
            elif k < 0:
                assert ell == -1 and 0 <= j <= i < n
                h[i, j] = h[j, i] = x
            else:
                assert n > i >= j >= 0 and 0 <= ell <= k <= i and (i, j) >= (k, ell)
                for a, b in ((i, j), (j, i)):
                    for c, d in ((k, ell), (ell, k)):
                        g[a, b, c, d] = g[c, d, a, b] = x
    return ne, h, g, core


@pytest.mark.parametrize('frozen', [0, 1, 2])
def test_hamiltonian_against_casci_and_mp2(water, tmp_path, frozen):
    path = tmp_path/'integrals'
    spec = mrcc.write_input(water, path, 'CCSDT(Q)', frozen=frozen)
    ne, h, eri, core = _read(path)
    no, n = ne//2, len(h)
    assert (spec.nelec, spec.norb, spec.frozen) == (10-2*frozen, 7-frozen, frozen)
    assert (ne, n, core) == (spec.nelec, spec.norb, spec.e_core)
    mc = mcscf.CASCI(water, n, ne, ncore=frozen)
    ref_h, ref_core = mc.get_h1eff()
    np.testing.assert_allclose(h, ref_h, rtol=0, atol=2.e-12)
    assert abs(core - ref_core) < 2.e-12
    np.testing.assert_allclose(eri, ao2mo.restore(1, mc.get_h2eff(), n), rtol=0, atol=2.e-12)
    frozen_fci = fci.direct_spin1.kernel(h, eri, n, ne, ecore=core, tol=1.e-12)[0]
    mc.fcisolver.conv_tol = 1.e-12
    assert abs(frozen_fci - mc.kernel()[0]) < 2.e-10
    block = eri[:, :, :no, :no]
    f = h + 2*np.einsum('pqii->pq', block) - np.einsum('piqi->pq', eri[:, :no, :, :no])
    assert abs(core + np.trace((h+f)[:no, :no]) - water.e_tot) < 1.e-11
    np.testing.assert_allclose(f, np.diag(water.mo_energy[frozen:]), atol=2.e-7, rtol=0)
    eps = np.diag(f)
    den = eps[:no, None] - eps[None, no:]
    x = eri[:no, no:, :no, no:]
    mp2 = np.sum(x*(2*x-x.swapaxes(1, 3))/(den[:, :, None, None]+den[None, None, :, :]))
    assert abs(mp2 - mp.MP2(water, frozen=frozen).kernel()[0]) < 1.e-8


@pytest.mark.parametrize('name,rank,selector', [
    ('CISDT', 3, 0), ('CCSD', 2, 1), ('ccsdtq', 4, 1), ('CCSD[T]', 3, 2),
    ('CCSD(T)', 3, 3), ('CCSDT(Q)', 4, 3), ('CCSD(T)_L', 3, 4),
    ('CCSDT-1a', 3, 5), ('CCSDT-1b', 3, 6), ('CC3', 3, 7)])
def test_method_controls(water, tmp_path, name, rank, selector):
    path = tmp_path/'control'
    mrcc.write_input(water, path, name, frozen=1, etol=10, memory_mb=1250)
    header, labels, occ = (path/'fort.56').read_text().splitlines()
    assert len(labels.split(',')) == 21
    assert list(map(float, header.split())) == [
        rank, 1, 0, 0, selector, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 10, 0, 0, 0, 0, 1250]
    assert occ.split() == ['2']*4 + ['0']*2


def test_reject_inconsistent_references(water, tmp_path):
    path = tmp_path/'bad'
    for obj in (water.density_fit(), dft.RKS(water.mol), scf.UHF(water.mol), scf.RHF(water.mol)):
        with pytest.raises(ValueError):
            mrcc.write_input(obj, path)
    for attr, value in (('mo_coeff', water.mo_coeff*1j), ('mo_occ', water.mo_occ*.5),
                        ('mo_energy', water.mo_energy+.1), ('mo_coeff', water.mo_coeff*1.01),
                        ('e_tot', np.nan), ('e_tot', water.e_tot-.1)):
        bad = copy(water)
        setattr(bad, attr, value)
        with pytest.raises(ValueError):
            mrcc.write_input(bad, path)
        assert not path.exists()
    for params in (dict(frozen=-1), dict(frozen=4), dict(frozen=True), dict(frozen=1.5),
                   dict(method='CCSDTQP'), dict(method='CCSD[T)_L'), dict(method='MP4'),
                   dict(memory_mb=0), dict(etol=0), dict(etol=True)):
        with pytest.raises(ValueError):
            mrcc.write_input(water, path, **params)
    with pytest.raises(FileExistsError):
        mrcc.write_input(water, tmp_path)
    with pytest.raises(FileNotFoundError):
        mrcc.run(water, executable=path)
    for params in (dict(threads=0), dict(timeout=-1), dict(timeout=np.nan), dict(keep=1)):
        with pytest.raises(ValueError):
            mrcc.run(water, **params)


def _program(tmp_path, body):
    """A transport test only. This does not model MRCC electronic structure."""
    exe = tmp_path/'test executable'
    exe.write_text(f'#!{sys.executable}\nfrom pathlib import Path\nimport os\n'+body+'\n')
    exe.chmod(0o700)
    return exe


def test_isolated_process(water, tmp_path, monkeypatch):
    parent = tmp_path/'scratch'
    parent.mkdir()
    stale = parent/'iface'
    stale.write_text('1 CCSDT x x x -101\n')
    exe = _program(tmp_path, """
assert os.environ['OMP_NUM_THREADS']=='3'
assert Path('fort.55').is_file() and Path('fort.56').is_file()
assert Path('iface').read_bytes() == b''
Path('iface').write_text('1 CCSDT a b c -7.501D+01\\n2 CCSD a b c -75.0\\n')
print('MRCC version: test')
print('Total CCSDT energy [au]: -75.010')
print('Normal termination of mrcc.')
""")
    monkeypatch.setenv('ELECTROLITES_MRCC', str(exe))
    for keep in (False, True):
        result = mrcc.run(water, scratch=parent, keep=keep, threads=3, timeout=20)
        assert result.method == 'CCSDT' and result.version == 'test'
        assert result.e_tot == -75.01 and result.e_corr == -75.01-water.e_tot
        assert stale.read_text() == '1 CCSDT x x x -101\n'
        if keep:
            assert result.workdir.parent == parent and (result.workdir/'mrcc.log').is_file()
        else:
            assert result.workdir is None and list(parent.iterdir()) == [stale]


@pytest.mark.parametrize('body,error', [
    ('raise SystemExit(2)', 'status 2'),
    ("Path('iface').unlink()", 'missing MRCC iface'),
    ('import time; time.sleep(10)', 'timed out'),
    ("print('Fatal error')", 'failure marker'),
    ("print('SCF did not converge')", 'failure marker'),
    ("print('ORCA TERMINATED NORMALLY')", 'missing normal'),
])
def test_failed_program(water, tmp_path, body, error):
    exe = _program(tmp_path, body)
    with pytest.raises(mrcc.MRCCError, match=error):
        mrcc.run(water, executable=exe, scratch=tmp_path, timeout=.07 if error == 'timed out' else 15)
    assert list(tmp_path.iterdir()) == [exe]


@pytest.mark.parametrize('fields', ['', '1 CCSDT', '1 CCSD a b c -75', '1 CCSDT a b c NaN',
                                     '1 CCSDT a b c *****', '1 CCSDT a b c 0',
                                     '1 CCSDT a b c -75\n1 CCSDT a b c -76'])
def test_bad_results(water, tmp_path, fields):
    body = f"Path('iface').write_text({fields!r})\nprint('Normal termination of mrcc.')"
    with pytest.raises(mrcc.MRCCError, match='files in'):
        mrcc.run(water, executable=_program(tmp_path, body), keep=True, scratch=tmp_path)
    folder, = tmp_path.glob('mrcc-*')
    assert (folder/'iface').read_text() == fields


@pytest.mark.skipif(not os.getenv('ELECTROLITES_MRCC'), reason='supply a licensed dmrcc')
@pytest.mark.parametrize('frozen', [0, 1])
@pytest.mark.parametrize('method', ['CCSD(T)', 'CCSDTQ'])
def test_live_mrcc(water, frozen, method):
    """With just four virtual spin orbitals, full-rank CCSDTQ equals FCI."""
    if method == 'CCSDTQ':
        ref = mcscf.CASCI(water, 7-frozen, 10-2*frozen).kernel()[0]
    else:
        mycc = cc.CCSD(water, frozen=frozen).run(conv_tol=1.e-11)
        assert mycc.converged
        ref = mycc.e_tot + mycc.ccsd_t()
    result = mrcc.run(water, method, frozen=frozen, etol=10, threads=2, timeout=300)
    assert abs(result.e_tot-ref) < 1.e-7


def test_observed_external_records(tmp_path):
    """Check the saved ORCA diagnostics using the actual integral values."""
    mod = runpy.run_path(str(Path(__file__).parents[1]/'benchmarks/mrcc_orca.py'))
    with np.load(mod['ARCHIVE'], allow_pickle=False) as data:
        records, errors, comparison = mod['analyse'](data)
    assert len(records) == 22
    for name, row in records.items():
        assert row['normal'] and row['orca_exit'] == 0 and row['child_status'] == 32512
        assert row['mrcc_bytes'] == 0 and row['final'] == 0.
        method = row['method']
        if method in ('CCSD(T)_L', 'CCSDT(Q)_L', 'MP4'):
            assert row['control'] == records['H4-CISD-False']['control']
            continue
        spec = mrcc.Input(method.upper(), row['norb'], row['nelec'], int(row['frozen']),
                          row['e_scf'], 0., 9, 4096)
        path = tmp_path/name
        mrcc._control(spec, path)
        header, _, occ = path.read_text().splitlines()
        assert list(map(float, header.split())) == row['control']
        assert list(map(int, occ.split())) == row['occupation']
    assert max(abs(v) for k, v in errors.items() if k.endswith('False')) < 1.e-12
    for species, offset, pairs in [('H2O', -.393658572029, 120), ('HF', -4.200612635193, 5227)]:
        assert abs(errors[f'{species}-CCSDT-True'] - offset) < 1.e-11
        stats = comparison[species]
        assert max(abs(stats['core_error']), stats['h_error']) < 1.e-12
        assert stats['left_1']['max_error'] > .9
        assert stats['left_2']['matched'] == stats['left_2']['count'] == pairs
        assert stats['left_2']['max_error'] < 1.e-12
