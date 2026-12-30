"""Actual device energy, local RI and transpose solves for F05."""
import numpy as np
import pytest
from pyscf import gto, scf

from benchmarks.dlpno_hfc_fields import AUX, TIGHT
from electrolites import dlpno_hfc

cp = pytest.importorskip('cupy')
if not cp.is_available():
    pytest.skip('needs a CUDA device', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('name', ['qro', 'rohf', 'triplet', 'qro_sharded'])
def test_device_response(name, monkeypatch):
    sharded = name == 'qro_sharded'
    if sharded:
        if cp.cuda.runtime.getDeviceCount() < 2:
            pytest.skip('requires two CUDA devices')
        monkeypatch.setenv('DLPNO_OPEN_CCSD_DEVICES', '1,0')
        monkeypatch.setenv('DLPNO_OPEN_CCSD_PIPELINE', '1')
        monkeypatch.setenv('DLPNO_OPEN_CCSD_BATCH', '1')
        name = 'qro'
    current = cp.cuda.Device().id
    if name == 'triplet':
        atoms, spin = 'C 0 0 0; H .2 .9 .64; H 0 -.8 .62', 2
    else:
        atoms, spin = 'N 0 0 0; H 0 .8 .6; H .1 -.85 .6', 1
    mol = gto.M(atom=atoms, spin=spin, basis='6-31g', verbose=0)
    mf = (scf.ROHF if name == 'rohf' else scf.UHF)(mol)
    mf.run(conv_tol=1e-12, conv_tol_grad=1e-9, max_cycle=200)
    opts = dict(density=('unrelaxed', 'derivative'), auxbasis=AUX, **TIGHT)
    if name != 'rohf':
        opts['qro_fock'] = 'spin_blocks'
    if name == 'triplet':
        opts.update(pno='full')
    else:
        opts.update(pno='normal', frozen_core=True, T_CUT_PNO=1e-5, T_CUT_PAIRS=1e-2)
    cpu = dlpno_hfc.kernel(mf, **opts)
    dev = dlpno_hfc.kernel(mf.to_gpu() if name == 'qro' else mf, driver='gpu',
                           backend='cupy', uhf_stability=None, **opts)
    assert isinstance(dev.solver.solver.J2c, cp.ndarray)
    assert cp.cuda.Device().id == current
    assert abs(cpu.e_tot-dev.e_tot) < 2e-9
    for k in opts['density']:
        if sharded:
            operator = dev.diagnostics[k]['ccsd']['operator']
            assert operator['build']['pipeline']
            assert [p['device'] for p in operator['shards']] == [1, 0]
            assert all(p['calls'] > 0 for p in operator['shards'])
        ri = dev.diagnostics[k]['ri']
        assert ri['producer'] == 'local_gpu_3center_host_metric'
        assert ri['integral_blocks']['gpu_integral_calls'] > 0
        assert not ri['integral_blocks'].get('derivative_elements')
        np.testing.assert_allclose(cpu.dm[k], dev.dm[k], rtol=0, atol=5e-8)
        for h, d in zip(cpu.hfc[k], dev.hfc[k]):
            np.testing.assert_allclose(h['A'], d['A'], rtol=0, atol=5e-5)
        for h, d in zip(cpu.efg[k], dev.efg[k]):
            np.testing.assert_allclose(h['V'], d['V'], rtol=0, atol=2e-7)


def test_unrelaxed_from_cc_checkpoint(tmp_path, monkeypatch):
    from electrolites.dlpno import checkpoint

    mol = gto.M(atom='N 0 0 0; H .08 .84 .59; H .01 -.78 .61',
                spin=1, basis='6-31g', verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-10, max_cycle=200)
    path = str(tmp_path/'pnos')
    monkeypatch.setenv('DLPNO_CKPT_PNO', path)
    r = dlpno_hfc.kernel(mf, 'normal', driver='gpu', backend='cupy', auxbasis=AUX,
                         uhf_stability=None, frozen_core=True, qro_fock='average', **TIGHT)
    monkeypatch.delenv('DLPNO_CKPT_PNO')
    loaded = checkpoint.load(path)
    assert 'tot' not in loaded.e
    assert abs(loaded.resume_cc()-r.e_tot) < 1e-10
    dm, info = dlpno_hfc.densities(loaded, backend='cupy', integral_backend='local',
                                   ri_backend='gpu')
    assert info['unrelaxed']['fixed_frame']
    np.testing.assert_allclose(dm['unrelaxed'], r.dm['unrelaxed'], rtol=0, atol=2e-8)
