"""A100/CPU checks for spin-changing SOC and 2p absorption."""
import numpy as np
import pytest
from pyscf import gto, scf

from electrolites import rocis_convergence, rocis_soc

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('edge,fit,method', [
    (False, False, 'exact'), (False, True, 'ri1x'),
    (True, False, '1e'), (True, True, 'exact'),
])
def test_soc_gpu(edge, fit, method):
    from gpu4pyscf import scf as gpu_scf
    atom = 'P 0 0 0; H 0 1.041 .965; H .07 -1.05 .962' if edge else 'C 0 0 0; H 0 .96 .56; H 0 -.96 .56'
    mol = gto.M(atom=atom, basis='def2-svp', spin=1 if edge else 2, verbose=0)

    def solve(module):
        mf = module.ROHF(mol)
        if fit:
            mf = mf.density_fit(auxbasis='def2-universal-jkfit')
        return mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-8, max_cycle=150)

    cpu, gpu = solve(scf), solve(gpu_scf)
    assert abs(cpu.e_tot-gpu.e_tot) < 1.e-8

    def calculate(mf, device):
        opts = dict(nroots=5, higher=4, method=method, somf_device=device)
        if edge:
            return rocis_soc.l_edge(mf, (2, 4), **opts)
        return rocis_soc.analyze(mf, lower=4, lower_space='complete', **opts)

    ref, got = calculate(cpu, 'cpu'), calculate(gpu, 'gpu')
    assert got['backend'] == 'gpu' and ref['backend'] == 'cpu'
    assert got['somf_device'] == ('gpu' if method == 'exact' else 'cpu')
    assert max(got['root_residual']) < 1.e-9
    for sec in got['sectors'].values():
        coeff = sec['coeff']
        assert isinstance(coeff, np.ndarray)
        np.testing.assert_allclose(coeff @ coeff.T, np.eye(len(coeff)), rtol=0, atol=1.e-10)
    for key in ('spin_free', 'ground_energy', 'energies', 'energy'):
        np.testing.assert_allclose(ref[key], got[key], rtol=0, atol=2.e-7, err_msg=key)
    # Sublevel rotations can change individual lines.
    grid = np.linspace(ref['energy_ev'].min()-.5, ref['energy_ev'].max()+.5, 401)
    a, b = (rocis_soc.spectrum(r, grid) for r in (ref, got))
    np.testing.assert_allclose(a, b, atol=2.e-7, rtol=2.e-5)
    counts = [(2, 1, 0), (4, 2, 0 if edge else 2), (5, 4, 0 if edge else 4)]
    scan = rocis_convergence.soc(got, counts, grid)
    assert scan['backend'] == 'gpu'
    for row in scan['points']:
        n, hi, lo = row['requested']
        kw = dict(nroots=n, higher=hi, lower=lo, method=method, somf_device='cpu',
                  complete_multiplets=True)
        direct = (rocis_soc.l_edge(cpu, (2, 4), **kw) if edge else
                  rocis_soc.analyze(cpu, lower_space='complete', **kw))
        np.testing.assert_allclose(row['energies'], direct['energies'], rtol=0, atol=2.e-7)
        np.testing.assert_allclose(row['profile'], rocis_soc.spectrum(direct, grid),
                                   atol=2.e-7, rtol=2.e-5)
    assert abs(np.linalg.norm(ref['soc'])-np.linalg.norm(got['soc'])) < 1.e-7
    if edge:
        for key in ('l2_hole', 'l3_hole', 'core_hole'):
            np.testing.assert_allclose(ref[key], got[key], rtol=0, atol=2.e-6)


def test_complete_multiplets_gpu():
    from gpu4pyscf import scf as gpu_scf
    mol = gto.M(atom='Na 0 0 0', basis='def2-svp', spin=1, verbose=0)
    mf = gpu_scf.ROHF(mol).run(conv_tol=1.e-12)
    opts = dict(acceptor_stop=5, complete_multiplets=True, method='1e')
    result = rocis_soc.l_edge(mf, (2, 4), nroots=1, **opts)
    assert result['sectors'][0]['retained_roots'] == 3
    grid = np.linspace(min(result['energy_ev'])-1., max(result['energy_ev'])+1., 300)
    scan = rocis_convergence.soc(result, [(2, 0, 0)], grid)
    assert scan['points'][0]['retained'] == (3, 0, 0)
    assert scan['points'][0]['relative_l1'] < 1.e-10
