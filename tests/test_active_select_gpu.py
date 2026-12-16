"""GPU active-space selection with matched SCF orbitals and a downstream CI."""
import numpy as np
import pytest
from pyscf import mcscf, scf
from pyscf.mcscf import apc as cpu_apc, dmet_cas as cpu_dmet

from benchmarks.active_selection import case as selection_case
from benchmarks.population_analysis import system

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.fixture(scope='module', params=['water', 'rohf', 'uhf', 'cucl2'])
def case(request):
    mf, labels, size = selection_case(request.param)
    return mf, mf.to_gpu(), labels, size


def check_span(mf, x, no, ne, c):
    from electrolites import active_space
    assert x['ncas'] == no and x['nelecas'] == ne
    assert isinstance(x['mo'], cp.ndarray) and x['backend'] == 'gpu'
    ref = dict(mo=c, ncas=no, nelecas=ne, ncore=(mf.mol.nelectron-ne)//2)
    tr = active_space.track(ref, x, mf.mol)
    assert tr['same_size']
    for block in ('core', 'active', 'virtual'):
        np.testing.assert_allclose(tr[block], 1., atol=2e-9, rtol=0)


@pytest.mark.parametrize('orth', ['meta_lowdin', 'lowdin'])
def test_dmet(case, orth):
    from electrolites import active_space
    mf, gpu, labels, _ = case
    no, ne, c = cpu_dmet.kernel(mf, mf.make_rdm1(), labels, orth_method=orth)
    x = active_space.dmet_cas(gpu, labels, orth_method=orth)
    check_span(mf, x, no, ne, c)


def test_apc(case):
    from electrolites import active_space
    mf, gpu, _, size = case
    ref = cpu_apc.APC(mf, max_size=size, fixed=True, verbose=0)
    no, ne, c = ref.kernel()
    x = active_space.apc(gpu, size, fixed=True)
    np.testing.assert_allclose(x['entropies'], ref.entropies, atol=2e-8, rtol=0)
    check_span(mf, x, no, sum(ne), c)


@pytest.mark.parametrize('method', ['dmet', 'apc'])
def test_end_to_end(method):
    from electrolites import active_space, casscf_gpu, local_spin
    mol, _ = system('water')
    mf = scf.RHF(mol).to_gpu().run(conv_tol=1e-12)
    if method == 'dmet':
        x = active_space.dmet_cas(mf, 'O 2p')
    else:
        x = active_space.apc(mf, (4, 5), fixed=True)
    # The PySCF CAS driver holds a host orbital matrix, including when
    # the FCI sigma builds, RDM and two-electron contractions run on GPU.
    c = cp.asnumpy(x['mo'])
    mc = casscf_gpu.CASCI(mf, x['ncas'], x['nelec'])
    energy = mc.kernel(c)[0]
    cpu = mcscf.CASCI(mf.to_cpu(), x['ncas'], x['nelec'])
    assert abs(cpu.kernel(c)[0]-energy) < 1e-8
    spin = local_spin.from_cas(mc, backend='gpu')
    assert abs(spin['total_s2']) < 1e-8
