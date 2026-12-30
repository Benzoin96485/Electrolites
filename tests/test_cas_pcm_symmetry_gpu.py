"""Device C-PCM and exact or density-fitted symmetric CAS on a rotated molecule."""
import numpy as np
import pytest
from pyscf import mcscf, scf

from benchmarks.cas_pcm_symmetry import molecule
from electrolites import symmetry
from test_cas_pcm_symmetry import mixed, solve

cp = pytest.importorskip('cupy')
try:
    cp.zeros(1)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('requires a CUDA device', allow_module_level=True)
pytest.importorskip('gpu4pyscf')

from gpu4pyscf import scf as gscf  # noqa: E402
from electrolites import casscf_gpu, fci_gpu  # noqa: E402


@pytest.fixture(scope='module')
def pair():
    mol = molecule(True)
    cpu = scf.RHF(mol).run(conv_tol=1.e-12)
    gpu = symmetry.adapt(gscf.RHF(mol)).run(conv_tol=1.e-12)
    assert abs(cpu.e_tot-gpu.e_tot) < 1.e-9
    return cpu, gpu


@pytest.mark.parametrize('kind', ['CASCI', 'CASSCF'])
@pytest.mark.parametrize('df', [False, True])
def test_mixed_irrep_device(pair, kind, df):
    cpu, gpu = pair
    a = getattr(mcscf, kind)(cpu, 3, 4)
    b = getattr(casscf_gpu, kind)(gpu, 3, 4, density_fit=df)
    if df:
        a = a.density_fit(auxbasis=b.with_df.auxbasis)
    host = solve(mixed(a))
    before = fci_gpu.STATS['sigma']
    out = solve(mixed(b), cpu.mo_coeff)
    assert out.gpu and fci_gpu.STATS['sigma'] > before
    assert isinstance(out.field.static.surface['grid_coords'], cp.ndarray)
    assert isinstance(out.field.static.v_grids_n, cp.ndarray)
    assert [s['irrep'] for s in out.labels] == ['A1', 'A2', 'A2']
    assert [s['multiplicity'] for s in out.labels] == pytest.approx([1., 1., 3.], abs=1.e-7)
    assert out.field.errors['operator'] < 1.e-9
    assert out.e_tot == pytest.approx(host.e_tot, abs=1.e-8)
    tol = 2.e-8 if kind == 'CASCI' else 1.e-5
    np.testing.assert_allclose(out.dm, host.dm, atol=tol, rtol=0.)
    np.testing.assert_allclose(out.e_states, host.e_states, atol=tol, rtol=0.)


def test_device_selected_irrep(pair):
    cpu, gpu = pair
    a = mcscf.CASCI(cpu, 3, 4)
    b = casscf_gpu.CASCI(gpu, 3, 4, density_fit=False)
    a.wfnsym = b.wfnsym = 'A2'
    ref = solve(a)
    out = solve(b, cpu.mo_coeff)
    assert out.labels[0]['irrep'] == 'A2'
    assert out.labels[0]['multiplicity'] == pytest.approx(3.)
    assert out.e_tot == pytest.approx(ref.e_tot, abs=1.e-9)
    assert out.nevpt2()['e_corr'] == pytest.approx(ref.nevpt2()['e_corr'], abs=1.e-6)
