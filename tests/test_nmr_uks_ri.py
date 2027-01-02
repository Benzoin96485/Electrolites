"""The GPU class differentiates its own RI-J and RI-JK references."""
import pytest
from numpy.testing import assert_allclose

from benchmarks.nmr_uks_ri import check, nmr
from tests.test_nmr_response import NH2, _run
from tests.test_ump2_ri_shielding import LDA, TPSS, solve

cp = pytest.importorskip('cupy')
try:
    devices = cp.cuda.runtime.getDeviceCount()
except cp.cuda.runtime.CUDARuntimeError:
    devices = 0
if not devices:
    pytest.skip('CUDA required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')

from electrolites.nmr_uks import NMR  # noqa: E402


@pytest.fixture(scope='module', autouse=True)
def gpu_backend():
    from electrolites import fastdfj, xc_omega  # noqa: F401
    xc_omega.apply()


@pytest.mark.parametrize('only', [True, False])
@pytest.mark.parametrize('atom', [0, 1])
def test_energy(only, atom):
    result = check(only, atom=atom)
    assert result['energy_difference'] < 2.e-5
    assert result['cpu_difference'] < 1.e-4


@pytest.mark.parametrize('xc', [None, 'pbe', LDA, 'camb3lyp', 'tpss', TPSS])
@pytest.mark.parametrize('only', [True, False])
def test_fitted(only, xc):
    cpu = solve(only, xc)
    gpu = cpu.to_gpu()
    opt = NMR(gpu)
    opt.shielding_nuc = [2, 0]
    x = opt.shielding()
    r = nmr.shielding(cpu, opt.shielding_nuc)
    assert_allclose(x, r['total'], atol=1.e-4, rtol=1.e-8)
    assert_allclose(opt.para(opt.mo10)*nmr.PPM, r['para'], atol=1.e-4, rtol=1.e-8)
    assert_allclose(opt.dia()*nmr.PPM, r['dia'], atol=1.e-6, rtol=1.e-8)
    assert 'CPHF' in opt.timings
    # Compare the explicit derivative and first-order orbitals separately.
    xp, kind, rsh, _ = nmr._prepare(cpu, 1.e-10, 80, london=True, allow_df=True)
    target = nmr._london_response(cpu, xp, kind, rsh, 1.e-10, 80, 4096)
    assert_allclose(opt.get_fock().get(), target.f1, atol=1.e-6, rtol=1.e-7)
    for s, mo in enumerate(opt.mo10):
        occ = cpu.mo_occ[s] > 0
        assert_allclose(mo.get()[:, ~occ], target.u[s], atol=1.e-6, rtol=1.e-7)


@pytest.mark.parametrize('only', [True, False, None])
@pytest.mark.parametrize('xc', ['tpss', 'camb3lyp'])
def test_uncoupled_and_direct_k(only, xc):
    cpu = solve(only, xc) if only is not None else _run(NH2, xc, spin=1, basis='sto-3g')
    obj = NMR(cpu.to_gpu())
    obj.host_2e = True
    a = obj.kernel()
    obj.host_2e = False
    b = obj.kernel()
    assert_allclose(a, b, atol=1.e-5)
    assert_allclose(b, nmr.shielding(cpu)['total'], atol=1.e-4, rtol=1.e-7)
    obj.cphf = False
    x = obj.kernel()
    assert abs(x-b).max() > 1.e-3
    h = obj.get_fock()
    for direct, supplied in zip(obj.mo10, obj.solve_mo1(h)):
        assert_allclose(direct.get(), supplied.get(), atol=1.e-10)


def test_scope(monkeypatch):
    from pyscf.dft import libxc

    mf = solve(False, 'tpss').to_gpu()
    with monkeypatch.context() as p:
        p.setattr(mf, 'with_solvent', object(), raising=False)
        with pytest.raises(NotImplementedError, match='C-PCM'):
            NMR(mf).get_fock()
    with monkeypatch.context() as p:
        p.setattr(mf, 'do_nlc', lambda: True)
        with pytest.raises(NotImplementedError, match='nonlocal'):
            NMR(mf).get_fock()
    monkeypatch.setattr(libxc, 'needs_laplacian', lambda xc: True)
    with pytest.raises(NotImplementedError, match='Laplacian'):
        NMR(mf).get_fock()
