"""A100 controls for UADC transport, core continuity and device snapshots."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import gto, scf

cp = pytest.importorskip('cupy')
pytest.importorskip('pyscf.adc.uadc_ee')
from benchmarks.uadc_population import control  # noqa: E402
from benchmarks.uadc_tracking import BEND, crossing, multiplet, nh2  # noqa: E402
from electrolites.uadc_cvs import CVSIP  # noqa: E402
from electrolites.uadc_gpu import UADC  # noqa: E402
from electrolites.uadc_tracking import UADCTracker  # noqa: E402
from electrolites.uadc_xas import CVSEE  # noqa: E402


@pytest.fixture(scope='module', autouse=True)
def _device():
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f'CUDA unavailable: {exc}')


@pytest.mark.parametrize('kind', BEND)
@pytest.mark.parametrize('case', [crossing, multiplet])
def test_independent_controls(case, kind):
    result = case(kind, gpu=True)
    assert max(result['error'].values()) < 1.e-8
    if kind.startswith('cvs-'):
        assert .999 < result['core'] < 1.


@pytest.mark.parametrize('kind', ['ee', 'ip', 'ea'])
def test_mixed_backends_and_unequal_frozen_orbitals(kind, monkeypatch):
    frozen = ([0], [0, 1, 6])
    cpu = control(nh2(98), kind, frozen=frozen)
    gpu = UADC(nh2(104), frozen=frozen, method_type=kind, compute_properties=True)
    gpu.kernel(nroots=3)
    before = gpu._adc_es.U.copy()

    def forbidden(*args, **kwargs):
        raise AssertionError('unexpected host conversion via solver')

    for name in ('make_rdm1', 'transition_density', 'compute_dyson_mo'):
        monkeypatch.setattr(gpu, name, forbidden)
    tracker = UADCTracker()
    tracker.update(cpu)
    c = tracker.update(gpu)
    assert c.accepted and c.index == 0 and c.scores[0, 0] > .99
    assert isinstance(tracker._reference.moments, cp.ndarray)
    assert bool(cp.array_equal(before, gpu._adc_es.U))
    gpu.conv[-1] = False
    with pytest.raises(RuntimeError, match='converge'):
        tracker.update(gpu)
    gpu.conv[-1] = True
    gpu._adc_es.residual[-1] = 1.
    with pytest.raises(RuntimeError, match='residual'):
        tracker.update(gpu)
    back = tracker.update(cpu)
    assert back.accepted and back.index == 0
    assert isinstance(tracker._reference.moments, np.ndarray)
    assert_allclose(back.scores[0, 0], c.scores[0, 0], atol=1.e-10, rtol=0.)


@pytest.mark.parametrize('cls', [CVSIP, CVSEE])
def test_different_core_rejected_then_retry(cls):
    mol = gto.M(atom='C 0 0 0; O 0 0 1.13', basis='sto-3g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-13).to_uhf()
    a, b = (cls(mf, core_orbitals=([i], [i])) for i in (0, 1))
    for model in (a, b):
        model.kernel(nroots=5)
    tracker = UADCTracker((0, 1), subspace=True)
    tracker.update(a)
    other = tracker.update(b)
    assert not other.accepted and other.core_overlap < 1.e-10
    assert 'core' in other.reason
    retry = tracker.update(a)
    assert retry.accepted and retry.core_overlap == 1.
    assert_allclose(retry.principal_cosines, np.ones(2), atol=1.e-11)
    if cls is CVSEE:
        changed = CVSEE(mf, ncvs=1, correlate_core=True)
        changed.kernel(nroots=5)
        with pytest.raises(ValueError, match='CVS model'):
            tracker.update(changed)


def test_cvs_index_moves_when_cores_are_permuted():
    mf = nh2(98)
    first = CVSIP(mf, ncvs=1)
    first.kernel(nroots=3)
    other = nh2(104)
    for i in (0, 1):
        other.mo_coeff[i, :, [0, 1]] = other.mo_coeff[i, :, [1, 0]]
        other.mo_energy[i, [0, 1]] = other.mo_energy[i, [1, 0]]
    second = CVSIP(other, core_orbitals=([1], [1]))
    second.kernel(nroots=3)
    tracker = UADCTracker((0, 1))
    tracker.update(first)
    result = tracker.update(second)
    assert result.accepted and result.core_overlap > .999
    assert result.indices == (0, 1)


def test_iterative_ee():
    """Go beyond the dense cutoff in a frozen-core cc-pVDZ UHF scan."""
    tracker = UADCTracker()
    for angle in (98., 104.):
        mol = nh2(angle).mol.copy()
        mol.build(basis='cc-pvdz')
        mf = scf.UHF(mol).run(conv_tol=1.e-12)
        a = UADC(mf, frozen=1, method_type='ee', compute_properties=True)
        a.kernel(nroots=4)
        assert a.U.shape[0] > 512 and np.max(a.residual) < a.tol_residual
        selected = tracker.update(a)
        assert selected.accepted
    assert selected.scores[0, selected.index] > .95
