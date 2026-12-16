"""Cross-device checks for rotated donor subspaces and transient spectra."""
import numpy as np
import pytest

from benchmarks.transient import CASES, build_reference, calculate
from benchmarks.triplet_grad import solve_response
from electrolites import ops

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


def _compare(cpu, gpu):
    assert gpu['backend'] == 'gpu'
    assert max(gpu['root_residual']) < 1e-8
    for key in gpu:
        if key in ('initial', 'final', 'core_atoms', 'skipped_pairs'):
            np.testing.assert_array_equal(cpu[key], gpu[key])
        elif key in ('energy', 'core_population', 'R_velocity', 'R_length') or key.startswith('f_'):
            np.testing.assert_allclose(cpu[key], gpu[key], rtol=0, atol=1e-7, err_msg=key)
    if 'transient' in cpu:
        _compare(cpu['transient'], gpu['transient'])


@pytest.mark.parametrize('name,mode', [
    ('water-rhf-tda-2', 'orbital'), ('peroxide-rhf-tda-loc0', 'projected'),
    ('peroxide-rhf-td-both', 'orbital'), ('peroxide-pbe0-td-loc1', 'projected'),
    ('waters-rhf-tda-loc2', 'orbital'), ('peroxide-rhf-tda', 'orbital'),
])
def test_windows(name, mode):
    ref = CASES[name]
    host = build_reference(ref)
    cpu = calculate(host, ref, mode)
    mf = build_reference(ref, gpu=True)
    assert isinstance(mf.mo_coeff, cp.ndarray)
    gpu = calculate(mf, ref, mode)
    _compare(cpu, gpu)
    if 'xasloc' in ref:
        # Match the phases of the physical localized orbitals before
        # comparing off-diagonal elements of the rotated Fock matrix.
        first, last = ref['xasloc']
        block = slice(first, last+1)
        left = host.mo_coeff[:, block] @ cpu['core_rotation']
        right = mf.mo_coeff[:, block].get() @ gpu['core_rotation']
        overlap = left.T @ host.get_ovlp() @ right
        phase = np.sign(np.diag(overlap))
        assert np.all(phase != 0)
        np.testing.assert_allclose(overlap, np.diag(phase), atol=1e-7, rtol=0)
        aligned = gpu['projected_fock']*np.outer(phase, phase)
        np.testing.assert_allclose(cpu['projected_fock'], aligned, atol=1e-7, rtol=0)


def test_triplets():
    def analyze(gpu):
        mf = build_reference(CASES['water-rhf-tda'], gpu=gpu)
        # The iterative CPU reference stalls for this triplet manifold.
        # Compare the same four roots of the dense problem on both devices.
        td = mf.TDA().set(nstates=4, singlet=False, conv_tol=1e-9)
        solve_response(td, True, dense=True)
        return ops.transient(td, 'all', multipoles=True, semiclassical=True)

    _compare(analyze(False), analyze(True))
