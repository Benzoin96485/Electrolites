"""Check the sparse spin propagation on the same nuclear ensemble as the CPU."""
import numpy as np
import pytest

from electrolites import aniso_hyperfine_epr as hf, aniso_radical_pair as rp

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


def test_sparse_trace_matches_cpu():
    a = rp.Radical(2.001, [hf.Nucleus(.5, 5.59, 1.87), hf.Nucleus(1., .4, -2.7)])
    b = rp.Radical(1.999, [hf.Nucleus(.5, -.566, -.3), hf.Nucleus(1.5, .37, .18)])
    answers = []
    for backend in ('cpu', 'gpu'):
        trace = rp.QuantumTrace(a, b, coupling_mhz=2.1, ks_per_us=.9, kt_per_us=35.,
                                backend=backend)
        answers.append(trace.propagate(.00021, [0., .07, .42, 1.1], samples=3, seed=987))
    cpu, gpu = answers
    assert cpu.matvecs_per_sample == gpu.matvecs_per_sample
    np.testing.assert_allclose(cpu.singlet, gpu.singlet, atol=2.e-12, rtol=0.)
    np.testing.assert_allclose(cpu.triplet, gpu.triplet, atol=2.e-12, rtol=0.)
