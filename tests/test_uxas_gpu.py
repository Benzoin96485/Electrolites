"""Host and device parity for real unrestricted spectra."""
import numpy as np
import pytest

from benchmarks.uxas import CASES, build_reference, calculate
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
        elif key in ('energy', 'spin_weight', 'core_population', 's2', 'reference_s2',
                     'R_length', 'R_velocity') or key.startswith('f_'):
            np.testing.assert_allclose(cpu[key], gpu[key], rtol=0, atol=1e-7, err_msg=key)
        elif key == 'spin_overlap':
            np.testing.assert_allclose(abs(cpu[key]), abs(gpu[key]), rtol=0, atol=1e-7)
    if 'transient' in cpu:
        _compare(cpu['transient'], gpu['transient'])


@pytest.mark.parametrize('name,mode', [
    ('ch2-uhf-tda-core', 'orbital'), ('hco-uhf-td-partial', 'orbital'),
    ('hco-pbe0-tda-partial', 'orbital'), ('nh2-pbe-td-core', 'orbital'),
    ('peroxide-uhf-tda-loc0', 'projected'), ('no2-pbe0-td-loc1', 'orbital'),
    ('peroxide-uhf-td-both', 'projected'),
])
def test_windows(name, mode):
    ref = CASES[name]
    cpu = calculate(build_reference(ref), ref, mode)
    mf = build_reference(ref, gpu=True)
    assert isinstance(mf.mo_coeff[0], cp.ndarray)
    _compare(cpu, calculate(mf, ref, mode))


@pytest.mark.parametrize('tda', [True, False])
def test_solved_roots(tda):
    from pyscf import gto, scf
    mol = gto.M(atom='H 0 0 0; H .75 .02 0; H .95 1.6 .16', basis='sto-3g', spin=1, verbose=0)

    def solve(gpu):
        mf = scf.UHF(mol)
        if gpu:
            mf = mf.to_gpu()
        mf.run(conv_tol=1e-12, conv_tol_grad=1e-10)
        td = mf.TDA() if tda else mf.TDHF()
        td.set(nstates=4, conv_tol=1e-10, lindep=1e-18).run()
        result = ops.analyze(td, semiclassical=True)
        if tda:
            result['transient'] = ops.transient(td, 'all', multipoles=True, semiclassical=True)
        return result

    _compare(solve(False), solve(True))
