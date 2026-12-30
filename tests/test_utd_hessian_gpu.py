"""Unrestricted orbital frames, signed transitions and spin fields on a device."""
import numpy as np
import pytest
from pyscf.dft import libxc

from benchmarks.utd_cpcm import XC, molecule, solve
from electrolites import _utd_second, utd_hessian, utd_response

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('name,method,tda,env,point', [
    ('nh2', 'uhf', True, 'vac', False), ('nh2', 'uhf', False, 'vac', False),
    ('nh2', 'uhf', True, 'opt', False), ('nh2', 'uhf', False, 'eq', False),
    ('ch2', 'uhf', False, 'opt', True), ('nh2', 'slater', True, 'vac', False),
    ('nh2', 'vwn', True, 'vac', False), ('nh2', 'pbe', False, 'vac', False),
    ('nh2', 'pbe0', True, 'opt', False), ('nh2', 'cam', False, 'eq', False),
    ('ch2', 'tpss', False, 'opt', True), ('ch2', 'tpssh', True, 'eq', True)])
def test_spin_frames(name, method, tda, env, point, monkeypatch):
    if method not in ('uhf', 'slater') and not libxc.test_deriv_order(XC.get(method, method), 4):
        pytest.skip('requires fourth XC derivatives')
    kw = dict(tda=tda, eps=None if env == 'vac' else 80., equilibrium=env == 'eq', point=point,
              action=True)
    mol = molecule(name)
    cpu = solve(mol, method, **kw)
    gpu = solve(mol, method, gpu=True, **kw)
    ops = mol.intor_symmetric('int1e_r', comp=3)
    fields = np.array([[ops[2], ops[1]], [ops[2], -ops[1]]])
    state = 2 if method == 'uhf' else 1
    ref = utd_response.vibrational(cpu, state)
    charge = utd_response.analyze(cpu, state)
    spin = utd_response.operators(cpu, fields, state)
    saved = gpu._scf.mo_coeff.copy()
    if env != 'vac':
        q = gpu._scf.with_solvent._intermediates['q'].copy()

    def reject(*args, **kwargs):
        pytest.fail('unexpected conversion to a CPU reference or SCF/TD restart')

    for obj in (gpu, gpu._scf):
        monkeypatch.setattr(obj, 'to_cpu', reject)
        monkeypatch.setattr(obj, 'kernel', reject)
    checked = []
    excitation = _utd_second.Root.excitation

    def verify(self, trans, trans1):
        for matrix in (self.space.a, self.space.b, self.space.t, self.w, self.delta, trans, trans1):
            assert isinstance(matrix, cp.ndarray)
        answer, residual = excitation(self, trans, trans1)
        assert isinstance(answer, cp.ndarray)
        checked.append(len(answer))
        return answer, residual

    monkeypatch.setattr(_utd_second.Root, 'excitation', verify)
    test = utd_response.vibrational(gpu, state)
    electric = utd_response.analyze(gpu, state)
    separate = utd_response.operators(gpu, cp.asarray(fields), state)
    assert checked == [12, 9, 2]
    for r in (test, electric, separate):
        assert r['backend'] == 'gpu' and r['device'] == saved.device.id
        assert r['cpscf_residual'] < 1.e-8 and r['cptd_residual'] < 1.e-8
        assert r['root_number'] == state and r['asymmetry'] < 1.e-8
    for key in ('gradient', 'hessian', 'dipole', 'dipole_derivative', 'dipole_dipole'):
        np.testing.assert_allclose(test[key], ref[key], atol=2.e-7, rtol=0.)
    for actual, expected in ((electric, charge), (separate, spin)):
        for key in ('gradient', 'hessian', 'ground_hessian', 'excitation_gradient', 'excitation_hessian'):
            np.testing.assert_allclose(actual[key], expected[key], atol=2.e-7, rtol=0.)
    cp.testing.assert_array_equal(saved, gpu._scf.mo_coeff)
    if env != 'vac':
        cp.testing.assert_array_equal(q, gpu._scf.with_solvent._intermediates['q'])


def test_memory_limit():
    td = solve(molecule(), gpu=True, eps=None)
    with pytest.raises(MemoryError):
        utd_hessian.kernel(td, max_memory=1.e-4)
