"""Shell-sliced CSF forces and their device execution path."""
import json

from numpy.testing import assert_allclose
import pytest
from pyscf import gto, scf

from benchmarks.csf_ropt2 import reference
from benchmarks.csf_ropt2_gradient import DATA
from electrolites import _csf_blocked as blocked
from electrolites import csf_rohf, csf_ropt2

CASES = ('ch2s_exact', 'ch2t_ri', 'hnos_ri_fc_cisd', 'lih', 'oh_exact')


def example(name):
    mf, ref, options = reference(json.loads(DATA.read_text())['runs']['gradientfine'], name)
    state = csf_rohf.scf(mf, ref['csf'], mo_coeff=ref['mo_coeff'], conv_tol_grad=1.e-11,
                         max_cycle=800)
    if name == 'lih':
        options.update(internal='cepa0', auxbasis='def2-svp-ri')
    return mf, state, options


def compare(calc, dense):
    assert calc['blocked'] and not dense['blocked']
    assert calc['atoms'] == dense['atoms'] == (1, 0)
    assert calc['estimated_memory_mb'] < dense['estimated_memory_mb']
    assert calc['response_residual'] < 1.e-9
    assert calc['linearized_residual'] < 1.e-9
    assert calc['divided_differences'] == dense['divided_differences']
    if dense['axial_residual'] is not None:
        assert calc['axial_residual'] < 1.e-8
    for k in ('gradient', 'reference_gradient', 'internal_gradient', 'external_gradient',
              'orbital_curvatures'):
        assert_allclose(calc[k], dense[k], rtol=0, atol=2.e-9)
    assert len(calc['class_gradients']) == 8
    for k, value in calc['class_gradients'].items():
        assert_allclose(value, dense['class_gradients'][k], rtol=0, atol=2.e-9)


@pytest.mark.parametrize('name', CASES)
def test_host(name, monkeypatch):
    mf, state, opts = example(name)
    opts.update(return_info=True, atmlst=[1, 0])
    dense = csf_ropt2.gradient(mf, state, **opts)
    # DF makes an auxiliary Mole by copying the instance. Keep the method
    # unbound here so each molecule evaluates its own integrals.
    original = type(mf.mol).intor
    seen = []

    def limited(mol, intor, *args, **kwargs):
        if intor.startswith('int2e_ip1'):
            first, last, *tail = kwargs['shls_slice']
            assert tuple(tail) == (0, mf.mol.nbas)*3
            assert last-first < mf.mol.nbas
            seen.extend(range(first, last))
        return original(mol, intor, *args, **kwargs)

    monkeypatch.setattr(type(mf.mol), 'intor', limited)
    out = csf_ropt2.gradient(mf, state, blocked=True, **opts)
    shells = mf.mol.aoslice_by_atom()
    assert seen == [i for atom in (1, 0) for i in range(*shells[atom, :2])]
    assert out['backend'] == 'cpu'
    compare(out, dense)


@pytest.mark.parametrize('name', CASES)
def test_gpu(name, monkeypatch):
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no GPU')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('no GPU')
    mf, state, opts = example(name)
    opts.update(return_info=True, atmlst=[1, 0])
    dense = csf_ropt2.gradient(mf, state, **opts)
    device = mf.to_gpu()
    c = state['mo_coeff']
    if name in ('lih', 'oh_exact'):
        c = cp.asarray(c)
        state = dict(state, mo_coeff=c)
        compare(csf_ropt2.gradient(mf, state, blocked=True, **opts), dense)
    original = blocked.BlockedOrbitals._solve
    calls = []

    def monitored(self, fields):
        assert isinstance(self.hessian, cp.ndarray)
        assert isinstance(self.g, cp.ndarray)
        assert isinstance(fields, cp.ndarray)
        assert self.g.shape[-1] == self.no < self.g.shape[0]
        calls.append(fields.shape)
        return original(self, fields)

    monkeypatch.setattr(blocked.BlockedOrbitals, '_solve', monitored)
    out = csf_ropt2.gradient(device, state, **opts)
    assert len(calls) == 6
    assert state['mo_coeff'] is c
    assert isinstance(out['center']['mo_coeff'], cp.ndarray)
    assert out['backend'] == 'gpu'
    compare(out, dense)
    with pytest.raises(ValueError, match='blocked'):
        csf_ropt2.gradient(device, state, blocked=False, **opts)


def test_workspace_and_invalid_modes():
    mf, state, opts = example('ch2s_exact')
    with pytest.raises(ValueError, match='blocked'):
        csf_ropt2.gradient(mf, state, blocked=1)
    mf.max_memory = 18
    with pytest.raises(MemoryError, match='max_memory'):
        csf_ropt2.gradient(mf, state, **opts)
    g = csf_ropt2.gradient(mf, state, blocked=True, **opts)
    assert_allclose(g.sum(0), 0., atol=1.e-9)
    mf.max_memory = 11
    with pytest.raises(MemoryError, match='max_memory'):
        csf_ropt2.gradient(mf, state, blocked=True, **opts)


def test_empty_response():
    mf = scf.ROHF(gto.M(atom='H 0 0 0', basis='sto-3g', spin=1, verbose=0)).run()
    ref = csf_rohf.scf(mf, '+')
    out = csf_ropt2.gradient(mf, ref, blocked=True, return_info=True)
    assert out['orbital_curvatures'].size == 0
    assert_allclose(out['gradient'], 0., atol=1.e-12)
