"""Device-side response contractions, compared to the CPU implementation."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks.fic_nevpt_field import BEH2, NH2, reference
from electrolites import fic_nevpt_properties as props
from electrolites.fic_nevpt import fic_nevpt

cp = pytest.importorskip('cupy')


@pytest.fixture(scope='module', autouse=True)
def _device():
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f'CUDA unavailable: {exc}')


@pytest.mark.parametrize('atom,ne,spin,order,frozen,renorm', [
    (BEH2, 2, 0, 3, 0, False),
    (NH2, 3, 1, 4, 1, True),
    (BEH2, 2, 0, 7, 0, False),
    (BEH2, 2, 0, 7, 0, True),
])
def test_response_device(atom, ne, spin, order, frozen, renorm, monkeypatch):
    mc = reference(atom, 2, ne, spin)
    cpu, gpu = [fic_nevpt(mc, order, renormalize=renorm, nfrozen=frozen, backend=name)
                for name in ('cpu', 'gpu')]
    p, q = cpu.properties(), gpu.properties()
    # Build the CPU reference before instrumenting the GPU contractions.
    ref = p.make_rdm1(by_order=True)
    orig = props.F.M.contract_terms
    counts = []

    def monitor(terms, out, data, inputs=(), result=None, *args, **kwargs):
        if out and out[0] == ('bra', 'order'):
            assert data.xp is cp and isinstance(result, cp.ndarray)
            assert all(isinstance(c, cp.ndarray) for _, c in inputs)
            counts.append(len(terms))
        return orig(terms, out, data, inputs, result, *args, **kwargs)

    monkeypatch.setattr(props.F.M, 'contract_terms', monitor)
    diff = abs(q.make_rdm1(by_order=True) - ref).max()
    assert counts and diff < 1.e-10
    print(order, frozen, renorm, 'GPU terms', sum(counts), 'density error', diff)
    assert_allclose(gpu.energies, cpu.energies, atol=1.e-11, rtol=0.)
    for kind in ('dyall', 'fixed', 'expectation'):
        kwargs = dict(kind=kind, by_order=kind != 'expectation')
        ao = q.make_rdm1(True, **kwargs)
        mu = q.dipole(**kwargs)
        assert np.isfinite(ao).all() and np.isfinite(mu).all()
        assert_allclose(ao, p.make_rdm1(True, **kwargs), atol=1.e-10, rtol=0.)
        assert_allclose(mu, p.dipole(**kwargs), atol=1.e-10, rtol=0.)


def test_polarized_basis():
    """Use the archived CASSCF orbitals without reoptimizing them."""
    import json
    from pyscf import gto, mcscf, scf
    from benchmarks.fic_nevpt import DATA

    case = json.loads(DATA.read_text())['CH2 cc-pVDZ']
    mol = gto.M(atom=case['atom'], unit='B', basis=case['basis'], verbose=0)
    mc = mcscf.CASCI(scf.RHF(mol), 2, 2)
    mc.fix_spin_(ss=0)
    mc.fcisolver.conv_tol = 1.e-13
    mc.kernel(np.array(case['mo']))
    cpu, gpu = [fic_nevpt(mc, 8, nfrozen=1, backend=name) for name in ('cpu', 'gpu')]
    record, = [c for c in case['calculations'] if len(c['energies']) == 7]
    assert_allclose(gpu.energies[2:], record['energies'], atol=1.e-9, rtol=0.)
    p, q = cpu.properties(), gpu.properties()
    for kind in ('dyall', 'fixed', 'expectation'):
        opts = dict(kind=kind, by_order=kind != 'expectation')
        err = abs(q.make_rdm1(True, **opts) - p.make_rdm1(True, **opts)).max()
        print('CH2 cc-pVDZ', gpu.dimension, kind, 'dm', err, 'dipole', q.dipole(kind=kind))
        assert err < 1.e-10
        assert_allclose(q.dipole(**opts), p.dipole(**opts), atol=1.e-10, rtol=0.)
