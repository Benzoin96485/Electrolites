"""Independent host transition strings and off-diagonal QD-NEVPT2 checks."""
import numpy as np
import pytest
from pyscf import fci, gto, scf

from electrolites import caspt2_gpu as C, mrpt2_multistate as MS
from electrolites.cas_magnetic import CASReference


def test_transition_strings():
    """Compare every <b|E_pq E_rs E_tu|k> with explicit creation/annihilation."""
    rng = np.random.default_rng(900)
    bra, ket = rng.normal(size=(2, 3, 3))
    out = C.host_transition_strings(bra, ket, 3, (2, 1))

    def excitation(ci, p, q):
        a = fci.addons.des_a(ci, 3, (2, 1), q)
        b = fci.addons.des_b(ci, 3, (2, 1), q)
        return fci.addons.cre_a(a, 3, (1, 1), p) + fci.addons.cre_b(b, 3, (2, 0), p)

    unit = np.eye(9).reshape(9, 3, 3)
    ops = np.array([[excitation(ci, p, q).ravel() for ci in unit]
                    for p in range(3) for q in range(3)]).transpose(0, 2, 1)
    expected = ket.ravel()
    for order in range(4):
        got = out[('E',) * order]
        assert np.max(abs(got - (expected @ bra.ravel()).reshape((3,) * (2 * order)))) < 1e-12
        expected = np.einsum('pij,...j->p...i', ops, expected)


@pytest.fixture(scope='module', params=[False, True], ids=['exact', 'fit'])
def mc(request):
    mol = gto.M(atom='N 0 0 .1; H .1 1.6 -.9; H 0 -1.4 -1', unit='B',
                spin=1, basis='sto-3g', verbose=0)
    mf = scf.ROHF(mol).run(conv_tol=1e-12)
    return CASReference(mf, 3, 3, {.5: 3}, density_fit=request.param).solver((2, 1))


@pytest.mark.parametrize('contraction', ['sc', 'fic'])
def test_host_qd(mc, contraction, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('host QD-NEVPT2 used a device routine')

    monkeypatch.setattr(C, 'transition_strings', forbidden)
    monkeypatch.setattr(C, 'dyall_strings', forbidden)
    if C.cp is not None:
        monkeypatch.setattr(C.cp, 'asarray', forbidden)
    opts = dict(contraction=contraction, backend='cpu', nfrozen=1)
    full = MS.QDNEVPT2(mc, **opts, h_class='store')
    full.kernel()
    assert all(pt.xp is np for pt in full.pts)
    assert abs(full.b - np.diag(np.diag(full.b))).max() > 1e-5
    assert np.allclose(full.heff, np.diag(mc.e_tot) + .5 * (full.b + full.b.T), atol=1e-12, rtol=0)
    block = MS.QDNEVPT2(mc, **opts, h_class='blocks', h_block_size=1)
    block.kernel()
    assert all(pt._subs.h is not None for pt in block.pts)
    assert np.max(abs(block.b - full.b)) < 1e-11
    assert np.max(abs(block.heff - full.heff)) < 1e-11


@pytest.mark.parametrize('contraction', ['sc', 'fic'])
def test_device_qd(mc, contraction):
    cp = pytest.importorskip('cupy')
    if not cp.cuda.is_available():
        pytest.skip('no GPU')
    opts = dict(contraction=contraction, nfrozen=1, h_class='blocks', h_block_size=1)
    host = MS.QDNEVPT2(mc, backend='cpu', **opts)
    gpu = MS.QDNEVPT2(mc, **opts)
    host.kernel()
    gpu.kernel()
    assert all(pt.xp is cp for pt in gpu.pts)
    assert abs(gpu.b - host.b).max() < 1e-9
    assert abs(gpu.heff - host.heff).max() < 1e-9
