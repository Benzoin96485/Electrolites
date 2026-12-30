"""Relaxed FIC-NEVPT one-body derivatives and isolated root checks."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks.fic_nevpt_field import BEH2, H2O, NH2, reference
from benchmarks.fic_nevpt_relax import check, external_operator
from electrolites import fic_nevpt_relax as response
from electrolites.fic_nevpt import fic_nevpt


@pytest.mark.parametrize('atom,ncas,ne,spin,root,order,norm,frozen,contour', [
    (BEH2, 2, 2, 0, 0, 7, False, 1, True),
    (BEH2, 2, 2, 0, 0, 7, True, 1, True),
    (NH2, 3, 3, 1, 0, 3, False, 1, False),
    (H2O, 3, 4, 0, 1, 4, False, 1, False),
])
def test_reoptimized_casci(atom, ncas, ne, spin, root, order, norm, frozen, contour):
    mc = reference(atom, ncas, ne, spin, roots=root+1)
    rep = check(mc, external_operator(mc), order=order, root=root,
                renormalize=norm, nfrozen=frozen, contour=contour)
    print(rep)
    assert rep['min_overlap'] > .9999
    assert rep['response'] > 1e-6
    coarse, fine, extrapolated = rep['errors']
    assert fine < .4 * coarse + 2e-9
    assert extrapolated < 2e-8


@pytest.mark.parametrize('thresh,rank', [(1.e-6, 30), (1.e-4, 25)])
def test_moving_rank_projector(thresh, rank):
    mc = reference(H2O, 4, 4)
    rep = check(mc, external_operator(mc), order=5, nfrozen=2, thresh=thresh, step=1e-4)
    print(rep)
    assert rep['rank'] == rank
    assert rep['errors'][-1] < 2e-8


def test_rotation_trace_and_reference_limit():
    mc = reference()
    p = fic_nevpt(mc, 6).properties()
    q = p.relaxed()
    dm = q.make_rdm1(True, by_order=True)
    assert_allclose(dm, dm.transpose(0, 2, 1), atol=1e-13)
    assert_allclose(dm.sum(0), q.make_rdm1(True), atol=1e-13)
    s = mc._scf.get_ovlp()
    assert_allclose(q.one_body(s, ao_repr=True, by_order=True),
                    np.r_[mc.mol.nelectron, np.zeros(6)], atol=1e-10, rtol=0)
    assert_allclose(q.dipole(), q.dipole([.3, .1, -.2]), atol=1e-11)
    assert_allclose(q.dipole(), q.dipole(by_order=True).sum(axis=0), atol=1e-11)
    correction = q.make_rdm1(by_order=True) - p.make_rdm1(by_order=True)
    assert abs(correction[:, 2:4, 2:4]).max() > 1e-5
    correction[:, 2:4, 2:4] = 0
    assert_allclose(correction, 0, atol=2e-10)
    rng = np.random.default_rng(76)
    mo = mc.mo_coeff.copy()
    for part in (slice(0, 2), slice(2, 4), slice(4, 7)):
        n = mo[:, part].shape[1]
        mo[:, part] = mo[:, part] @ np.linalg.qr(rng.normal(size=(n, n)))[0]
    mc.canonicalization = False
    mc.kernel(mo)
    assert mc.converged
    mc.ci *= -1
    rotated = fic_nevpt(mc, 4).properties().relaxed()
    assert_allclose(rotated.make_rdm1(True, by_order=True), dm[:5], atol=2e-10, rtol=0)
    assert_allclose(rotated.casci_gap, q.casci_gap, atol=1e-11)
    assert_allclose(rotated.metric_margin, q.metric_margin, atol=1e-11)


def test_reject_invalid_inputs_and_unstable_roots():
    mc = reference()
    p = fic_nevpt(mc, 3).properties()
    for key in ('gap_tol', 'metric_tol', 'max_memory'):
        with pytest.raises(ValueError, match=key):
            p.relaxed(**{key: 0})
    with pytest.raises(MemoryError, match='correlated determinants'):
        p.relaxed(max_memory=.001).make_rdm1()
    with pytest.raises(ValueError, match='metric near rank cutoff'):
        p.relaxed(metric_tol=2e-6).make_rdm1()
    with pytest.raises(ValueError, match='near-degenerate same-spin'):
        p.relaxed(gap_tol=2).make_rdm1()
    for kind in ('expectation', 'fixed'):
        with pytest.raises(ValueError, match='dyall'):
            p.relaxed().dipole(kind=kind)
    with pytest.raises(ValueError, match='symmetric'):
        p.relaxed().one_body(np.tril(np.ones((mc.mol.nao,)*2)))


def test_no_externals_or_no_same_spin_complement():
    r = fic_nevpt(reference('H 0 0 0; H 0 0 .74'), 4)
    p = r.properties().relaxed()
    assert r.dimension == 0 and np.isinf(p.metric_margin)
    assert_allclose(p.make_rdm1(), r.make_rdm1(), atol=1e-12, rtol=0)
    assert_allclose(p.make_rdm1(by_order=True)[1:], 0, atol=0)
    mc = reference('He 0 0 0; H 0 0 .78', ncas=1, charge=1)
    q = fic_nevpt(mc, 4).properties()
    assert np.isinf(q.relaxed().casci_gap)
    assert_allclose(q.relaxed().make_rdm1(), q.make_rdm1(), atol=1e-12, rtol=0)
    origin = np.array([.3, -.7, 1.2])
    assert_allclose(q.relaxed().dipole(origin) - q.relaxed().dipole(), -origin, atol=1e-11)


@pytest.mark.parametrize('atom,ncas,ne,spin,order,norm,frozen,thresh', [
    (BEH2, 2, 2, 0, 7, True, 0, 1e-6),
    (NH2, 3, 3, 1, 3, False, 1, 1e-6),
    (H2O, 4, 4, 0, 4, False, 2, 1e-4),
])
def test_gpu_adjoint(monkeypatch, atom, ncas, ne, spin, order, norm, frozen, thresh):
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f'CUDA unavailable: {exc}')
    mc = reference(atom, ncas, ne, spin)
    cpu, gpu = [fic_nevpt(mc, order, nfrozen=frozen, renormalize=norm, thresh=thresh,
                          backend=backend) for backend in ('cpu', 'gpu')]
    ref = cpu.properties().relaxed().make_rdm1(True, by_order=True)
    counts = []
    original = response._Metric.pullback

    def inspect(self, residual, gradient):
        for a in (self.map.data, self.raw, self.coeff, self.basis, residual, gradient):
            assert isinstance(a, cp.ndarray)
        counts.append(self.map.nnz)
        original(self, residual, gradient)

    monkeypatch.setattr(response._Metric, 'pullback', inspect)
    dm = gpu.properties().relaxed().make_rdm1(True, by_order=True)
    print(order, sum(counts), abs(ref - dm).max())
    assert sum(counts) > 0
    assert_allclose(dm, ref, atol=2e-10, rtol=0)


def test_dissociation_spin_selection():
    """At large R the neutral triplet crosses a singlet, H2+ has a true doublet pair."""
    pair = 'H 0 0 0; H 0 0 20'
    mc = reference(pair, 2, 2)
    h, _ = mc.get_h1eff()
    from pyscf import fci
    _, matrix = fci.direct_spin1.pspace(h, mc.get_h2eff(), 2, mc.nelecas, np=4)
    w = np.linalg.eigvalsh(matrix)
    assert abs(w[1] - w[0]) < 1e-10
    p = fic_nevpt(mc, 3).properties().relaxed()
    assert p.casci_gap > .1
    mc = reference(pair, 2, 1, spin=1, charge=1)
    with pytest.raises(ValueError, match='near-degenerate same-spin'):
        fic_nevpt(mc, 3).properties().relaxed().make_rdm1()


def test_degenerate_retained_metric_and_moving_projector():
    """Only the discarded row varies. The two kept eigenvalues coincide."""
    from scipy.sparse import csr_matrix

    raw = np.diag([1., 1., .5])
    direction = np.zeros_like(raw)
    direction[2, 0] = 1.
    matrix = csr_matrix(np.column_stack((raw.ravel(), direction.ravel())))
    vals, vecs = np.linalg.eigh(raw @ raw.T)
    keep = vals > .5
    support = np.arange(3)[None, :]
    # Arbitrary basis inside the degenerate kept subspace.
    transform = vecs[:, keep] @ np.array([[.6, .8], [-.8, .6]])
    amplitudes = np.zeros((2, 2, 1))
    amplitudes[1, :, 0] = transform[0]
    block = response._Metric(matrix, support, raw[None], vals, vecs, keep,
                             transform, amplitudes, np)
    residual, gradient = np.zeros((2, 3)), np.zeros((3, 2))
    residual[1, 2] = 1.
    block.pullback(residual, gradient)

    def projector(t):
        _, s, vt = np.linalg.svd(raw + t*direction)
        return vt[s*s > .5].T @ vt[s*s > .5]

    step = 1e-5
    fd = (projector(step)[2, 0] - projector(-step)[2, 0]) / step
    assert_allclose(gradient[2], [0., 4./3], atol=1e-12, rtol=0)
    assert_allclose(gradient[2, 1], fd, atol=1e-9, rtol=0)


def test_water_projector_sensitivity(monkeypatch):
    """A finite nonzero discarded direction matters for a molecular derivative."""
    mc = reference(H2O, 4, 4)
    r = fic_nevpt(mc, 5, nfrozen=2, thresh=1e-4)
    operator = external_operator(mc)
    full = r.properties().relaxed()
    dm = full.make_rdm1(by_order=True)
    original = response._Metric.pullback

    def omit_cutoff_motion(self, residual, gradient):
        # Keep the raw dR term, but suppress discarded-kept mixing.
        self.removed = self.removed[:, :0]
        original(self, residual, gradient)

    monkeypatch.setattr(response._Metric, 'pullback', omit_cutoff_motion)
    incomplete = r.properties().relaxed()
    diff = abs(dm - incomplete.make_rdm1(by_order=True)).max()
    slope = full.one_body(operator, ao_repr=True, by_order=True)
    missing = slope - incomplete.one_body(operator, ao_repr=True, by_order=True)
    print('projector correction', diff, missing)
    assert diff > 1e-6 and abs(missing[3]) > 1e-7
