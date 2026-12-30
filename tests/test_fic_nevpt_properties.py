"""Order-resolved frozen-reference derivatives and normalized expectations."""
import json

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import fci

from benchmarks.fic_nevpt_field import BEH2, H2O, NH2, Determinants, reference, validate
from benchmarks.fic_nevpt_properties import DATA, replay
from electrolites.fic_nevpt import fic_nevpt

KINDS = ('dyall', 'fixed', 'expectation')


@pytest.mark.parametrize('atom,ncas,ne,spin,charge,frozen,root,order,renorm', [
    (BEH2, 2, 2, 0, 0, 0, 0, 3, False),
    (BEH2, 3, 3, 1, 1, 0, 0, 4, True),
    (NH2, 2, 3, 1, 0, 1, 0, 5, False),
    (H2O, 3, 4, 0, 0, 0, 1, 6, True),
    (H2O, 4, 4, 0, 0, 2, 0, 4, False),
])
def test_determinants(atom, ncas, ne, spin, charge, frozen, root, order, renorm):
    mc = reference(atom, ncas, ne, spin, charge, root+1)
    # Resolve the unpenalized CAS matrix in the entire M_S sector. Verify
    # the actual root and residual before fic_nevpt refines its CAS vector.
    h1, core = mc.get_h1eff()
    vectors = mc.ci if root else [mc.ci]
    addr, h = fci.direct_spin1.pspace(h1, mc.get_h2eff(), ncas, mc.nelecas,
                                     np=vectors[0].size)
    w, u = np.linalg.eigh(h)
    expected = [0, 2] if root else [0]
    if root:
        triplet = u[np.argsort(addr), 1].reshape(vectors[0].shape)
        assert abs(fci.spin_op.spin_square0(triplet, ncas, mc.nelecas)[0]-2.) < 1.e-10
    for v, e, k in zip(vectors, np.atleast_1d(mc.e_tot), expected, strict=True):
        x = v.ravel()[addr]
        assert abs(e-core-w[k]) < 1.e-10
        assert abs(x @ u[:, k]) > 1.-1.e-10
        assert np.linalg.norm(h @ x-(e-core)*x) < 1.e-10
    r = fic_nevpt(mc, order, renormalize=renorm, root=root, nfrozen=frozen)
    errors = validate(mc, r, fields=False, radius=.35)
    print(atom, errors)
    for key in ('energy', *KINDS):
        assert errors[key] < 1.e-9
    check_sum_rules(r, mc.mol)


def test_metric_projector():
    """Compare determinant SVD and overlap eigenspaces at two cutoffs."""
    mc = reference(H2O, 4, 4)
    for thresh, rank in [(1.e-6, 30), (1.e-4, 25)]:
        r = fic_nevpt(mc, 4, nfrozen=2, thresh=thresh)
        ref = Determinants(mc, r, thresh=thresh)
        assert r.dimension == len(ref.b) == rank
        assert_allclose(ref.b @ ref.b.T, np.eye(rank), atol=1.e-12, rtol=0.)
        # Obtain directions from the original overlap eigenvalue test,
        # then QR their images without dividing by small eigenvalues.
        image = []
        for raw in ref.ref.vectors().values():
            if len(raw):
                eig, u = np.linalg.eigh(raw @ raw.T)
                image.append(raw.T @ u[:, eig > thresh])
        q, _ = np.linalg.qr(np.hstack(image))
        assert q.shape[1] == rank
        err = abs(ref.b.T @ ref.b-q @ q.T).max()
        print('threshold', thresh, 'retained', rank, 'projector error', err)
        assert err < 1.e-10


def check_sum_rules(r, mol):
    p = r.properties()
    s = mol.intor_symmetric('int1e_ovlp')
    ref = np.r_[mol.nelectron, np.zeros(r.order)]
    origin = np.array([.31, -.27, .19])
    shift = -mol.charge * origin
    n = r.mo_coeff.shape[1]
    for kind in KINDS:
        dm = p.make_rdm1(kind=kind)
        assert_allclose(dm, dm.T, atol=2.e-12, rtol=0.)
        assert_allclose(dm.trace(), ref[0], atol=1.e-10, rtol=0.)
        assert_allclose(p.dipole(origin, kind=kind)-p.dipole(kind=kind), shift,
                        atol=1.e-10, rtol=0.)
        if kind == 'expectation':
            assert_allclose(dm, r.make_rdm1(), atol=1.e-11, rtol=0.)
            continue
        terms = p.make_rdm1(kind=kind, by_order=True)
        assert terms.shape == (r.order+1, n, n)
        assert_allclose(terms.sum(0), dm, atol=1.e-12, rtol=0.)
        assert_allclose(terms[1], 0., atol=0.)
        assert_allclose(terms[1:, :r.nfrozen], 0., atol=0.)
        assert_allclose(p.one_body(s, ao_repr=True, kind=kind, by_order=True), ref,
                        atol=1.e-10, rtol=0.)
        assert_allclose(p.dipole(kind=kind, by_order=True).sum(0), p.dipole(kind=kind),
                        atol=1.e-11, rtol=0.)
        z = mol.intor('int1e_r', comp=3)
        assert_allclose(p.one_body(z, ao_repr=True, kind=kind, by_order=True),
                        p.one_body(r.mo_coeff.T @ z @ r.mo_coeff, kind=kind, by_order=True),
                        atol=1.e-11, rtol=0.)
        assert_allclose(p.one_body(np.eye(n), kind=kind), ref[0], atol=1.e-10, rtol=0.)


@pytest.mark.parametrize('renorm', [False, True])
def test_finite_field(renorm):
    mc = reference()
    r = fic_nevpt(mc, 7, renormalize=renorm)
    errors = validate(mc, r)
    print(errors)
    for key in ('energy', *KINDS):
        assert errors[key] < 1.e-9
    for kind in ('dyall', 'fixed'):
        for tag in ('x', 'y', 'z', 'random'):
            coarse, fine, extrapolated = errors[kind+'_'+tag]
            assert extrapolated < 1.e-7
            assert fine < .4*coarse + 1.e-8
    p = r.properties()
    assert np.linalg.norm(p.dipole() - p.dipole(kind='fixed')) > 1.e-4
    assert np.linalg.norm(p.dipole() - p.dipole(kind='expectation')) > 1.e-3


def test_rotations_and_series_prefix():
    mc = reference()
    r = fic_nevpt(mc, 6)
    p = r.properties()
    rng = np.random.default_rng(571)
    mo = mc.mo_coeff.copy()
    for sl in (slice(0, 2), slice(2, 4), slice(4, 7)):
        size = mo[:, sl].shape[1]
        mo[:, sl] = mo[:, sl] @ np.linalg.qr(rng.normal(size=(size, size)))[0]
    mc.canonicalization = False
    mc.ci = None
    mc.kernel(mo)
    assert np.all(mc.converged)
    rotated = fic_nevpt(mc, 6)
    assert_allclose(rotated.mo_coeff[:, 2:4], mo[:, 2:4], atol=1.e-12, rtol=0.)
    q = rotated.properties()
    shorter = fic_nevpt(mc, 3).properties()
    for kind in KINDS:
        by_order = kind != 'expectation'
        full = p.make_rdm1(True, kind=kind, by_order=by_order)
        assert_allclose(q.make_rdm1(True, kind=kind, by_order=by_order), full, atol=1.e-9, rtol=0.)
        if by_order:
            assert_allclose(shorter.make_rdm1(True, kind=kind, by_order=True), full[:4],
                            atol=1.e-9, rtol=0.)


def test_no_external_space_and_invalid_inputs():
    mc = reference('H 0 0 0; H 0 0 .74')
    with pytest.raises(ValueError, match='order'):
        fic_nevpt(mc, 2).properties()
    r = fic_nevpt(mc, 5)
    assert r.dimension == 0
    check_sum_rules(r, mc.mol)
    p = r.properties()
    assert_allclose(p.make_rdm1(), r.make_rdm1(), atol=1.e-12, rtol=0.)
    assert_allclose(p.make_rdm1(by_order=True)[1:], 0., atol=0.)
    with pytest.raises(ValueError, match='kind'):
        p.make_rdm1(kind='relaxed')
    with pytest.raises(ValueError, match='decomposition'):
        p.dipole(kind='expectation', by_order=True)
    for bad in ([0, 0], [np.nan, 0., 0.]):
        with pytest.raises(ValueError):
            p.dipole(bad)
    for bad in (np.eye(3), np.eye(2) * np.nan, np.array([[0., 1.], [0., 0.]])):
        with pytest.raises(ValueError):
            p.one_body(bad)
    with pytest.raises(NotImplementedError, match='real'):
        p.one_body(np.eye(2, dtype=complex))


def test_orca_expectation():
    for key, case in json.loads(DATA.read_text()).items():
        rep = replay(int(key), case, 'cpu')
        print(rep)
        assert abs(rep['trace']-8) < 1.e-8 and rep['energy'] < 1.e-9
        assert rep['c0'] < 1.e-8
        assert rep['expectation']['density'] < 1.e-8
        assert rep['expectation']['dipole'] < 1.e-8
        if int(key) == 7:
            assert min(rep['order5'].values()) > 1.e-4


@pytest.mark.parametrize('renorm,method', [(False, 'cepa0'), (True, 'mrci')])
def test_converged_series_limit(renorm, method):
    from electrolites.fic_mrci import fic_mrci

    mc = reference('He 0 0 0; H 0 0 .78', ncas=1, charge=1)
    exact = fic_mrci(mc, method=method, conv_tol=1.e-11)
    assert exact.converged
    r = fic_nevpt(mc, 32, renormalize=renorm)
    p = r.properties()
    print(method, 'limit energy', r.e_tot-exact.e_tot,
          'density', abs(p.make_rdm1()-exact.make_rdm1()).max())
    assert_allclose(r.e_tot, exact.e_tot, atol=1.e-9, rtol=0.)
    for kind in ('dyall', 'fixed'):
        assert_allclose(p.make_rdm1(kind=kind), exact.make_rdm1(), atol=1.e-8, rtol=0.)
