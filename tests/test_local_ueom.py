"""Spin-sector local IP/EA checks on an odd-electron determinant and NH2."""
from copy import copy
import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import cc, gto, scf
from pyscf.cc import dfuccsd, eom_uccsd

from electrolites import local_ueom as le, local_ueom_ri as ri
from electrolites.dlpno.reference_cpu import CPUUDLPNO
from test_ueom_dyson import _cluster, _destroy, _exp_action, _hamiltonian, _state


NH2 = 'N 0 0 0; H .03 .8 .62; H 0 -.82 .59'
AUX = 'def2-svp-ri'


def _mf(atom, basis):
    mol = gto.M(atom=atom, basis=basis, verbose=0, spin=1)
    mf = scf.UHF(mol).run(conv_tol=1e-13)
    assert mf.converged
    return mf


@pytest.fixture(scope='module')
def h5():
    mf = _mf('H 0 0 0; H 0 .1 .70; H .2 .1 2; H 0 0 2.8; H .5 1.5 1', 'sto-3g')
    c = cc.UCCSD(mf).run(conv_tol=1e-13, conv_tol_normt=1e-11, max_cycle=150)
    assert c.converged
    c.solve_lambda()
    assert c.converged_lambda
    return c


@pytest.mark.parametrize('spin', ['alpha', 'beta'])
@pytest.mark.parametrize('fixed', [False, True])
@pytest.mark.parametrize('sector', ['IP', 'EA'])
@pytest.mark.parametrize('fitted', [False, True])
def test_explicit_spin_sector(h5, spin, fixed, sector, fitted):
    c = copy(h5)
    if fitted:
        c = dfuccsd.DFUCCSD(h5._scf)
        # Exact AO pair factorization avoids fitting errors in the independent
        # Fock-space Hamiltonian and its non-stationary commutator.
        c.with_df._cderi = np.linalg.cholesky(c.mol.intor('int2e', aosym='s4')).T.copy()
        c.t1, c.t2, c.l1, c.l2 = h5.t1, h5.t2, h5.l1, h5.l2
        c.e_hf, c.e_corr = h5.e_hf, h5.e_corr
        c.conv_tol_normt, c.max_cycle = h5.conv_tol_normt, h5.max_cycle
        c.converged = c.converged_lambda = True
    s = int(spin == 'beta')
    a, b = c.nocc
    no = a+b
    ca, cb = c.mo_coeff
    coeff = np.hstack((ca[:, :a], cb[:, :b], ca[:, a:], cb[:, b:]))
    spins = np.repeat([0, 1, 0, 1], [a, b, ca.shape[1]-a, cb.shape[1]-b])
    ops = [_destroy(i, len(spins)) for i in range(len(spins))]
    occ, vir = ops[:no], ops[no:]
    ref = np.zeros(1 << len(spins))
    ref[(1 << no)-1] = 1.
    # Two retained particles give a nonzero same-spin wedge for EA.
    space = le.pno_space(c, spin, sector=sector, cutoff=1., min_rank=2 if sector == 'EA' else 1)
    if fixed:
        c.t1, c.t2 = [tuple(.8*x for x in z) for z in (c.t1, c.t2)]
        c.e_corr = c.energy(c.t1, c.t2)
        c.converged = c.converged_lambda = False
        c.l1 = c.l2 = None
        reference = le.BackTransformed(c, space.occupied, {}, np.eye(a, dtype=bool),
                                       'zero', c.e_tot, c.e_tot)
    else:
        reference = c
    p = (ri if fitted else le).Problem(reference, sector)
    eom = getattr(eom_uccsd, 'EOM'+sector)(c)
    roots = p.solve(space, 2, method='dense', dyson='fixed_t' if fixed else True)
    h = _hamiltonian(c._scf, coeff, spins, ops)
    t = _cluster((c.t1, c.t2), spins, occ, vir)
    lam = _cluster((c.l1, c.l2), spins, occ, vir)
    ket = _exp_action(t, ref, no)
    bra = _exp_action(-t.T, ref + lam @ ref, no)
    assert space.size < space.sector_size < space.full_size
    def apply_eom(v):
        return np.column_stack([_state(sector, eom, spins, x, v, occ, vir)
                                for x in space.expand(np.eye(space.size))])

    model = apply_eom(ref)
    eye = np.eye(space.size)
    assert_allclose(model.T @ model, eye, atol=1e-13)
    hbar = _exp_action(-t, h @ _exp_action(t, model, no), no)
    sigma = _exp_action(-t, h @ ket, no)
    exact = model.T @ (hbar-apply_eom(sigma))
    excited = [i for i in range(len(ref)) if i.bit_count() == no
               and 1 <= (i >> no).bit_count() <= 2]
    eq = _exp_action(t.T, h.T @ bra, no) - (ref @ sigma)*(ref+lam @ ref)
    assert_allclose(eq[excited], 0., atol=1e-9, rtol=0)
    assert_allclose(p.matrix(space), exact, atol=2e-9, rtol=0)
    assert_allclose(p.action(space, eye, left=True), exact, atol=2e-9, rtol=0)
    assert roots.full_residual.max() > 1e-5
    assert_allclose(roots.dyson.spin_residue[:, 1-s], 0., atol=1e-15)
    field = [op if sector == 'IP' else op.T for op, t in zip(ops, spins) if t == s]
    c0 = _exp_action(-t.T, model, no).T @ np.column_stack([op @ ket for op in field])
    g0 = _exp_action(t, model, no).T @ np.column_stack([op @ bra for op in field])
    assert_allclose(roots.dyson.charged_mo[s], space.compress(roots.left) @ c0,
                    atol=1e-12, rtol=0)
    assert_allclose(roots.dyson.ground_mo[s], space.compress(roots.right) @ g0,
                    atol=1e-12, rtol=0)


@pytest.mark.parametrize('sector', ['IP', 'EA'])
def test_joint_limit_and_empty_blocks(h5, sector):
    c = h5
    p = le.Problem(c, sector)
    canonical = getattr(eom_uccsd, 'EOM'+sector)(c)
    h = canonical.make_imds()
    full = np.stack([canonical.matvec(v, h) for v in np.eye(canonical.vector_size())]).T
    both, roots = [], []
    for spin in ('alpha', 'beta'):
        f = le.pno_space(c, spin, sector=sector, cutoff=0.)
        assert f.size == f.sector_size
        mat = f.expand(np.eye(f.size))
        both.append(mat)
        assert_allclose(p.matrix(f), mat @ full @ mat.T, atol=1e-12, rtol=0)
        seed = le.pno_space(c, spin, sector=sector, cutoff=1., min_rank=0)
        assert not seed.ranks.any()
        history = p.refine(seed, 2, target=1e-7, add=2)
        assert history.converged and len(history.steps) >= 2
        got = p.solve(f, 2, method='davidson')
        assert_allclose(got.energies, history.steps[-1].energies, atol=1e-8, rtol=0)
        roots.append(got)
    joint = np.vstack(both)
    assert_allclose(joint @ joint.T, np.eye(len(full)), atol=1e-12)
    assert_allclose(both[0] @ full @ both[1].T, 0., atol=1e-13)
    with pytest.raises(ValueError, match='fixed sector'):
        le.track(*roots)
    with pytest.raises(ValueError, match='spin'):
        le.full_space(c, 'unknown')


@pytest.mark.parametrize('spin', ['alpha', 'beta'])
def test_attachment_frame_rotations(h5, spin):
    """Check the wedge metric, unlike-spin order and retained-frame gauge."""
    s = int(spin == 'beta')
    rng = np.random.default_rng(123)

    def rotate(n):
        return np.linalg.qr(rng.normal(size=(n, n)))[0]

    full = le.full_space(h5, spin, sector='EA')
    u = tuple(map(rotate, full.nocc))
    frames = tuple(tuple(rotate(len(x))[:, :2] for x in frame) for frame in full.blocks)
    rotated = tuple(tuple(q @ rotate(2) for q in frame) for frame in frames)
    a = le.AttachmentSpace(spin, u, full.nvir, frames)
    b = le.AttachmentSpace(spin, u, full.nvir, rotated)
    assert a.size == full.nvir[s] + full.nocc[s] + 4*full.nocc[1-s]
    assert a.size < full.size
    eye = np.eye(a.size)
    x, y = a.expand(eye), b.expand(eye)
    assert_allclose(x @ x.T, eye, atol=2e-15)
    assert_allclose(a.compress(x), eye, atol=2e-15)
    assert_allclose(x.T @ x, y.T @ y, atol=2e-15)
    problem = le.Problem(h5, 'EA', eris=h5.ao2mo())
    canonical = eom_uccsd.EOMEA(h5)
    h = canonical.make_imds()
    j = np.stack([canonical.matvec(v, h) for v in x])
    assert_allclose(problem.matrix(a), x @ j.T, atol=1e-12, rtol=0)
    assert_allclose(problem.action(a, eye, left=True), x @ j.T, atol=1e-12, rtol=0)
    trans = y @ x.T
    assert_allclose(problem.matrix(b), trans @ problem.matrix(a) @ trans.T, atol=1e-12)
    new = a.enlarge(rng.normal(size=(2, full.full_size)), add=1)
    assert new.size == full.size
    assert_allclose(new.expand(new.compress(x)), x, atol=2e-15)


def test_attachment_shape_and_sector_checks(h5):
    a = le.full_space(h5, 'alpha', sector='EA')
    with pytest.raises(ValueError, match='domain per active'):
        le.AttachmentSpace(a.spin, a.occupied, a.nvir, a.blocks[:-1])
    with pytest.raises(ValueError, match='two unlike-spin'):
        le.AttachmentSpace(a.spin, a.occupied, a.nvir, a.blocks[:-1]+(a.blocks[0],))
    with pytest.raises(ValueError, match='nvir'):
        le.AttachmentSpace(a.spin, a.occupied, (0, 2), a.blocks)
    with pytest.raises(ValueError, match='pair_cutoff'):
        le.pno_space(h5, 'alpha', sector='EA', pair_cutoff=1e-7)
    with pytest.raises(ValueError, match='sector'):
        le.Problem(h5).solve(a)
    # A one-virtual spin has no same-spin 2p1h configuration.
    s = le.AttachmentSpace('alpha', (np.eye(1), np.eye(1)), (1, 2),
                           ((np.eye(1),), (np.eye(1), np.eye(2))))
    assert s.size == s.sector_size == 3
    assert_allclose(s.compress(s.expand(np.eye(3))), np.eye(3))


def _reference(mf, **options):
    s = CPUUDLPNO(mf, reference='qro', auxbasis=AUX, triples=None,
                  E_CONVERGENCE=1e-11, R_CONVERGENCE=1e-10, **options)
    s.kernel()
    return s


@pytest.mark.parametrize('sector', ['IP', 'EA'])
def test_qro_limit(sector):
    mf = _mf(NH2, '6-31g')
    s = _reference(mf, T_CUT_DO=0., T_CUT_MKN=0., T_CUT_DO_IJ=0., T_CUT_DO_UV=0.,
                   T_CUT_DO_PRE=0., T_CUT_PAIRS=0., T_CUT_PAIRS_MP2=0.,
                   T_CUT_PNO=0., T_CUT_PNO_MP2=0., F_CUT=0.,
                   T_CUT_CLMO=0., T_CUT_CPAO=0.)
    ref = le.back_transform(s)
    c = dfuccsd.DFUCCSD(ref.cc._scf, frozen=1)
    c.with_df.auxbasis = AUX
    c.run(conv_tol=1e-12, conv_tol_normt=1e-10, max_cycle=120)
    assert c.converged
    assert_allclose(ref.e_reference, c.e_tot, atol=1e-8, rtol=0)
    for x, y in zip(ref.cc.t1 + ref.cc.t2, c.t1 + c.t2):
        assert_allclose(x, y, atol=5e-8, rtol=0)
    exact, p = le.Problem(c, sector), le.Problem(ref, sector)
    for spin in ('alpha', 'beta'):
        target = exact.solve(le.full_space(c, spin, sector=sector), 2, dyson=True)
        model = p.solve(ref.local_space(spin, sector=sector), 2, dyson='fixed_t')
        assert model.space.size == model.space.sector_size
        assert_allclose(target.energies, model.energies, atol=1e-7, rtol=0)
        if sector == 'EA':
            # Dense eigenvalues of the 336/405 dimensional spin blocks.
            # Diagonal-only guesses could miss the lowest pole on both
            # sides, even if the canonical and reconstructed roots agreed.
            low = {'alpha': [.20159767, .28680208], 'beta': [.05052276, .21106152]}
            assert_allclose(target.energies, low[spin], atol=2.e-7, rtol=0)
            one = p.solve(model.space, 1, method='davidson')
            assert_allclose(one.energies, low[spin][:1], atol=2.e-7, rtol=0)
        assert_allclose(target.dyson.residue, model.dyson.residue, atol=1e-7, rtol=0)
        assert_allclose(model.dyson.charged_mo[0][:, 0], 0.)
        assert_allclose(model.dyson.ground_mo[1][:, 0], 0.)
        assert model.full_residual.max() < 1e-8


def test_qro_strong_pair_screen():
    s = _reference(_mf(NH2, 'sto-3g'), T_CUT_PAIRS=.03)
    ref = le.back_transform(s)
    zero = le.back_transform(s, missing='zero')
    assert not ref.strong.all()
    assert abs(ref.e_reference-zero.e_reference) > 1e-6
    for spin in ('alpha', 'beta'):
        space = ref.local_space(spin)
        assert space.size < space.sector_size
        assert np.any(space.ranks == 0)
        roots = le.kernel(ref, space, 2, dyson='fixed_t')
        assert roots.full_residual.max() > 1e-4
        assert np.all(np.isfinite(roots.dyson.residue))
