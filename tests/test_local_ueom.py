"""Spin-sector local IP checks on an odd-electron determinant and NH2."""
from copy import copy
import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import cc, gto, scf
from pyscf.cc import dfuccsd, eom_uccsd

from electrolites import local_ueom as le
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
def test_explicit_spin_sector(h5, spin, fixed):
    c = copy(h5)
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
    space = le.pno_space(c, spin, cutoff=1., min_rank=1)
    if fixed:
        c.t1, c.t2 = [tuple(.8*x for x in z) for z in (c.t1, c.t2)]
        c.e_corr = c.energy(c.t1, c.t2)
        c.converged = c.converged_lambda = False
        c.l1 = c.l2 = None
        reference = le.BackTransformed(c, space.occupied, {}, np.eye(a, dtype=bool),
                                       'zero', c.e_tot, c.e_tot)
    else:
        reference = c
    p = le.Problem(reference)
    roots = p.solve(space, 2, method='dense', dyson='fixed_t' if fixed else True)
    h = _hamiltonian(c._scf, coeff, spins, ops)
    t = _cluster((c.t1, c.t2), spins, occ, vir)
    lam = _cluster((c.l1, c.l2), spins, occ, vir)
    ket = _exp_action(t, ref, no)
    bra = _exp_action(-t.T, ref + lam @ ref, no)
    assert space.size < space.sector_size < space.full_size
    def apply_eom(v):
        return np.column_stack([_state('IP', p.eom, spins, x, v, occ, vir)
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
    field = [op for op, t in zip(ops, spins) if t == s]
    c0 = _exp_action(-t.T, model, no).T @ np.column_stack([op @ ket for op in field])
    g0 = _exp_action(t, model, no).T @ np.column_stack([op @ bra for op in field])
    assert_allclose(roots.dyson.charged_mo[s], space.compress(roots.left) @ c0,
                    atol=1e-12, rtol=0)
    assert_allclose(roots.dyson.ground_mo[s], space.compress(roots.right) @ g0,
                    atol=1e-12, rtol=0)


def test_joint_limit_and_empty_blocks(h5):
    c = h5
    p = le.Problem(c)
    canonical = eom_uccsd.EOMIP(c)
    h = canonical.make_imds()
    full = np.stack([canonical.matvec(v, h) for v in np.eye(canonical.vector_size())]).T
    both, roots = [], []
    for spin in ('alpha', 'beta'):
        f = le.pno_space(c, spin, cutoff=0.)
        assert f.size == f.sector_size
        mat = f.expand(np.eye(f.size))
        both.append(mat)
        assert_allclose(p.matrix(f), mat @ full @ mat.T, atol=1e-12, rtol=0)
        seed = le.pno_space(c, spin, pair_cutoff=1., cutoff=1., min_rank=0)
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


def _reference(mf, **options):
    s = CPUUDLPNO(mf, reference='qro', auxbasis=AUX, triples=None,
                  E_CONVERGENCE=1e-11, R_CONVERGENCE=1e-10, **options)
    s.kernel()
    return s


def test_qro_limit():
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
    exact, p = le.Problem(c), le.Problem(ref)
    for spin in ('alpha', 'beta'):
        target = exact.solve(le.full_space(c, spin), 2, dyson=True)
        model = p.solve(ref.local_space(spin), 2, dyson='fixed_t')
        assert model.space.size == model.space.sector_size
        assert_allclose(target.energies, model.energies, atol=1e-7, rtol=0)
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
