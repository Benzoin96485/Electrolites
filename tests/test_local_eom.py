"""CPU gates for the local RHF IP/EA Jacobian, Dyson orbitals and PNO bridge."""
from copy import copy
from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import ao2mo, cc, gto, scf
from pyscf.cc import dfccsd, eom_rccsd

from electrolites import local_eom as le
from electrolites.dlpno.reference_cpu import CPUDLPNO
from test_ueom_dyson import _cluster, _destroy, _exp_action, _hamiltonian, _state


WATER = 'O 0 0 0; H 0 -.757 .587; H 0 .757 .587'


@pytest.mark.parametrize('transpose', [False, True])
def test_davidson_disconnected_sector(transpose):
    # A symmetry-isolated double has the lowest diagonal. The lower
    # mixed single/double state cannot be reached from that double.
    a = np.array([[.4, 0., -.55], [0., .2, 0.], [-.5, 0., .8]])
    if transpose:
        a = a.T
    e, v = le._davidson(lambda x: np.asarray(x)@a.T, None, a.diagonal(),
                        1, 1.e-8, 40, 10, 1000, nsingles=1)
    assert_allclose(e, np.linalg.eigvals(a).min(), atol=1.e-12)
    assert_allclose(a@v[0], e[0]*v[0], atol=1.e-12)


def _mf(atom, basis='sto-3g'):
    mol = gto.M(atom=atom, basis=basis, verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-13)
    assert mf.converged
    return mf


@pytest.fixture(scope='module')
def h4():
    mf = _mf('H 0 0 0; H .1 0 .76; H 0 .2 2.0; H .2 .1 2.75')
    c = cc.CCSD(mf).run(conv_tol=1e-13, conv_tol_normt=1e-11, max_cycle=100)
    assert c.converged
    return c


@pytest.fixture(scope='module')
def water():
    mf = _mf(WATER, '6-31g')
    c = dfccsd.DFCCSD(mf, frozen=1)
    c.with_df.auxbasis = 'def2-svp-ri'
    c.run(conv_tol=1e-12, conv_tol_normt=1e-10)
    assert c.converged
    return c


def _rotation(theta):
    a, b = np.cos(theta), np.sin(theta)
    return np.array([[a, -b], [b, a]])


@pytest.mark.parametrize('sector', ['IP', 'EA'])
@pytest.mark.parametrize('fixed', [False, True])
def test_fock_space(h4, sector, fixed):
    # Build fermion creation and annihilation operators on every determinant.
    # The physical Gram matrix enters explicitly in this independent solve.
    c = copy(h4)
    if fixed:
        # Deliberately nonstationary T, independent of the PNO builder.
        c.t1, c.t2 = .7*c.t1, .8*c.t2
        c.e_corr = c.energy(c.t1, c.t2)
        c.converged = c.converged_lambda = False
        c.l1 = c.l2 = None
        mask = np.ones((c.nocc,)*2, dtype=bool)
        reference = le.BackTransformed(c, np.eye(c.nocc), (np.eye(2),)*4, mask,
                                       mask, 'zero', c.e_tot, c.e_tot)
    else:
        reference = c
    p = le.Problem(reference, sector)
    a, b = _rotation(.55), _rotation(-.9)[:, :1]
    blocks = (b, a, a[:, ::-1], b) if sector == 'IP' else (a, b)
    space = le.LocalSpace(sector, _rotation(.32), blocks)
    roots = p.solve(space, 2, method='dense', dyson='fixed_t' if fixed else True)
    assert space.size < space.full_size
    assert roots.full_residual.max() > 1e-4
    spins = np.tile((0, 1), c.nmo)
    operations = [_destroy(i, len(spins)) for i in range(len(spins))]
    no = 2*c.nocc
    occ, vir = operations[:no], operations[no:]
    ref = np.zeros(1 << len(spins))
    ref[(1 << no)-1] = 1.
    h = _hamiltonian(c._scf, np.repeat(c.mo_coeff, 2, axis=1), spins, operations)
    t = _cluster((c.t1, c.t2), spins, occ, vir)
    lam = _cluster((c.l1, c.l2), spins, occ, vir)
    ket = _exp_action(t, ref, no)
    bra = _exp_action(-t.T, ref + lam @ ref, no)
    def apply_eom(v):
        return np.column_stack([_state(sector, p.eom, spins, x, v, occ, vir)
                                for x in space.expand(np.eye(space.size))])

    model = apply_eom(ref)
    dual = np.linalg.solve(model.T @ model, model.T)
    m = _exp_action(-t, h @ _exp_action(t, model, no), no)
    # The connected action subtracts R Hbar |0>, including the nonzero
    # ground-state singles residual when T is fixed.
    sigma = _exp_action(-t, h @ ket, no)
    exact = dual @ (m-apply_eom(sigma))
    if fixed:
        assert np.linalg.norm(dual @ (apply_eom(sigma)-(ref @ sigma)*model)) > 1e-4
    # Test the full-space Lambda bra on all singly and doubly excited
    # determinants, including when the right T equations are unsatisfied.
    excited = [i for i in range(len(ref)) if i.bit_count() == no
               and 1 <= (i >> no).bit_count() <= 2]
    eq = _exp_action(t.T, h.T @ bra, no) - (ref @ sigma)*(ref+lam @ ref)
    assert_allclose(eq[excited], 0., atol=1e-9, rtol=0)
    assert_allclose(p.matrix(space), exact, atol=1e-9, rtol=0)
    assert_allclose(p.action(space, np.eye(space.size), left=True), exact, atol=1e-9, rtol=0)

    # Exact pair factors for this tiny basis isolate the local RI algebra
    # from the usual density-fitting error. Reuse the determinant result.
    from electrolites import local_eom_ri as ri
    eri = ao2mo.restore(4, c.mol.intor('int2e'), c.mol.nao)
    fit = dfccsd.DFCCSD(c._scf)
    fit.with_df._cderi = np.ascontiguousarray(np.linalg.cholesky(eri).T)
    fit.t1, fit.t2, fit.converged = c.t1, c.t2, c.converged
    fit.e_hf, fit.e_corr = c.e_hf, c.e_corr
    native = ri.Problem(replace(reference, cc=fit) if fixed else fit, sector)
    assert_allclose(native.matrix(space), exact, atol=1e-9, rtol=0)
    assert_allclose(native.action(space, np.eye(space.size), left=True), exact,
                    atol=1e-9, rtol=0)

    field = operations[::2]
    if sector == 'EA':
        field = [op.T for op in field]
    c0 = dual @ _exp_action(-t, np.column_stack([op @ ket for op in field]), no)
    g0 = _exp_action(t, model, no).T @ np.column_stack([op @ bra for op in field])
    assert_allclose(roots.dyson.charged_mo, space.compress(roots.left) @ c0, atol=1e-12, rtol=0)
    assert_allclose(roots.dyson.ground_mo, space.compress(roots.right) @ g0, atol=1e-12, rtol=0)


@pytest.mark.parametrize('sector', ['IP', 'EA'])
def test_projector_and_spin_symmetry(water, sector):
    c = water
    p = le.Problem(c, sector)
    s = le.pno_space(c, sector, cutoff=1e-4)
    assert s.size < s.full_size
    basis = s.expand(np.eye(s.size))
    assert_allclose(basis @ basis.T, np.eye(s.size), atol=2e-13)
    rng = np.random.default_rng(264)
    z = rng.normal(size=(3, s.full_size))
    assert_allclose(s.compress(z), z @ basis.T, atol=2e-13)
    core = p.matrix(s)
    assert_allclose(p.action(s, np.eye(s.size), left=True), core, atol=2e-12)
    # Independent rotations within each block preserve the span, also
    # for the two orders of off-diagonal IP pairs.
    blocks = [q @ np.linalg.qr(rng.normal(size=(q.shape[1],)*2))[0] for q in s.blocks]
    rot = le.LocalSpace(sector, s.occupied, blocks)
    roots = p.solve(s, 2, method='dense', dyson=True)
    other = p.solve(rot, 2, method='davidson', dyson=True)
    assert_allclose(roots.energies, other.energies, atol=1e-8, rtol=0)
    assert_allclose(roots.dyson.residue, other.dyson.residue, atol=1e-8)
    assert_allclose(roots.dyson.charged_mo[:, 0], 0.)
    assert_allclose(roots.dyson.ground_mo[:, 0], 0.)
    d = roots.dyson
    assert_allclose(d.residue, np.diag(d.charged_ao @ c._scf.get_ovlp() @ d.ground_ao.T),
                    atol=2e-12)
    match = le.track(roots, other)
    assert match.accepted.all()
    assert_allclose(match.scores, 1., atol=1e-9)
    reordered = replace(other, energies=other.energies[::-1], right=-other.right[::-1],
                        left=-other.left[::-1])
    assert le.track(roots, reordered).order.tolist() == [1, 0]
    tied = replace(other, energies=np.ones(2))
    assert not le.track(roots, tied).accepted.any()
    with pytest.raises(ValueError, match='basis'):
        le.track(roots, replace(other, active_mo=-other.active_mo))


@pytest.mark.parametrize('sector', ['IP', 'EA'])
def test_zero_cutoff_and_refinement(water, sector):
    c = water
    p = le.Problem(c, sector)
    canonical = getattr(eom_rccsd, 'EOM' + sector)(c)
    canonical.conv_tol = 1e-13
    e, _ = canonical.kernel(nroots=2)
    assert np.all(canonical.converged)
    q = le.pno_space(c, sector, cutoff=0.)
    assert q.size == q.full_size
    r = p.solve(q, 2, method='davidson')
    assert_allclose(r.left @ r.right.T, np.eye(2), atol=1e-8)
    assert_allclose(r.energies, e, atol=5e-8, rtol=0)
    assert r.full_residual.max() < 1e-8

    kw = dict(pair_cutoff=1.) if sector == 'IP' else {}
    s = le.pno_space(c, sector, cutoff=1., min_rank=0, **kw)
    assert s.size == (p.no if sector == 'IP' else p.nv)
    stopped = p.refine(s, 2, target=1e-7, max_steps=1)
    assert not stopped.converged
    h = p.refine(s, 2, target=1e-7, max_steps=8, add=2)
    assert h.converged
    assert len(h.matches) == len(h.steps)-1
    assert np.all(np.diff([step.space.size for step in h.steps]) > 0)
    assert_allclose(h.steps[-1].energies, r.energies, atol=1e-8, rtol=0)
    with pytest.raises(RuntimeError, match='Davidson'):
        p.solve(q, 2, max_cycle=1, method='davidson')


def _dlpno(c, **kw):
    mf = c._scf
    x = mf.mo_coeff[:, 1:5]
    s = CPUDLPNO(mf, c_lmo=x @ le.boys(mf.mol, x), triples=None, auxbasis='def2-svp-ri',
                 ORCA_COMPAT=True, E_CONVERGENCE=1e-11, R_CONVERGENCE=1e-10, **kw)
    s.kernel()
    return s


def test_back_transformed_limit(water):
    s = _dlpno(water, T_CUT_DO=0., T_CUT_MKN=0., T_CUT_DO_IJ=0., T_CUT_DO_UV=0.,
               T_CUT_DO_PRE=0., T_CUT_PAIRS=0., T_CUT_PNO=0., F_CUT=0.,
               T_CUT_CLMO=0., T_CUT_CPAO=0.)
    ref = le.back_transform(s)
    assert not ref.cc.converged
    assert_allclose(ref.e_reference, water.e_tot, atol=1e-8, rtol=0)
    assert_allclose(ref.cc.t1, water.t1, atol=5e-8, rtol=0)
    assert_allclose(ref.cc.t2, water.t2, atol=5e-8, rtol=0)
    for sector in ('IP', 'EA'):
        p = le.Problem(ref, sector)
        local = p.solve(ref.local_space(sector), 2, dyson='fixed_t')
        bt = p.solve(ref.full_space(sector), 2)
        canonical = le.kernel(water, le.full_space(water, sector), 2, dyson=True)
        assert_allclose(local.energies, bt.energies, atol=1e-8, rtol=0)
        assert_allclose(bt.total_energies, canonical.total_energies, atol=1e-7, rtol=0)
        assert_allclose(local.dyson.residue, canonical.dyson.residue, atol=1e-7, rtol=0)
        with pytest.raises(ValueError, match='Lambda'):
            p.solve(ref.full_space(sector), dyson=True)


def test_back_transformed_missing(water):
    s = _dlpno(water, T_CUT_PAIRS=.01, T_CUT_PNO=1e-5)
    mp = le.back_transform(s)
    zero = le.back_transform(s, missing='zero')
    assert not mp.strong.all() and mp.strong.diagonal().all()
    assert abs(mp.e_reference-mp.e_corrected) > 1e-6
    assert abs(mp.e_reference-zero.e_reference) > 1e-6
    assert (mp.local_space('IP').ranks[~mp.strong] == 0).all()
    u = mp.occupied

    def rotate(t):
        return np.einsum('ijab,iI,jJ->IJab', t, u, u)

    full = rotate(water.init_amps(water.ao2mo())[2])
    assert_allclose(rotate(mp.cc.t2)[~mp.strong], full[~mp.strong], atol=1e-10)
    assert_allclose(rotate(zero.cc.t2)[~mp.strong], 0., atol=1e-10)
    assert_allclose(rotate(mp.cc.t2)[mp.strong], rotate(zero.cc.t2)[mp.strong], atol=1e-10)


def test_bad_inputs(h4):
    eye = np.eye(2)
    with pytest.raises(ValueError, match='same virtual span'):
        le.LocalSpace('IP', eye, [eye, eye[:, :1], eye[:, 1:], eye])
    with pytest.raises(ValueError, match='orthonormal'):
        le.LocalSpace('EA', eye, [eye, 3*eye])
    with pytest.raises(ValueError, match='real'):
        le.LocalSpace('EA', eye, [eye*1j, eye])
    with pytest.raises(ValueError, match='nonnegative'):
        le.pno_space(h4, 'IP', cutoff=np.nan)
    with pytest.raises(ValueError, match='IP only'):
        le.pno_space(h4, 'EA', pair_cutoff=.1)
    p = le.Problem(h4, 'EA')
    with pytest.raises(ValueError, match='sector'):
        p.solve(le.full_space(h4, 'IP'))
    with pytest.raises(ValueError, match='nroots'):
        p.solve(le.full_space(h4, 'EA'), nroots=True)
    with pytest.raises(ValueError, match='root count'):
        p.solve(le.full_space(h4, 'EA'), nroots=1000)
    with pytest.raises(RuntimeError, match='converge'):
        le.Problem(cc.CCSD(h4._scf), 'IP')
