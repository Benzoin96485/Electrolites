"""Check both Dyson directions against second-quantized field operators."""
from dataclasses import replace
import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf.cc import eom_uccsd

from electrolites import local_eom, local_uee_pair as ee
from electrolites import local_ueom as le, local_ueom_pair as pair, local_ueom_pair_dyson as dy
from test_local_uee_pair import _truncate, h5, model
from test_local_ueom_pair import refs, solver, source
from test_ueom_dyson import _exp_action, _state

__all__ = ['h5', 'model', 'refs', 'source', 'solver']


def _space(full):
    rng = np.random.default_rng(2189)

    def q(x):
        return np.linalg.qr(rng.normal(size=(len(x),)*2))[0][:, :2]

    if full.sector == 'IP':
        return replace(full, blocks=tuple(q(x) for x in full.blocks))
    return replace(full, blocks=tuple(tuple(q(x) for x in frame) for frame in full.blocks))


@pytest.mark.parametrize('limit', [False, True])
def test_fields(model, limit):
    m = model
    space = m.full if limit else _truncate(m.full)
    x = m.full.project(space, np.eye(space.size))
    exact = np.linalg.solve(x @ m.k.T @ x.T, -x @ m.b)
    bra = dy.solve_lambda(m.ref, space, mode='projected', tol=1e-11)
    no = sum(m.cc.nocc)
    left = _exp_action(-m.t.T, m.phi+m.basis @ x.T @ exact, no)
    occ, vir = m.ops[:no], m.ops[no:]
    for sector in ('IP', 'EA'):
        p = pair.Problem(m.ref, sector, mode='projected')
        op = getattr(eom_uccsd, 'EOM'+sector)(m.cc)
        for s, spin in enumerate(('alpha', 'beta')):
            full = m.ref.full_space(spin, sector=sector)
            channel = full if limit else _space(full)
            field = [op if sector == 'IP' else op.T
                     for op, t in zip(m.ops, m.spins) if t == s]
            basis = np.column_stack([_state(sector, op, m.spins, z, m.phi, occ, vir)
                                     for z in channel.expand(np.eye(channel.size))])
            c0 = _exp_action(-m.t.T, basis, no).T @ np.column_stack([f @ m.ket for f in field])
            g0 = _exp_action(m.t, basis, no).T @ np.column_stack([f @ left for f in field])
            roots = p.solve_local(channel, 2, method='dense')
            d = dy.orbitals(bra, roots, batch=1)
            assert d.right is roots.right and d.left is roots.left
            assert_allclose(d.charged_mo[s], roots.left @ c0, atol=2e-12, rtol=0)
            assert_allclose(d.ground_mo[s], roots.right @ g0, atol=2e-12, rtol=0)
            assert_allclose(d.spin_residue[:, 1-s], 0., atol=0., rtol=0)
            assert_allclose(d.charged_mo[1-s], 0., atol=0., rtol=0)
            assert_allclose(d.ground_mo[1-s], 0., atol=0., rtol=0)
            expanded = p.solve(channel, 2, method='dense', dyson=bra)
            assert_allclose(expanded.dyson.residue, d.residue, atol=2e-13, rtol=0)
            assert_allclose(expanded.dyson.pole_strength, d.pole_strength, atol=2e-13, rtol=0)


def test_full_bra_and_frozen_core(refs):
    bt, ref = refs
    space = ee.Space.from_reference(ref, full=True)
    bra = dy.solve_lambda(ref, space, mode='projected', tol=1e-10)
    bt.cc.conv_tol_normt = 1e-11
    local_eom._lambda(bt.cc, False)
    for sector in ('IP', 'EA'):
        control = le.Problem(bt, sector)
        p = pair.Problem(ref, sector, mode='projected')
        for s, spin in enumerate(('alpha', 'beta')):
            channel = ref.local_space(spin, sector=sector)
            roots = p.solve_local(channel, 2, method='dense')
            got = dy.orbitals(bra, roots)
            # Supply identical charged rows to the independent full-tensor
            # code so even weak amplitudes have exactly the same phase.
            target = control._properties(roots.energies, channel.expand(roots.right),
                                         channel.expand(roots.left))
            for name in ('charged_mo', 'ground_mo', 'charged_ao', 'ground_ao'):
                a, b = getattr(got, name), getattr(target, name)
                assert_allclose(a[s], b[s], atol=1e-10, rtol=0)
            assert_allclose(got.residue, target.residue, atol=1e-10, rtol=0)
            assert_allclose(got.pole_strength, target.pole_strength, atol=1e-10, rtol=0)
            assert_allclose(got.charged_mo[s][:, 0], 0., atol=0.)
            assert_allclose(got.ground_mo[s][:, 0], 0., atol=0.)
    assert_allclose(space.expand(bra.lam), bt.cc.amplitudes_to_vector(bt.cc.l1, bt.cc.l2),
                    atol=1e-10, rtol=0)


def test_reduced_only(model, monkeypatch):
    """Restrict all trial and state coordinates except individual active panels."""
    from electrolites import _local_ueom_pno, _local_ueom_ri_factors
    m = model
    sp = _truncate(m.full)
    ref = m.ref

    def forbidden(*args, **kw):
        raise AssertionError('unexpected global T2 or EOM vector expansion')

    for owner, names in (
        (_local_ueom_pno, ['back_transform', '_ov_eris', '_rotate']),
        (_local_ueom_ri_factors, ['project', '_oovv', '_rotate']),
        (type(ref.cc), ['ao2mo', 'init_amps', 'solve_lambda']),
        (ee.Space, ['expand', 'compress']), (le.SpinSpace, ['expand', 'compress']),
        (le.AttachmentSpace, ['expand', 'compress']), (le.Problem, ['matrix']),
    ):
        for name in names:
            monkeypatch.setattr(owner, name, forbidden)
    bra = dy.solve_lambda(ref, sp, mode='projected', tol=1e-10)
    for sector in ('IP', 'EA'):
        p = pair.Problem(ref, sector, mode='projected')
        for spin in ('alpha', 'beta'):
            channel = _space(ref.full_space(spin, sector=sector))
            roots = p.solve_local(channel, 2, method='davidson', check_full=True)
            data = dy.orbitals(bra, roots)
            assert np.isfinite(data.residue).all()
            with pytest.raises(ValueError, match='same pair reference'):
                dy.orbitals(bra, replace(roots, e_reference=0.))
            with pytest.raises(ValueError, match='Lambda'):
                p.solve(channel, dyson=replace(bra, reference=replace(ref)))
    assert ref.cc.t2 is None and ref.cc.l2 is None
