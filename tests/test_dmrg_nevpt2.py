"""Hamiltonian-action tests independent of the MPS library."""
from dataclasses import replace
from importlib.util import find_spec
import json
from math import comb

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import fci

from electrolites import caspt2_gpu as cas
from electrolites import dmrg_nevpt2 as dn


@pytest.mark.parametrize('n, ne', [(3, (2, 1)), (4, (2, 2)), (4, (3, 2)), (4, (3, 3))])
def test_nonstationary_strings(n, ne):
    # No eigenstate identities are available for these vectors. More than
    # four active electrons also exercise the genuine five-body part.
    rng = np.random.default_rng(5314)
    c = rng.normal(size=tuple(comb(n, k) for k in ne))
    c /= np.linalg.norm(c)
    h = rng.normal(size=(n, n))
    h += h.T
    b = rng.normal(size=(2*n, n, n))
    b += b.transpose(0, 2, 1)
    g = np.einsum('xpq,xrs->pqrs', b, b)/n
    direct = fci.direct_spin1
    op = direct.absorb_h1e(h, g, n, ne, .5)
    hc = direct.contract_2e(op, c, n, ne)
    e = np.vdot(c, hc)
    r = hc-e*c
    target, _ = cas.host_dyall_strings(c, h, g, n, ne)
    action = cas.host_transition_strings(c+r, c, n, ne)['E', 'E', 'E']
    dm1, *high = direct.make_rdm1234(c, n, ne, reorder=False)
    d = dm1.T, *high
    left = dn._left_products(h, g, d)
    assert_allclose(left[-1], np.vdot(r, r), atol=1.e-10, rtol=1.e-12)
    assert_allclose(left[1], e, atol=2.e-12)
    result = dn._strings(g, d, left, action)
    assert target.keys() == result.keys()
    for key in target:
        assert_allclose(result[key], target[key], atol=2.e-11, rtol=0., err_msg=str(key))
    key = ('E', 'H', 'E', 'E')
    assert np.max(abs(dn._strings(g, d, left, d[2])[key] - target[key])) > .1


def test_archive_and_energy_sums():
    from benchmarks import dmrg_nevpt2 as cases
    from electrolites.caspt2_gpu import ORCA_NAMES

    rows = json.loads(cases.DATA.read_text())['cases']
    assert set(rows) == cases.SYSTEMS.keys()
    for name, v in rows.items():
        assert v['input'] == cases.deck(name)
        for solver in cases.SOLVERS:
            for method in cases.METHODS:
                x = v['rows'][solver][method]
                assert x['input'] == cases.deck(name, solver, method)
                assert x['classes'].keys() == ORCA_NAMES.keys()
                assert abs(x['total']-x['reference']-sum(x['classes'].values())) < 1.e-11
                if name == 'h6':
                    assert all(abs(q) > 1.e-4 for q in x['classes'].values())


requires_block2 = pytest.mark.skipif(find_spec('pyblock2') is None,
                                     reason='optional block2 package not installed')


def _roots(n=2, *, df=False, average=False):
    from benchmarks.dmrg_orca import geometry
    from pyscf import gto, mcscf, scf

    mol = gto.M(atom=geometry(n+2), basis='6-31g', spin=n%2, verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-12)
    make = mcscf.CASSCF if average else mcscf.CASCI
    full, mps = (make(mf, n, n) for _ in range(2))
    if df:
        full, mps = (x.density_fit(auxbasis='def2-universal-jkfit') for x in (full, mps))
    if not mol.spin:
        full.fcisolver = fci.direct_spin0.FCISolver(mol)
    full.fcisolver.conv_tol = 1.e-14
    mps.fcisolver = dn.dmrg.DMRGCI(mol, bond_dim=32, max_memory=512, davidson_tol=1.e-18)
    for mc in (full, mps):
        mc.canonicalization = False
        mc.fcisolver.nroots = 2
        if average:
            mc.state_average_([.6, .4])
            mc.conv_tol_grad = 2.e-6
        mc.kernel()
        assert mc.converged
    return full, mps


@pytest.mark.parametrize('mode', ['sc', 'fic'])
@requires_block2
@pytest.mark.parametrize("backend", ["cpu", "gpu"])
def test_odd_qd_with_fitting(mode, backend):
    if backend == "gpu":
        cp = pytest.importorskip('cupy')
        if cp.cuda.runtime.getDeviceCount() == 0:
            pytest.skip('no CUDA device')
    full, mps = _roots(3, df=True)
    opts = dict(contraction=mode, h_class='blocks', h_block_size=1, states=[1, 0])
    ref = dn.QDNEVPT2(full, backend='cpu', canonical_active=False, **opts)
    val = dn.DMRGQDNEVPT2(mps, backend=backend, **opts)
    ref.kernel()
    val.kernel()
    assert val.converged and abs(val.b[1, 0]) > 1.e-6
    assert_allclose(val.e_tot, ref.e_tot, atol=5.e-10, rtol=0.)
    assert_allclose(abs(val.b), abs(ref.b), atol=5.e-10, rtol=0.)
    for pt, ci in zip(val.pts, ref.pts):
        assert pt.action_check.projection_error < 1.e-9
        assert pt._subs.h is not None
        for field in ('e_class', 'e_class_sc'):
            for k, v in getattr(ci, field).items():
                assert_allclose(getattr(pt, field)[k], v, atol=5.e-10, rtol=0.)


@requires_block2
def test_order_and_phase():
    _, mc = _roots()
    a = dn.DMRGQDNEVPT2(mc)
    a.kernel()
    mc.ci = [mc.ci[0], replace(mc.ci[1], phase=-1)]
    b = dn.DMRGQDNEVPT2(mc, states=[1, 0])
    b.kernel()
    phase = np.array([-1., 1.])
    assert abs(a.b[0, 1]) > 1.e-5
    assert_allclose(b.b, a.b[::-1, ::-1]*np.outer(phase, phase), atol=2.e-11, rtol=0.)
    assert_allclose(a.e_tot, b.e_tot, atol=2.e-11, rtol=0.)
    assert a.pts[1].transition_strings(mc.ci[1])[()] == -1.
    assert b.pts[0].transition_strings(mc.ci[0])[()] == 0.
    mc.ci = [mc.ci[0], mc.ci[0]]
    with pytest.raises(ValueError, match='distinct'):
        dn.DMRGQDNEVPT2(mc).kernel()


@requires_block2
def test_state_average():
    full, mc = _roots(average=True)
    a = dn.DMRGQDNEVPT2(mc)
    b = dn.QDNEVPT2(full, backend='cpu', canonical_active=False)
    a.kernel()
    b.kernel()
    assert_allclose(a.e_tot, b.e_tot, atol=2.e-8, rtol=0.)
    assert_allclose([p.e_ref for p in a.pts], mc.e_states, atol=1.e-12, rtol=0.)
    assert not np.isclose(a.pts[0].e_ref, mc.e_tot)
    assert_allclose(abs(a.b), abs(b.b), atol=1.e-8, rtol=0.)


@requires_block2
def test_guards():
    full, mc = _roots()
    with pytest.raises(TypeError, match='DMRGCI'):
        dn.DMRGNEVPT2(full).kernel()
    for option, value in [('canonical_active', True), ('spin_project', True), ('root', 2),
                          ('action_bond_dim', 1), ('action_tol', np.nan), ('density_fit', True)]:
        p = dn.DMRGNEVPT2(mc)
        setattr(p, option, value)
        with pytest.raises(ValueError):
            p.kernel()
        assert not p.converged
    with pytest.raises(ValueError, match='together'):
        dn.DMRGNEVPT2(mc).kernel(mo_coeff=mc.mo_coeff)
    original = mc.mo_coeff.copy()
    sl = slice(mc.ncore, mc.ncore+mc.ncas)
    theta = 1.e-6
    c, s = np.cos(theta), np.sin(theta)
    mc.mo_coeff[:, sl] = original[:, sl] @ [[c, -s], [s, c]]
    with pytest.raises(ValueError, match='active orbitals'):
        dn.DMRGNEVPT2(mc).kernel()
    mc.mo_coeff = original
    mc.e_tot[0] += .01
    with pytest.raises(ValueError, match='disagree'):
        dn.DMRGNEVPT2(mc).kernel()
    mc.ci[0] = replace(mc.ci[0], converged=False)
    with pytest.raises(ValueError, match='converge'):
        dn.DMRGNEVPT2(mc).kernel()


@pytest.mark.parametrize('name', ['h4', 'h5', 'h6'])
@requires_block2
def test_external(name):
    from benchmarks import dmrg_nevpt2 as cases

    data = json.loads(cases.DATA.read_text())['cases'][name]
    v = cases.report(cases.run(name), data)
    assert abs(v['scf_delta']) < 1.e-9
    for m in ('FIC', 'SC'):
        for solver, bound in [('csf', 2.e-9), ('tight', 1.e-8), ('block', 2.e-7)]:
            diff = v[m]['delta'][solver]
            assert abs(diff['reference']) < 2.e-9 and abs(diff['total']) < bound
            assert max(abs(x) for x in diff['classes'].values()) < bound


@requires_block2
def test_truncated_state_action():
    from benchmarks.dmrg_orca import geometry
    from pyscf import ao2mo, gto, mcscf, scf

    mol = gto.M(atom=geometry(4), basis='sto-3g', verbose=0)
    mc = mcscf.CASCI(scf.RHF(mol).run(conv_tol=1.e-12), 4, 4)
    h, g = mc.get_h1eff()[0], ao2mo.restore(1, mc.get_h2eff(), 4)
    solver = dn.dmrg.DMRGCI(mol, bond_dim=3, max_memory=512, strict=False)
    _, state = solver.kernel(h, g, 4, mc.nelecas)
    d1, *high = solver.make_rdm1234(state, 4, mc.nelecas, reorder=False)
    d = d1.T, *high
    left = dn._left_products(h, g, d)
    assert left[-1] > 1.e-5
    args = solver, state, h, g, d, left
    with pytest.raises(ArithmeticError, match='action_bond_dim'):
        dn._fit(*args, 3, 1.e-7)
    action, diag = dn._fit(*args, 64, 1.e-7)
    assert abs(diag.fit_error_squared) < diag.roundoff
    assert diag.projection_error < 1.e-10
    assert np.max(abs(action-d[2])) > 1.e-3

