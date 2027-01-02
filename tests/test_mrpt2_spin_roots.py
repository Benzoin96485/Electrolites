"""Mixed-solver root sectors through single-state PT2, densities and transitions."""

from copy import copy

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import fci, gto, mcscf, scf

from benchmarks.caspt2k_state_average import CASES, _ensemble
from benchmarks.mrpt2_transitions import MODELS, check
from electrolites.caspt2_gpu import CASPT2
from electrolites.caspt2k import CASPT2K
from electrolites.fic_nevpt2_gpu import FICNEVPT2
from electrolites.mrpt2_multistate import MSCASPT2, QDNEVPT2
from electrolites.nevpt2_density import density


def _gpu():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def _opposite():
    mol = gto.M(atom='H 0 0 0; H 0 .2 1.1; H .3 .7 1.9; H .1 .5 2.9',
                charge=1, spin=1, basis='sto-3g', verbose=0)
    mf = scf.ROHF(mol).run(conv_tol=1.e-13)
    up, down = [fci.direct_spin1.FCISolver(mol) for _ in range(2)]
    up.spin, down.spin = 1, -1
    up.conv_tol = down.conv_tol = 1.e-14
    mc = mcscf.addons.state_average_mix_(mcscf.CASCI(mf, 3, (2, 1)),
                                         [up, down], [.6, .4])
    mc.canonicalization = False
    mc.kernel(mf.mo_coeff)
    assert mf.converged and np.all(mc.converged)
    return mc

def _solve(mc, cls, root=0, *, backend='cpu', ci=None, stored=True):
    pt = cls(mc, root=root)
    pt.backend, pt.conv_tol = backend, 1.e-11
    pt.h_class = 'store' if stored else 'blocks'
    pt.kernel(ci=ci)
    assert pt.converged
    return pt


@pytest.mark.parametrize('cls', [CASPT2, CASPT2K, FICNEVPT2])
def test_spin_reversal(cls):
    # The two sectors have identical CI dimensions. A shape check alone
    # cannot prevent reinterpretation of a beta-majority vector.
    mc = _opposite()
    assert mc.ci[0].shape == mc.ci[1].shape == (3, 3)
    p, q = [_solve(mc, cls, i) for i in range(2)]
    assert p.nelecas == (2, 1) and q.nelecas == (1, 2)
    assert abs(p.e_tot-q.e_tot) < 1.e-10
    assert abs(p.e_tot-mc.e_tot) > 1.e-5
    tr = p.transition(q)
    assert (tr.bra_ms, tr.ket_ms) == (.5, -.5)
    assert abs(abs(np.trace(tr.spin_blocks()[0, 1]))-1.) < 1.e-9
    assert_allclose(tr.make_rdm1(), 0., atol=1.e-12)
    if cls is FICNEVPT2:
        assert abs(p.e_tot_sc-q.e_tot_sc) < 1.e-10
        for kind in ('fic', 'sc'):
            d, e = density(p, kind), density(q, kind)
            assert_allclose(e.dm1s_ao, d.dm1s_ao[::-1], atol=1.e-10, rtol=0.)
            assert_allclose(np.trace(e.dm1s, axis1=1, axis2=2), [1, 2], atol=1.e-10, rtol=0.)
            flip = p.transition(q, kind=kind).spin_blocks()
            assert abs(abs(np.trace(flip[0, 1]))-1.) < 1.e-9
    mc.ci = np.stack(mc.ci)
    stacked = _solve(mc, cls, 1)
    assert abs(stacked.e_tot-p.e_tot) < 1.e-10
    replaced = _solve(mc, cls, 1, ci=-mc.ci[1])
    assert abs(q.transition(replaced).overlap+1.) < 1.e-10


def _mixed(reverse=False):
    mol = gto.M(atom='Be 0 0 0; H 0 .1 1.3; H .05 0 -1.4', basis='sto-3g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-13)
    singlet, triplet = fci.direct_spin0.FCISolver(mol), fci.direct_spin1.FCISolver(mol)
    singlet.nroots, singlet.spin, triplet.spin = 2, 0, 2
    singlet.conv_tol = triplet.conv_tol = 1.e-14
    solvers = [triplet, singlet] if reverse else [singlet, triplet]
    mc = mcscf.addons.state_average_mix_(mcscf.CASCI(mf, 2, 2), solvers, [.5, .3, .2])
    mc.canonicalization = False
    mc.kernel(mf.mo_coeff)
    assert mf.converged and np.all(mc.converged)
    return mc


@pytest.mark.parametrize('reverse', [False, True])
def test_block_order_and_energies(reverse):
    mc = _mixed(reverse)
    t = 0 if reverse else 2
    for i in range(3):
        pt = _solve(mc, FICNEVPT2, np.int64(i))
        assert pt.nelecas == ((2, 0) if i == t else (1, 1))
        assert pt.e_ref == mc.e_states[i]
        assert abs(pt.e_ref-mc.e_tot) > 1.e-5
        replaced = _solve(mc, FICNEVPT2, i, ci=mc.ci[i])
        assert abs(replaced.e_tot-pt.e_tot) < 1.e-10
        assert abs(replaced.e_tot_sc-pt.e_tot_sc) < 1.e-10
        assert abs(replaced.e_ref-mc.e_states[i]) < 1.e-12


@pytest.mark.parametrize('cls, fitted', [(CASPT2, False), (FICNEVPT2, True)])
def test_optimized_mixed_casscf(cls, fitted):
    system = CASES['h4-mix']
    mol = gto.M(atom=system.atom, basis='sto-3g', verbose=0)
    mf = scf.RHF(mol)
    if fitted:
        mf = mf.density_fit(auxbasis='weigend')
    mf.run(conv_tol=1.e-13)
    mc = _ensemble(mf, system)
    mc.kernel(mf.mo_coeff)
    assert mc.converged
    direct = mcscf.CASCI(mf, 2, (2, 0))
    direct.canonicalization = False
    direct.kernel(mc.mo_coeff)
    assert direct.converged
    a, b = _solve(mc, cls, 1, stored=False), _solve(direct, cls)
    assert a.nelecas == (2, 0)
    assert abs(a.e_ref-direct.e_tot) < 1.e-10
    assert abs(a.e_tot-b.e_tot) < 1.e-10
    for key in a.e_class:
        assert abs(a.e_class[key]-b.e_class[key]) < 1.e-10
    if cls is FICNEVPT2:
        assert abs(a.e_tot_sc-b.e_tot_sc) < 1.e-10


@pytest.mark.parametrize('cls', [MSCASPT2, QDNEVPT2])
def test_multistate_sector_guard(cls):
    mc = _mixed()
    with pytest.raises(ValueError, match='common alpha/beta'):
        cls(mc, backend='cpu').kernel()
    with pytest.raises(ValueError, match='common alpha/beta'):
        cls(_opposite(), backend='cpu', spin_project=False).kernel()
    direct = mcscf.CASCI(mc._scf, 2, (1, 1))
    direct.fcisolver = fci.direct_spin0.FCISolver(mc.mol)
    direct.fcisolver.nroots = 2
    direct.fcisolver.conv_tol = 1.e-14
    direct.canonicalization = False
    direct.kernel(mc.mo_coeff)
    for options in ([{}, dict(xms=True)] if cls is MSCASPT2 else [{}, dict(contraction='fic')]):
        a, b = [cls(r, states=[1, 0], backend='cpu', **options) for r in (mc, direct)]
        a.kernel()
        b.kernel()
        assert_allclose(a.e_tot, b.e_tot, atol=1.e-9, rtol=0.)
        assert_allclose(abs(a.heff), abs(b.heff), atol=1.e-9, rtol=0.)


def _triplets():
    mol = gto.M(atom='O 0 0 0; H 0 .77 .59; H .13 -.74 .6', basis='sto-3g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-13)
    singlet, triplet = fci.direct_spin0.FCISolver(mol), fci.direct_spin1.FCISolver(mol)
    triplet.nroots, singlet.spin, triplet.spin = 2, 0, 2
    singlet.conv_tol = triplet.conv_tol = 1.e-14
    mc = mcscf.addons.state_average_mix_(mcscf.CASCI(mf, 3, 4), [singlet, triplet], [.5, .3, .2])
    direct = mcscf.CASCI(mf, 3, (3, 1))
    direct.fcisolver.nroots = 2
    direct.fcisolver.conv_tol = 1.e-14
    for r in (mc, direct):
        r.canonicalization = False
        r.kernel(mf.mo_coeff)
        assert np.all(r.converged)
    assert_allclose(mc.e_states[1:], direct.e_tot, atol=1.e-11, rtol=0.)
    return mc, direct


def _subset(cls, options, backend):
    mc, direct = _triplets()
    a, b = [cls(r, states=ids, nfrozen=1, backend=backend, **options)
            for r, ids in ((mc, [2, 1]), (direct, [1, 0]))]
    a.kernel()
    b.kernel()
    assert a.converged and b.converged
    assert a.nelecas == (3, 1) and mc.nelecas == (2, 2)
    assert all(p.nelecas == a.nelecas for p in a.pts)
    assert_allclose(a.e_tot, b.e_tot, atol=1.e-9, rtol=0.)
    assert_allclose(abs(a.heff), abs(b.heff), atol=1.e-9, rtol=0.)
    if cls is QDNEVPT2:
        assert_allclose(abs(a.b), abs(b.b), atol=1.e-9, rtol=0.)


@pytest.mark.parametrize('cls, options', [
    (QDNEVPT2, dict(contraction='fic')), (QDNEVPT2, dict(contraction='sc')),
    (MSCASPT2, dict(shift=.14)), (MSCASPT2, dict(h0='koopmans')),
    (MSCASPT2, dict(xms=True)), (MSCASPT2, dict(zeta=50.)),
])
def test_triplet_subset(cls, options):
    _subset(cls, options, 'cpu')


@pytest.mark.skipif(not _gpu(), reason='requires CuPy device')
@pytest.mark.parametrize('cls, options', [
    (QDNEVPT2, dict(contraction='sc')), (MSCASPT2, dict(xms=True, msmr=True)),
])
def test_gpu_subset(cls, options):
    _subset(cls, options, 'gpu')


def test_inconsistent_inputs():
    mc = _mixed()
    for root in (True, -1, 3, 1.2):
        with pytest.raises(ValueError, match='root'):
            _solve(mc, FICNEVPT2, root)
    with pytest.raises(ValueError, match='full CAS'):
        _solve(mc, FICNEVPT2, 2, ci=mc.ci[0])
    pt = _solve(mc, FICNEVPT2, 2)
    moved = copy(pt)
    moved.root = 0
    with pytest.raises(ValueError, match='current settings'):
        density(moved)
    mc.fcisolver.fcisolvers[1].spin = 1
    with pytest.raises(ValueError, match='inconsistent spin'):
        _solve(mc, CASPT2, 2)
    mc.fcisolver.fcisolvers[1].spin = 2
    mc.fcisolver.fcisolvers[1].nroots = 2
    with pytest.raises(ValueError, match='block sizes'):
        _solve(mc, FICNEVPT2, 2)


def _matrices(name, fitted, model, backend):
    options = MODELS[name][1] if model == 'caspt2' else {}
    roots, _, so, z, errors = check(name, fitted, model, options, backend, probe=True, mixed=True)
    assert np.max(errors) < 1.e-9, errors
    a, b, t = roots
    assert a.mc is b.mc is t.mc
    assert t.nelecas == (a.nelecas[0]+1, a.nelecas[1]-1)
    kind = 'sc' if model == 'sc' else 'fic'
    tr = t.transition(a, kind=kind)
    assert abs(tr.one_body(1j*z, ao_repr=True, spin=True)-so.soc[1, 0]) < 1.e-11
    assert abs(so.soc[1, 0]) > 1.e-7
    if model != 'caspt2':
        for order in ('first', 'full'):
            d = density(t, kind, order)
            assert_allclose(np.trace(d.dm1s, axis1=1, axis2=2),
                            np.array(t.nelecas)+a.mc.ncore, atol=1.e-9, rtol=0.)
        assert_allclose(d.dm1_ao, t.transition(t, kind=kind).make_rdm1(True), atol=1.e-9, rtol=0.)


@pytest.mark.parametrize('name, fitted, model', [
    ('beh2', False, 'caspt2'), ('water', True, 'fic'), ('lih', False, 'sc'),
])
def test_mixed_moments(name, fitted, model):
    _matrices(name, fitted, model, 'cpu')


@pytest.mark.skipif(not _gpu(), reason='requires CuPy device')
@pytest.mark.parametrize('name, fitted, model', [
    ('water', True, 'caspt2'), ('beh2', False, 'fic'), ('beh2', True, 'sc'),
])
def test_gpu(name, fitted, model):
    _matrices(name, fitted, model, 'gpu')
