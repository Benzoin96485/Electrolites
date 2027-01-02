"""Signed state-specific-contraction transitions after MS-CASPT2 mixing."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import fci, gto, mcscf, scf

from benchmarks import qd_nevpt_bloch as native
from benchmarks.ms_caspt2_transitions import check
from benchmarks.qd_nevpt_transitions import ORDERS
from electrolites.mrpt2_multistate import MSCASPT2
from electrolites.ms_caspt2_density import state_densities


def _gpu():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def _reference():
    return native.reference('h4', native.archived('h4'))


@pytest.mark.parametrize('name, model, options, fitted', [
    ('h4', 'ms', {}, False),
    ('h4', 'xms', dict(ipea=.25, imag_shift=.12, shift=.2), False),
    ('beh2', 'xdw', dict(ipea=.25, ipea_density='fock', shift=.2), True),
    ('beh2', 'rms', dict(shift=.1, imag_shift=.12), True),
    ('beh2', 'ms-k', dict(shift=.2), False),
    ('water-fc', 'ms-k', dict(shift=.2), True),
    ('water-fc', 'xms', dict(ipea=.25, ipea_density='fock', shift=.2, coupled=False), False),
    ('ch2-small-fc', 'xdw', dict(shift=.2), False),
    ('water-fc', 'rms', dict(shift=.2), True),
])
def test_all_electron_control(name, model, options, fitted):
    pt, results, errors = check(name, model, options, fitted=fitted)
    assert errors.max() < 1.e-9, errors
    assert results['reference'].gram is None
    for order, d in results.items():
        assert_allclose(d.dm1_ao, d.dm1_ao.transpose(1, 0, 3, 2), atol=1.e-10, rtol=0.)
        assert_allclose(d.dm1.trace(axis1=2, axis2=3), np.eye(len(pt.pts))*pt.mol.nelectron,
                        atol=1.e-10, rtol=0.)
        assert_allclose(d.dipole([-.3, 2., .5]), d.dipole(), atol=1.e-10, rtol=0.)
        if order != 'reference':
            assert_allclose(d.gram, results['full'].gram, atol=1.e-11, rtol=0.)
    assert np.max(abs(results['full'].dm1-results['expanded'].dm1)) > 1.e-7


def _reference_dm(mc, roots, u):
    n, ne, c = mc.ncas, mc.nelecas, mc.ncore
    mo = mc.mo_coeff
    inactive, active = mo[:, :c], mo[:, c:c+n]
    cis = [sum(mc.ci[k]*x for k, x in zip(roots, column)) for column in u.T]
    dm = np.array([[active @ fci.direct_spin1.trans_rdm1(a, b, n, ne) @ active.T
                    for b in cis] for a in cis])
    dm[np.diag_indices(len(cis))] += 2*inactive @ inactive.T
    return dm


@pytest.mark.parametrize('open_shell', [False, True])
def test_reference_rotation_once(open_shell):
    mc = _reference()
    if open_shell:
        mol = gto.M(atom='H 0 0 0; H 0 .2 1.1; H .3 .7 1.9; H .1 .5 2.9', charge=1,
                    spin=1, basis='sto-3g', verbose=0)
        mf = scf.ROHF(mol).run(conv_tol=1.e-12)
        mc = mcscf.CASCI(mf, 3, (2, 1))
        mc.fcisolver.nroots = 2
        mc.canonicalization = False
        mc.kernel()
    roots = [1, 0]
    opts = dict(backend='cpu', states=roots, shift=.2)
    a = MSCASPT2(mc, xms=True, **opts)
    b = MSCASPT2(mc, zeta=0., **opts)
    for p in (a, b):
        p.kernel()
        assert p.converged
    ref = a.state_densities()
    assert_allclose(ref.dm1_ao, _reference_dm(mc, roots, a.u_xms @ a.si),
                    atol=1.e-10, rtol=0.)
    assert np.max(abs(ref.dm1_ao-_reference_dm(mc, roots, a.si))) > 1.e-3
    for order in ORDERS:
        d, e = a.state_densities(order), b.state_densities(order)
        gauge = np.sign(np.einsum('ij,ij->j', a.si, b.si))
        assert_allclose(d.dm1_ao, e.dm1_ao*np.outer(gauge, gauge)[:, :, None, None],
                        atol=1.e-9, rtol=0.)


@pytest.mark.parametrize('h0', ['fock', 'koopmans'])
def test_primal_normalization_and_reuse(h0):
    ms = MSCASPT2(_reference(), backend='cpu', states=[0], h0=h0, shift=.2,
                  imag_shift=.1, conv_tol=1.e-7, h_class='store')
    ms.kernel()
    p, = ms.pts
    expected = p.transition(p)
    old = [x.copy() for x in p.amplitudes]
    d = ms.state_densities('full')
    assert_allclose(d.dm1_ao[0, 0], expected.make_rdm1(True), atol=1.e-11)
    assert_allclose(d.dipole()[0, 0], expected.dipole(), atol=1.e-11)
    assert p.conv_tol == 1.e-7
    for x, y in zip(p.amplitudes, old):
        np.testing.assert_array_equal(x, y)
    p.shift = .5
    with pytest.raises(ValueError, match='settings'):
        ms.state_densities('full')


def test_solver_boundaries():
    with pytest.raises(TypeError, match='MSCASPT2'):
        state_densities(None)
    m = MSCASPT2(_reference(), xms=True, h_class='blocks', h_block_size=1, backend='cpu')
    with pytest.raises(ValueError, match='solve'):
        m.state_densities()
    m.kernel()
    assert np.isfinite(m.state_densities().dm1).all()
    with pytest.raises(MemoryError, match='max_memory'):
        m.state_densities(max_memory=1.e-9)
    for order in ORDERS[1:]:
        with pytest.raises(ValueError, match='store'):
            m.state_densities(order)
    m.xms = False
    with pytest.raises(ValueError, match='model'):
        m.state_densities()
    m.msmr = True
    with pytest.raises(NotImplementedError, match='MS-MR'):
        m.state_densities()


@pytest.mark.skipif(not _gpu(), reason='requires CUDA')
@pytest.mark.parametrize('name, model, options, fitted', [
    ('h4', 'ms', {}, False),
    ('h4', 'xms', dict(shift=.2, imag_shift=.12), True),
    ('ch2-small-fc', 'xdw', dict(shift=.2), False),
    ('beh2', 'rms', dict(shift=.2, ipea=.25, ipea_density='fock'), True),
    ('water-fc', 'ms-k', dict(shift=.2), True),
])
def test_gpu(name, model, options, fitted):
    _, _, errors = check(name, model, options, fitted=fitted, backend='gpu')
    assert errors.max() < 1.e-9, errors
