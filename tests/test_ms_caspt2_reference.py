"""XMS-family child energies, effective matrices and rotated Fock projections."""

from io import StringIO

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import fci, mcscf, scf

from benchmarks import qd_nevpt_bloch as native
from electrolites.mrpt2_multistate import MSCASPT2


class _Legacy(MSCASPT2):
    """Repeat the old child bookkeeping to check the top-level spectrum."""

    def _single(self, cls, *args, **kwargs):
        kwargs.pop('reference_energy', None)
        return super()._single(cls, *args, **kwargs)


@pytest.fixture(scope='module', params=['casci', 'sa-casscf'])
def reference(request):
    mc = native.reference('h4', native.archived('h4'))
    if request.param == 'casci':
        return mc
    opt = mcscf.CASSCF(mc._scf.run(conv_tol=1.e-13), 2, 2)
    opt.fcisolver = fci.direct_spin0.FCISolver(mc.mol)
    opt = opt.state_average_([.6, .4])
    opt.conv_tol, opt.conv_tol_grad = 1.e-12, 1.e-7
    opt.kernel(mc.mo_coeff)
    assert opt.converged
    return opt


def _check_columns(m):
    mc = m.mc
    h, ecore = mc.get_h1eff()
    g = mc.get_h2eff()
    for j, p in enumerate(m.pts):
        ci = sum(c*a for c, a in zip(mc.ci, m.u_xms[:, j]))
        e = ecore+fci.direct_spin1.energy(h, g, ci, mc.ncas, mc.nelecas)
        assert np.ndim(p.e_ref) == np.ndim(p.e_tot) == 0
        assert_allclose(p.e_ref, e, atol=1.e-10, rtol=0.)
        assert_allclose(p.e_tot, p.e_ref+p.e_corr, atol=1.e-13, rtol=0.)
        assert_allclose(p.e_tot, m.e_single[j], atol=1.e-13, rtol=0.)


@pytest.mark.parametrize('options', [dict(xms=True), dict(zeta=5.), dict(zeta=np.inf)])
def test_child_energy(reference, options):
    controls = dict(backend='cpu', shift=.2, **options)
    m = MSCASPT2(reference, **controls)
    m.verbose, m.stdout = 4, StringIO()
    m.kernel()
    old = _Legacy(reference, **controls)
    old.kernel()
    assert old.converged and m.converged
    _check_columns(m)
    for name in ('heff_raw', 'heff', 'e_tot', 'e_single'):
        assert_allclose(getattr(m, name), getattr(old, name), atol=1.e-13, rtol=0.)
    assert all(np.ndim(p.e_ref) != 0 or abs(p.e_ref-m.pts[i].e_ref) > 1.e-5
               for i, p in enumerate(old.pts))


def _gpu():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def _projected_fock(mc, fit, aux):
    """Independent AO J/K and all pairs of original CAS reference roots."""
    mf = scf.RHF(mc.mol)
    if fit:
        mf = mf.density_fit(auxbasis=aux)
    c, n, ne = mc.ncore, mc.ncas, mc.nelecas
    x, a = mc.mo_coeff[:, :c], mc.mo_coeff[:, c:c+n]
    d = sum(fci.direct_spin1.make_rdm1(v, n, ne) for v in mc.ci)/len(mc.ci)
    j, k = mf.get_jk(mc.mol, 2*x @ x.T+a @ d @ a.T)
    f = a.T @ (mf.get_hcore()+j-.5*k) @ a
    return np.array([[np.vdot(f, fci.direct_spin1.trans_rdm1(v, w, n, ne))
                      for w in mc.ci] for v in mc.ci])


def _check_ri(backend, fitted, override, aux, options):
    mc = native.reference('beh2', native.archived('beh2'), fitted)
    model = MSCASPT2(mc, backend=backend, shift=.2, density_fit=override, auxbasis=aux, **options)
    model.kernel()
    assert model.converged
    f = _projected_fock(mc, fitted if override is None else override, aux or 'weigend')
    u = model.u_xms
    target = np.diag(np.linalg.eigvalsh(f))
    assert_allclose(u.T @ f @ u, target, atol=2.e-10, rtol=0.)
    if override is not None or aux:
        other = _projected_fock(mc, fitted, 'weigend')
        old = np.linalg.eigh(other)[1]
        assert np.max(abs(old.T @ f @ old-target)) > 1.e-7


@pytest.mark.parametrize('options', [dict(xms=True), dict(zeta=5.), dict(zeta=np.inf)])
@pytest.mark.parametrize('fitted, override, aux', [
    (False, True, 'weigend'), (True, False, None), (True, None, 'def2-universal-jkfit'),
    (False, None, None), (True, None, None),
])
def test_rotated_fock(fitted, override, aux, options):
    _check_ri('cpu', fitted, override, aux, options)


@pytest.mark.skipif(not _gpu(), reason='requires CUDA')
@pytest.mark.parametrize('fitted, override, aux', [
    (False, True, 'weigend'), (True, False, None), (True, None, 'def2-universal-jkfit'),
])
def test_gpu_rotated_fock(fitted, override, aux):
    _check_ri('gpu', fitted, override, aux, dict(xms=True))
