"""Small regression tests for targeting, degeneracies and DFUCCSD's EOM API."""
import os
from unittest.mock import patch

import cupy as cp
import numpy as np
from numpy.testing import assert_allclose, assert_raises
from pyscf import df, gto, scf
from pyscf.cc import dfuccsd as cpu_cc
from pyscf.cc import eom_uccsd as cpu_eom
from pyscf.lib import logger

from electrolites import dfueom, eom_gpu
from electrolites.dfuccsd import DFUCCSD


def check_davidson():
    # Two pairs with the same real part. Retaining only real columns
    # would produce two duplicate directions in place of four.
    w, c = eom_gpu._ritz_real(np.kron(np.eye(2), [[1, 1e-12], [-1e-12, 1]]), 4)
    assert_allclose(w, 1.)
    assert np.linalg.matrix_rank(c) == 4
    assert_raises(RuntimeError, eom_gpu._ritz_real, [[0., 1.], [-1., 0.]], 1)
    diag = cp.array([1., 2., 2., 2., 5.])
    tied = dfueom._complete_ties(cp.eye(5)[[0, 3]], diag, 2)
    assert_allclose(cp.asnumpy(tied.T @ tied), np.diag([1., 1., 1., 1., 0.]))
    for host in (False, True):
        with patch.dict(os.environ, {'EOM_DAVIDSON_HOST': '1' if host else ''}):
            # Start on a stationary, non-lowest root.
            conv, e, _ = eom_gpu._davidson_nosym(
                lambda v: v*diag, cp.eye(5)[4:5], diag, 1, 1e-12, 1e-9,
                30, 4, logger.new_logger(None, 0), target=True)
            assert conv.all()
            assert_allclose(e, 5.)
            # Interior root, forced restarts. The last column has the largest
            # overlap with the last eigenvector but a component on every root.
            h = cp.diag(cp.arange(1., 7.))
            h += cp.diag(cp.full(5, .18), 1) + cp.diag(cp.full(5, .16), -1)
            conv, e, x = eom_gpu._davidson_nosym(
                lambda v: v @ h.T, cp.eye(6)[-1:], h.diagonal(), 1, 1e-12,
                1e-9, 100, 3, logger.new_logger(None, 0), target=True)
            assert conv.all()
            assert_allclose(e, np.linalg.eigvals(cp.asnumpy(h)).max(), atol=1e-10, rtol=0)
            assert float(cp.linalg.norm(cp.asarray(x) @ h.T - e[0]*cp.asarray(x))) < 1e-9
    print('ok  ties, real Ritz pairs, targeting and restarts in device and pinned memory')


def check_api():
    mol = gto.M(atom='N 0 0 0; H .03 .8 .62; H 0 -.82 .59', basis='sto-3g',
                spin=1, verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1e-12)
    cc = DFUCCSD(mf.to_gpu(), frozen=1)
    assert_raises(ValueError, cc.EOMIP)
    cc.conv_tol, cc.conv_tol_normt, cc.max_cycle = 1e-12, 1e-10, 120
    cc.kernel()
    assert mf.converged and cc.converged
    ref = cpu_cc.UCCSD(mf, frozen=1, mo_coeff=cc.mo_coeff, mo_occ=cc.mo_occ)
    ref.with_df = df.DF(mol, auxbasis=df.make_auxbasis(mol, mp2fit=True))
    ref.t1, ref.t2, ref.e_corr = cc.t1, cc.t2, cc.e_corr
    ref.conv_tol = 1e-12
    ip = cpu_eom.EOMIP(ref)
    ip.max_cycle = 120
    e, vectors = ip.kernel(3)
    assert np.all(ip.converged)
    for host in (False, True):
        with patch.dict(os.environ, {'EOM_DAVIDSON_HOST': '1' if host else ''}):
            eg, v = cc.ipccsd(guess=[vectors[-1]*7.], eris=cc.ao2mo())
            assert np.isscalar(eg) and v.ndim == 1
            assert_allclose(eg, e[-1], atol=1e-8, rtol=0)
            assert abs(eg - e[0]) > 1e-3
            assert_allclose(cc.ipccsd(2, guess=vectors[1:])[0],
                            e[1:], atol=1e-8, rtol=0)
    assert_allclose(cc.ipccsd(2, koopmans=True)[0], ip.kernel(2, koopmans=True)[0],
                    atol=1e-8, rtol=0)
    assert np.all(ip.converged)
    for attr in ('EOMIP', 'EOMEA', 'EOMEESpinKeep', 'EOMEESpinFlip'):
        obj = getattr(cc, attr)()
        x = np.random.default_rng(1).normal(size=obj.vector_size())
        r1, r2 = obj.vector_to_amplitudes(x)
        assert_allclose(cp.asnumpy(obj.amplitudes_to_vector(r1, r2)), x)
        assert_raises(NotImplementedError, obj.kernel, eris=object())
        if attr in ('EOMIP', 'EOMEA', 'EOMEESpinKeep'):
            h = obj.make_imds()
            mv, diag = obj.gen_matvec(h, left=True)
            y = np.random.default_rng(2).normal(size=len(diag))
            assert_allclose(mv([x])[0], obj.l_matvec(x, h), atol=1e-12)
            assert_allclose(mv([x])[0] @ y, x @ obj.matvec(y, h), atol=1e-11)
            er, vr = obj.kernel(2, imds=h)
            assert np.all(obj.converged)
            el, vl = obj.kernel(2, left=True, guess=vr, imds=h)
            assert np.all(obj.converged)
            assert_allclose(el, er, rtol=0, atol=1e-8)
            for energy, vleft in zip(el, vl):
                assert np.linalg.norm(obj.l_matvec(vleft, h) - energy*vleft) < 2e-6
            solve = {'EOMIP': cc.ipccsd, 'EOMEA': cc.eaccsd,
                     'EOMEESpinKeep': cc.eomee_ccsd}[attr]
            with patch.dict(os.environ, {'EOM_DAVIDSON_HOST': '1'}):
                wl, xl = solve(left=True, guess=[vr[-1]])
            assert np.isscalar(wl) and xl.ndim == 1
            assert_allclose(wl, er[-1], atol=1e-8, rtol=0)
            assert np.linalg.norm(obj.l_matvec(xl, h) - wl*xl) < 2e-6
            obj.conv_tol_residual = np.nan
            assert_raises(ValueError, obj.kernel, left=True)
        else:
            assert_raises(NotImplementedError, obj.gen_matvec, left=True)
            assert_raises(NotImplementedError, obj.kernel, left=True)
    e1 = cc.eomee_ccsd()[0]
    e2 = cc.eomsf_ccsd()[0]
    em, vm = cc.eeccsd()
    assert_allclose(em, min(e1, e2), rtol=0, atol=1e-8)
    assert vm.ndim == 1
    assert_raises(ValueError, cc.eeccsd, 0)
    assert_raises(ValueError, cc.ipccsd, 2, guess=[vectors[0]]*2)
    assert_raises(ValueError, cc.ipccsd, 1, guess=[vectors[0]*0])
    assert_raises(ValueError, cc.ipccsd, 1, guess=[np.zeros(3)])
    assert_raises(NotImplementedError, cc.eaccsd, eris=object())
    assert_raises(NotImplementedError, cc.eeccsd, guess=[vm])
    print('ok  packed vectors, Koopmans, higher roots, both spin blocks and refusals')


if __name__ == '__main__':
    check_davidson()
    check_api()
    print('all passed')
