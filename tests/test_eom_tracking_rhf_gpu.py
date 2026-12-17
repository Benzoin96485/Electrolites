"""Ordered RHF valence and CVS transition densities in determinant space."""
import cupy as cp
import numpy as np
from numpy.testing import assert_allclose, assert_raises
from pyscf import gto, scf
from pyscf.cc import ccsd, uccsd

from electrolites import cvs, eom_gpu
from electrolites.dfccsd import DFCCSD
from electrolites.eom_tracking import EETracker
from test_ueom_properties import direct


def check(mc, p):
    def vector(t1, t2):
        return uccsd.amplitudes_to_vector(*uccsd.amplitudes_from_rccsd(
            cp.asnumpy(t1), cp.asnumpy(t2)))

    def convert(v):
        return vector(*ccsd.vector_to_amplitudes(v, mc.nmo, mc.nocc))

    t, lam = vector(mc.t1, mc.t2), vector(mc.l1, mc.l2)
    r = np.stack([convert(v) for v in p['right']])
    left = np.stack([convert(v) for v in p['left']])
    assert_allclose(left @ r.T, np.eye(len(r)), atol=1e-6, rtol=0.)
    r0, g, h = direct((mc.nmo,)*2, (mc.nocc,)*2, t, lam, r, left)
    assert_allclose(r0, p['r0'], atol=1e-12, rtol=0.)
    for k, d in (('dm_0k', g), ('dm_k0', h)):
        err = abs(np.array(d)-np.array(p[k])).max()
        print('ordered RHF', k, 'roots', len(r), 'max error', err)
        assert err < 1e-11
    old = eom_gpu.transition_properties(mc, p['e'], p['right'], p['left'])
    for k in ('mu_k0', 'mu_0k', 'f'):
        assert_allclose(old[k], p[k], atol=1e-11, rtol=0.)


def run():
    trackers = [EETracker(), EETracker()]
    for z in (0., .025):
        atom = f'Li 0 0 0; H 0 .06 {1.58+z}'
        mol = gto.M(atom=atom, basis='sto-3g', verbose=0)
        mf = scf.RHF(mol).run(conv_tol=1e-13)
        assert mf.converged
        mc = DFCCSD(mf.to_gpu())
        assert_raises(RuntimeError, eom_gpu.eomee_singlet_properties, mc, with_density=True)
        mc.conv_tol, mc.conv_tol_normt, mc.max_cycle = 1e-12, 1e-10, 160
        mc.kernel()
        assert mc.converged
        for n in (0, 10000):
            assert_raises(ValueError, eom_gpu.eomee_singlet_properties, mc, n, with_density=True)
        for i, solve in enumerate((eom_gpu.eomee_singlet_properties, cvs.absorption)):
            args = {} if i == 0 else {'core': 0}
            _, p = solve(mc, nroots=1, with_density=True, **args)
            check(mc, p)
            choice = trackers[i].update(mc, p)
            assert choice.accepted and choice.index == 0
            if z:
                print('RHF CVS' if i else 'RHF valence', choice.scores)
                assert choice.scores[0] > .95
    # A small nonsymmetric case with multiple paired singlets.
    mol = gto.M(atom='H 0 0 0; H .02 .1 .74; H 0 1.6 0; H .12 1.7 .82',
                basis='sto-3g', verbose=0)
    mc = DFCCSD(scf.RHF(mol).run(conv_tol=1e-13).to_gpu())
    mc.conv_tol, mc.conv_tol_normt, mc.max_cycle = 1e-12, 1e-10, 160
    mc.kernel()
    _, p = eom_gpu.eomee_singlet_properties(mc, nroots=3, with_density=True)
    check(mc, p)
    assert_allclose(p['e'], p['e_left'], atol=1e-7, rtol=0.)


if __name__ == '__main__':
    run()
    print('all passed')
