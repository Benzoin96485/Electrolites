"""GPU DF-UCCSD EE roots and properties against CPU and Fock-space checks."""
import os
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_raises
from pyscf import gto, scf
from pyscf.cc import eom_uccsd, uccsd

from electrolites import cvs
from electrolites.dfuccsd import DFUCCSD
from test_cvs_gpu import _reference, NH2
from test_ueom_properties import direct


def check(mc, matrix, nroots, core=None):
    p = None if core is None else cvs.space(mc, core, 'EE')
    idx = np.arange(len(matrix)) if p is None else p.indices
    a = matrix[np.ix_(idx, idx)]
    w = np.linalg.eigvals(a)
    target = np.sort(w.real[abs(w.imag) < 1e-9])[:nroots]
    props = mc.eomee_properties(nroots, core=core, with_density=True)
    e, r, lvec = (props[k] for k in ('e', 'right', 'left'))
    assert_allclose(e, target, atol=1e-8, rtol=0)
    assert_allclose(lvec @ r.T, np.eye(nroots), atol=1e-7)
    residual = []
    for m, rows in ((a, r), (a.T, lvec)):
        z = rows[:, idx]
        residual.extend(np.linalg.norm(z @ m.T - e[:, None]*z, axis=1))
        if p is not None:
            assert_allclose(rows, p.expand(z), atol=0)
    assert max(residual) < 1e-8

    # Independent Fock-space matrix elements. Neither gamma nor the EE
    # similarity transformation is used to build these two densities.
    t = uccsd.amplitudes_to_vector(mc.t1, mc.t2)
    lam = uccsd.amplitudes_to_vector(mc.l1, mc.l2)
    r0, forward, reverse = direct(mc.nmo, mc.nocc, t, lam, r, lvec)
    assert_allclose(props['r0'], r0, atol=1e-12)
    # A displaced origin also tests the trace and the frozen MO mapping.
    with mc.mol.with_common_orig((.1, -.3, 1.7)):
        dip = mc.mol.intor_symmetric('int1e_r', comp=3)
    mus = []
    errors = []
    for label, d in (('0k', forward), ('k0', reverse)):
        mu = np.zeros((nroots, 3))
        for s, mask in enumerate(mc.get_frozen_mask()):
            mo = mc.mo_coeff[s][:, mask]
            errors.append(abs(props['dm_'+label][s] - d[s]).max())
            assert_allclose(d[s].trace(axis1=1, axis2=2), 0., atol=1e-12)
            mu += np.einsum('xpq,kqp->kx', mo.T @ dip @ mo, d[s])
        assert_allclose(props['mu_'+label], mu, atol=1e-12, rtol=0)
        mus.append(mu)
    assert max(errors) < 1e-12
    f = (2./3) * e * np.einsum('kx,kx->k', *mus)
    assert_allclose(props['f'], f, atol=1e-12, rtol=0)
    print('EE', mc.reference, 'frozen', mc.frozen, 'core', core, 'roots', nroots,
          'residual', max(residual), 'density', max(errors), 'f', f, flush=True)
    return props


def run(method, atom, spin, frozen, direct_w):
    mol = gto.M(atom=atom, basis='sto-3g', spin=spin, verbose=0)
    mf = getattr(scf, method)(mol).run(conv_tol=1e-13)
    mc = DFUCCSD(mf.to_gpu(), frozen=frozen)
    mc.conv_tol, mc.conv_tol_normt, mc.max_cycle = 1e-12, 1e-10, 160
    assert_raises(RuntimeError, mc.eomee_properties)
    mc.kernel()
    assert mf.converged and mc.converged
    mc._lambda_direct = direct_w
    ref = _reference(mf, mc, True)
    obj = eom_uccsd.EOMEESpinKeep(ref)
    h = obj.make_imds(ref.ao2mo())
    eye = np.eye(obj.vector_size())
    a = np.column_stack([obj.matvec(x, h) for x in eye])
    mv, _ = mc.EOMEESpinKeep().gen_matvec(left=True)
    rng = np.random.default_rng(501)
    probes = rng.normal(size=(4, len(a)))
    assert_allclose(mv(probes), probes @ a, rtol=0, atol=1e-9)
    assert_allclose(mv([np.zeros(len(a))]), 0., atol=1e-14)
    assert_raises(ValueError, mc.eomee_properties, conv_tol=0.)
    assert_raises(ValueError, mc.eomee_properties, len(a)+1)
    assert_raises(ValueError, mc.eomee_properties, 0)
    if frozen:
        assert_raises(ValueError, mc.eomee_properties, core=0)
    # Reject stale triples Lambda amplitudes, even when convergence was set.
    mc.l1, mc.l2 = mc.t1, mc.t2
    mc.converged_lambda, mc._lambda_kind = True, 'ccsd_t'
    props = check(mc, a, 3)
    assert mc._lambda_kind == 'ccsd' and mc.converged_lambda
    if frozen is None:
        core_props = check(mc, a, 3, core=0)
        roots, spec = cvs.absorption(mc, 0, 3)
        assert roots.converged.all()
        assert_allclose(roots.energies, core_props['e'], atol=1e-9, rtol=0)
        assert_allclose(spec['f'], core_props['f'], atol=1e-8, rtol=0)
    else:
        with patch.dict(os.environ, {'EOM_DAVIDSON_HOST': '1'}):
            targeted = mc.eomee_properties(guess=[-2*props['right'][-1]])
        assert targeted['left'].shape == (1, len(a)) and 'dm_0k' not in targeted
        for key in ('e', 'f'):
            assert_allclose(targeted[key], props[key][-1:], atol=1e-8, rtol=0)


if __name__ == '__main__':
    run('UHF', NH2, 1, None, False)
    run('ROHF', NH2, 1, None, True)
    run('UHF', 'C 0 0 0; H .05 .95 .52; H 0 -.96 .50', 2, 1, True)
    print('all passed')
