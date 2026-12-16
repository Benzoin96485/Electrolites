"""GPU regression for IP/EA left vectors and two-sided Dyson orbitals.

Run python -m benchmarks.ueom_dyson [small] on a CUDA device. The small
cases use all columns of the CPU DF-UCCSD action. Larger cases check
bilinear forms through unmodified CPU right matvecs.
"""
import sys
import time

import cupy as cp
import numpy as np
from numpy.testing import assert_allclose, assert_raises
from pyscf import df, gto, scf
from pyscf.cc import addons, dfuccsd, eom_uccsd

from electrolites import dfueom
from electrolites.dfuccsd import DFUCCSD


NH2 = 'N 0 0 0; H .03 .8 .62; H 0 -.82 .59'
CH2 = 'C 0 0 0; H .05 .95 .52; H 0 -.96 .50'
WATER = 'O 0 0 0; H 0 .757 .587; H 0 -.757 .587'


def spin_orbital_error(mc, host, d):
    """Check the GPU spin blocks in a common spin-orbital basis on CPU."""
    na, nb = mc.nocc
    ma, mb = mc.nmo
    spins = np.repeat([0, 1, 0, 1], (na, nb, ma-na, mb-nb))
    t, u, lam, q = (addons.spatial2spin(x, spins)
                    for x in (mc.t1, mc.t2, mc.l1, mc.l2))
    e = np.einsum
    error = 0.
    for i, (lv, rv) in enumerate(zip(d.left, d.right)):
        x, y = (host.spatial2spin(a, spins) for a in host.vector_to_amplitudes(lv))
        r, z = (host.spatial2spin(a, spins) for a in host.vector_to_amplitudes(rv))
        if d.sector == 'IP':
            co = x
            cv = t.T @ x - .5 * e('ijab,ijb->a', u, y)
            gv = lam.T @ r - .5 * e('ijab,ijb->a', q, z)
            go = r - t @ gv - e('ija,ja->i', z, lam)
            go -= .5 * e('ijab,kjab,k->i', u, q, r, optimize=True)
        else:
            cv = x
            co = -t @ x - .5 * e('ijab,jab->i', u, y)
            go = -lam @ r - .5 * e('ijab,jab->i', q, z)
            gv = r + t.T @ go + e('jab,jb->a', z, lam)
            gv -= .5 * e('ijab,ijcb,c->a', u, q, r, optimize=True)
        for mo, expected in ((d.charged_mo, np.r_[co, cv]), (d.ground_mo, np.r_[go, gv])):
            for s, mask in enumerate(mc.get_frozen_mask()):
                error = max(error, np.max(abs(mo[s][i, mask] - expected[spins == s])))
    return error


def check(mf, mc, ref, sector, n, dense):
    g = getattr(mc, 'EOM' + sector)()
    h = g.make_imds()
    host = getattr(eom_uccsd, 'EOM' + sector)(ref)
    imds = host.make_imds(ref.ao2mo())
    size = g.vector_size()
    rng = np.random.default_rng(12)
    xs = np.eye(size) if dense else rng.normal(size=(5, size))
    ys = xs if dense else rng.normal(size=(5, size))
    hx = np.stack([host.matvec(x, imds) for x in xs])
    _, ly = dfueom._sigma_batch(g, h, cp.asarray(ys), left=True)
    ly = cp.asnumpy(ly)
    assert_allclose(g.l_matvec(ys[0], h), ly[0], atol=2e-12, rtol=0)
    delta = np.max(abs(ys @ hx.T - ly @ xs.T))
    assert delta < (2e-10 if dense else 2e-8), delta
    t = time.perf_counter()
    d = mc.dyson_orbitals(sector, n)
    elapsed = time.perf_counter() - t
    assert mc.converged_lambda and mc._lambda_kind == 'ccsd'
    assert d.right.shape == d.left.shape == (n, size)
    lr = np.max(abs(d.left @ d.right.T - np.eye(n)))
    assert lr < 1e-5
    res = []
    for w, rv, lv in zip(d.energies, d.right, d.left):
        res += [np.linalg.norm(host.matvec(rv, imds) - w*rv),
                np.linalg.norm(g.l_matvec(lv, h) - w*lv)]
        if dense:
            res.append(np.linalg.norm(hx @ lv - w*lv))
    assert max(res) < 1e-8, res
    for s, mask in enumerate(mc.get_frozen_mask()):
        for mo in (d.charged_mo, d.ground_mo):
            assert not mo[s][:, ~mask].any()
        ao = np.einsum('pi,ij,pj->p', d.charged_ao[s], mf.get_ovlp(), d.ground_ao[s])
        assert_allclose(ao, d.spin_residue[:, s], atol=1e-10, rtol=0)
    assert np.all(abs(d.residue) <= d.pole_strength + 1e-12)
    assert np.all(np.isfinite(d.pole_strength))
    assert d.pole_strength.max() > .5
    error = spin_orbital_error(mc, host, d)
    assert error < 2e-12, error
    print(f'  {sector} size={size} probes={len(xs)} transpose={delta:.2e} '
          f'residual={max(res):.2e} overlap={lr:.2e} Dyson={error:.2e} time={elapsed:.2f}s')
    for w, p, r in zip(d.energies, d.pole_strength, d.spin_residue):
        print(f'  {sector} {w: .10f} norm_product {p:.9f} residues {r[0]:.9f} {r[1]:.9f}')
    return d


def run(name, atom, spin, basis, rohf, frozen, n):
    print(name, 'ROHF' if rohf else 'UHF', basis, 'frozen', frozen)
    mol = gto.M(atom=atom, basis=basis, spin=spin, verbose=0)
    mf = (scf.ROHF if rohf else scf.UHF)(mol).run(conv_tol=1e-12)
    assert mf.converged
    mc = DFUCCSD(mf.to_gpu(), frozen=frozen)
    mc.conv_tol, mc.conv_tol_normt, mc.max_cycle = 1e-12, 1e-10, 150
    assert_raises(RuntimeError, mc.dyson_orbitals)
    mc.kernel()
    assert mc.converged
    assert_raises(ValueError, mc.dyson_orbitals, 'EE')
    ref = dfuccsd.UCCSD(mf.to_uhf(), frozen=frozen, mo_coeff=mc.mo_coeff,
                        mo_occ=mc.mo_occ)
    ref.with_df = df.DF(mol, auxbasis=df.make_auxbasis(mol, mp2fit=True))
    ref.t1, ref.t2, ref.e_corr = mc.t1, mc.t2, mc.e_corr
    for sector in ('IP', 'EA'):
        d = check(mf, mc, ref, sector, n, basis == 'sto-3g')
        if basis == 'sto-3g' and spin:
            single = mc.dyson_orbitals(sector, guess=[d.right[-1]])
            assert single.energies.shape == (1,)
            assert_allclose(single.energies[0], d.energies[-1], atol=1e-8, rtol=0)
            assert_allclose(single.pole_strength[0], d.pole_strength[-1], atol=2e-6)
    if basis == 'sto-3g' and spin:
        mc.kernel()
        assert mc.l1 is None and mc.l2 is None and not mc.converged_lambda


if __name__ == '__main__':
    run('NH2', NH2, 1, 'sto-3g', False, 1, 3)
    run('water', WATER, 0, 'sto-3g', False, 1, 4)
    if 'small' not in sys.argv:
        run('NH2', NH2, 1, 'cc-pvdz', False, 1, 6)
        run('NH2', NH2, 1, 'cc-pvdz', True, 1, 4)
        run('CH2', CH2, 2, 'cc-pvdz', False, None, 4)
    print('all passed')
