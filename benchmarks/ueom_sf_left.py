"""DF-EOM-SF-CCSD checks with independent spin-orbital Lambda equations.

Run --cpu for every column of a small molecule, --pairs for cc-pVDZ UHF
and semicanonical ROHF checks, --methylene for the published spectra.
The CPU reference here builds a dense four-index spin-orbital tensor.
See docs/M3_UEOM_SF_LEFT.md for the experimental controls and limitations.
"""
import argparse
import json
from types import SimpleNamespace

import numpy as np
from pyscf import df, gto, lib, scf
from pyscf.cc import addons, dfuccsd, eom_uccsd, gccsd_lambda, uccsd
from pyscf.data.nist import HARTREE2EV


def spin_lambda(mc, eris, obj):
    """J.T via the homogeneous part of PySCF's general spin-orbital Lambda."""
    na, nb = mc.nocc
    no = na + nb
    ca, cb = eris.mo_coeff
    va, vb = ca.shape[1]-na, cb.shape[1]-nb
    spins = np.repeat([0, 1, 0, 1], [na, nb, va, vb])
    coeff = np.hstack((ca[:, :na], cb[:, :nb], ca[:, na:], cb[:, nb:]))
    fock = np.zeros((len(spins),)*2)
    for s, f in enumerate((eris.focka, eris.fockb)):
        fock[np.ix_(spins == s, spins == s)] = f

    # Restore (pq|rs) from whitened DF factors and antisymmetrize.
    b = coeff.T @ lib.unpack_tril(np.vstack(list(mc.with_df.loop()))) @ coeff
    b[:, spins[:, None] != spins] = 0.
    b = b.reshape(len(b), -1)
    v = (b.T @ b).reshape((len(spins),)*4)
    g = v.transpose(0, 2, 1, 3) - v.transpose(0, 2, 3, 1)
    del v, b
    ints = SimpleNamespace(fock=fock, mo_energy=fock.diagonal())
    slices = dict(o=slice(no), v=slice(no, None))
    for label in ('oooo', 'ooov', 'oovv', 'ovvo', 'ovvv', 'vvvv'):
        setattr(ints, label, g[tuple(slices[c] for c in label)])
    t1, t2 = (addons.spatial2spin(x, spins) for x in (mc.t1, mc.t2))
    imds = gccsd_lambda.make_intermediates(mc, t1, t2, ints)

    def update(l1, l2):
        return gccsd_lambda.update_lambda(mc, t1, t2, l1, l2, ints, imds)

    offset = update(np.zeros_like(t1), np.zeros_like(t2))
    d = ints.mo_energy[:no, None] - ints.mo_energy[None, no:] - mc.level_shift
    denom = (d, d[:, None, :, None] + d[None, :, None, :])

    def transpose(x):
        raw = [obj.spatial2spin(a, spins) for a in obj.vector_to_amplitudes(x)]
        sigma = [(u - c - row)*d for u, c, row, d in zip(update(*raw), offset, raw, denom)]
        return obj.amplitudes_to_vector(*(obj.spin2spatial(a, spins) for a in sigma))

    return transpose


def converge(mc, **kwargs):
    mc.conv_tol, mc.conv_tol_normt, mc.max_cycle = 1e-12, 1e-10, 160
    mc.kernel(**kwargs)
    if not mc.converged:
        raise RuntimeError('CCSD failed to converge')


def cpu():
    from electrolites import _ueom_sf_left as sf

    mol = gto.M(atom='H 0 0 0; H 0 .1 .70; H .2 .1 2; H 0 0 2.8; H .5 1.5 1',
                spin=1, basis='sto-3g', verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1e-13)
    mc = dfuccsd.UCCSD(mf)
    eris = mc.ao2mo()
    converge(mc, eris=eris)
    obj = eom_uccsd.EOMEESpinFlip(mc)
    h = obj.make_imds(eris)
    lam = spin_lambda(mc, eris, obj)
    eye = np.eye(obj.vector_size())
    j = np.column_stack([obj.matvec(x, h) for x in eye])
    left = np.column_stack([sf.sf(obj, x, h, np.einsum, uccsd.make_tau,
                                 lambda *_: 1) for x in eye])
    independent = np.column_stack([lam(x) for x in eye])
    print(json.dumps(dict(size=len(j), transpose=np.max(abs(left-j.T)),
                          lambda_diff=np.max(abs(left-independent)))), flush=True)
    np.testing.assert_allclose(left, j.T, rtol=0, atol=1e-11)
    np.testing.assert_allclose(left, independent, rtol=0, atol=2e-9)


def prepare(atom, spin, method, basis, frozen):
    from electrolites.dfuccsd import DFUCCSD

    mol = gto.M(atom=atom, spin=spin, basis=basis, verbose=0)
    mf = getattr(scf, method)(mol).run(conv_tol=1e-13)
    if not mf.converged:
        raise RuntimeError('SCF failed to converge')
    mc = DFUCCSD(mf.to_gpu(), frozen=frozen)
    converge(mc)
    return mf, mc


def metrics(p):
    return dict(size=p.right.shape[1], delta_ms=p.delta_ms.tolist(),
                energies_Eh=p.energies.tolist(),
                left_right_Eh=max(abs(p.left_energies-p.energies)),
                right_Eh=max(p.right_residual), left_Eh=max(p.left_residual),
                biorthogonality=np.max(abs(p.overlap-np.eye(len(p.energies)))))


def pairs(name, atom, spin, method):
    mf, mc = prepare(atom, spin, method, 'cc-pvdz', 1)
    # Same MO basis (including ROHF semicanonicalization), independent CC solve.
    ref = dfuccsd.UCCSD(mf.to_uhf(), frozen=mc.frozen,
                        mo_coeff=mc.mo_coeff, mo_occ=mc.mo_occ)
    ref.with_df = df.DF(mf.mol, auxbasis=df.make_auxbasis(mf.mol, mp2fit=True))
    eris = ref.ao2mo()
    converge(ref, eris=eris)
    obj = eom_uccsd.EOMEESpinFlip(ref)
    h = obj.make_imds(eris)
    lam = spin_lambda(ref, eris, obj)
    for delta, count in ((-1, 4), (1, 2)):
        p = mc.eomsf_pairs(count, delta_ms=delta)

        def check(op, rows):
            return max(np.linalg.norm(op(x)-w*x)/np.linalg.norm(x)
                       for w, x in zip(p.energies, rows))

        err = abs(mc.e_corr-ref.e_corr)
        right = check(lambda x: obj.matvec(x, h), p.right)
        left = check(lam, p.left)
        print(json.dumps(dict(name=name, method=method, dEcorr_Eh=err,
                              pyscf_right_Eh=right, pyscf_lambda_Eh=left,
                              **metrics(p))), flush=True)
        if not (err < 1e-9 and max(left, right) < 2e-8):
            raise RuntimeError('independent PySCF check failed')


# Nanda and Krylov, JCP 145, 204116 (2016), Table VII. Energies in eV
# relative to the spin-lowered triplet. Compare the high-spin reference
# and the three sorted non-triplet gaps, without assigning irreps.
CH2 = {
    'X': (1.0775, 133.29, [-.01, .94, 1.52, 3.29]),
    'b': (1.0748, 141.56, [-.02, 1.13, 1.48, 3.00]),
    'a': (1.1089, 101.89, [-.01, -.00, 1.74, 4.57]),
    'c': (1.0678, 170.08, [-.03, 1.36, 1.36, 2.44]),
}


def methylene(name, frozen):
    r, angle, ref = CH2[name]
    x, z = r*np.sin(np.deg2rad(angle/2)), -r*np.cos(np.deg2rad(angle/2))
    atom = [('C', (0., 0., 0.)), ('H', (x, 0., z)), ('H', (-x, 0., z))]
    mf, mc = prepare(atom, 2, 'UHF', 'cc-pvtz', frozen)
    p = mc.eomsf_pairs(4, delta_ms=-1)
    ma, mb = mc.get_frozen_mask()
    na, nb = mc.nocc
    spin = (mc.mo_coeff[0][:, ma][:, :na].T @ mf.get_ovlp()
            @ mc.mo_coeff[1][:, mb][:, nb:]).ravel()
    proj = abs(p.right[:, :len(spin)] @ spin)/np.linalg.norm(spin)
    i = np.argmax(proj)
    if not (len(proj) == 4 and proj[i] > .8 and np.max(np.delete(proj, i)) < .2):
        raise RuntimeError(f'ambiguous spin-lowered component {proj}')
    gap = (np.r_[0., np.delete(p.energies, i)] - p.energies[i])*HARTREE2EV
    print(json.dumps(dict(geometry=name, frozen=frozen, spin_overlap=proj.tolist(),
                          gaps_eV=gap.tolist(), diff_eV=(gap-ref).tolist(),
                          **metrics(p))), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    run = parser.add_mutually_exclusive_group(required=True)
    run.add_argument('--cpu', action='store_true')
    run.add_argument('--pairs', action='store_true')
    run.add_argument('--methylene', nargs='*', choices=list(CH2))
    parser.add_argument('--all-electron', action='store_true',
                        help='include the carbon 1s pair in the methylene comparison')
    args = parser.parse_args()
    if args.cpu:
        cpu()
    elif args.pairs:
        for method in ('UHF', 'ROHF'):
            pairs('NH2', 'N 0 0 0; H .03 .8 .62; H 0 -.82 .59', 1, method)
            pairs('CH2', 'C 0 0 0; H .05 .95 .52; H 0 -.96 .50', 2, method)
    else:
        for key in args.methylene or CH2:
            methylene(key, 0 if args.all_electron else 1)
