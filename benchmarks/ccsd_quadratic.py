"""Independent tests for fixed-orbital CCSD first hyperpolarizabilities."""
import argparse
import itertools
import json
import time

import numpy as np

from pyscf import cc, df, gto, scf
from pyscf.cc import dfccsd, dfuccsd

from benchmarks.ccsd_damping import KINDS, NH2, WATER, two_electrons
from electrolites import cc_polarizability as lr
from electrolites.ccsd_quadratic import hyperpolarizability


def exact(fci, u, v):
    """Full CI sum over ordered pairs of excited states and all six permutations."""
    d = fci.dip[:, 0, 1:]
    middle = fci.dip[:, 1:, 1:]-fci.dip[:, 0, 0, None, None]*np.eye(d.shape[1])
    e = fci.gaps[1:]
    a = (-u-v, u, v)
    answer = np.zeros((3,)*3, dtype=np.result_type(float, *a))
    for i, j, k in itertools.permutations(range(3)):
        term = np.einsum('in,jnm,km->ijk', d/(e+a[i]), middle, d/(e-a[k]))
        answer -= term.transpose(np.argsort([i, j, k]))
    return answer


def heh():
    mc, fci = two_electrons()
    points = [(0., 0.), (.16, .16), (.1, .18), (.2, -.2), (.15j, .11j),
              (.18+.02j, 0.), (.18+.02j, .11+.03j)]
    for width in (.05, .02, .01, .005, .002, .001):
        points.append(((fci.root+1j*width)/2,)*2)
    for u, v in points:
        t = time.perf_counter()
        q = hyperpolarizability(mc, (u, v), tol=1.e-10)
        beta, ref = q['beta'], exact(fci, u, v)
        print(u, v, 'zzz', beta[2, 2, 2], ref[2, 2, 2], 'max', abs(ref).max(),
              'err', abs(beta-ref).max(),
              'time', time.perf_counter()-t, 'res', q['residual'], 'lambda', q['lambda_error'])


def determinants():
    """Compute the first-multiplier form in the entire determinant basis."""
    from benchmarks._ccsd_quadratic_determinants import Determinants, hydrogen
    for spin in (0, 1):
        mf, _ = hydrogen(spin)
        d = Determinants(mf)
        mc = model(mf, frozen=0, tight=True)
        print('spin', spin, 'energy error', d.energy-mc.e_tot,
              'CCSD-FCI', d.energy-mf.mol.energy_nuc()-np.linalg.eigvalsh(d.h)[0],
              'excitations', len(d.a), 'determinants', len(d.h))
        points = [(0., 0.), (.03, .08), (.08+.021j, .057+.027j), (.03+.01j, 0.)]
        for pair in points:
            a = hyperpolarizability(mc, pair, tol=1.e-10)['beta']
            b = d.beta(*pair)
            print(spin, pair, 'err', abs(a-b).max(), 'max', abs(a).max(),
                  'fixed-frequency axis exchange', abs(b-b.swapaxes(1, 2)).max())


def reference(kind, basis='sto-3g'):
    mol = gto.M(atom=WATER if kind == 'rhf' else NH2, spin=0 if kind == 'rhf' else 1,
                basis=basis, verbose=0)
    mf = dict(rhf=scf.RHF, uhf=scf.UHF, rohf=scf.ROHF)[kind](mol)
    return mf.run(conv_tol=1.e-13, conv_tol_grad=1.e-9)


def model(mf, fit=False, gpu=False, frozen=1, tight=False):
    rhf = mf.istype('RHF') and not mf.istype('ROHF')
    if gpu and fit:
        from electrolites.dfccsd import DFCCSD
        from electrolites.dfuccsd import DFUCCSD
        mc = (DFCCSD if rhf else DFUCCSD)(mf.to_gpu(), frozen=frozen)
    elif gpu:
        from electrolites import fastccsd  # noqa: F401
        from gpu4pyscf.cc.ccsd_incore import CCSD
        if not rhf:
            raise ValueError('use --fit for GPU UCCSD')
        mc = CCSD(mf.to_gpu(), frozen=frozen)
    elif fit:
        mc = (dfccsd.RCCSD(mf, frozen=frozen) if rhf
              else dfuccsd.UCCSD(mf.to_uhf(), frozen=frozen))
        mc.with_df = df.DF(mf.mol, df.make_auxbasis(mf.mol, mp2fit=True))
    else:
        mc = cc.CCSD(mf, frozen=frozen)
    mc.conv_tol, mc.conv_tol_normt = (1.e-14, 1.e-11) if tight else (1.e-12, 1.e-9)
    mc.max_cycle = 45 if tight else 200
    mc.kernel()
    if tight:
        mc.max_cycle = 400
        if not mc.converged:
            # DIIS becomes nearly singular on very small residuals.
            # Finish the same equations by plain iterations.
            mc.diis = False
            mc.kernel(mc.t1, mc.t2)
    if not mc.converged:
        raise RuntimeError('CCSD did not converge')
    return mc


POINTS = [(0., 0.), (.06, .06), (.09+.02j, .03+.01j)]


def in_field(mf, field, fit=False, frozen=1):
    """Change just h. The copied orbitals and their occupation stay fixed."""
    ref = mf.to_uhf() if mf.istype('ROHF') else mf.copy()
    h = mf.get_hcore()+np.einsum('i,imn->mn', field, mf.mol.intor('int1e_r'))
    ref.get_hcore = lambda *args, **kwargs: h
    return model(ref, fit, frozen=frozen, tight=True)


def differences(kind, basis='sto-3g', fit=False, frozen=1, *, full=True):
    """Static and electro-optic tests with no relaxation of the orbitals."""
    mf = reference(kind, basis)
    mc = model(mf, fit, frozen=frozen, tight=True)
    points = [0., .052+.012j]
    ans = hyperpolarizability(mc, [(z, 0.) for z in points], tol=1.e-10)
    beta = ans['beta']
    axis = np.array([.33, -.41, .83])
    axis /= np.linalg.norm(axis)
    axes = np.eye(3) if full else np.array([axis])
    expected = np.einsum('nijk,dk->dnij', beta, axes)

    def alpha(field):
        ref = in_field(mf, field, fit, frozen)
        return lr.polarizability(ref, points, tol=1.e-10)['alpha']

    steps = [.002, .001]
    estimate = [np.array([(alpha(a*h)-alpha(-a*h))/(2*h) for a in axes])
                for h in steps]
    estimate.append((4*estimate[1]-estimate[0])/3)
    errors = abs(estimate-expected).max(axis=(1, 3, 4))
    target = np.einsum('ijk,i,j,k', beta[0], axis, axis, axis).real
    # The omitted reference determinant energy is linear in the field.
    diff = []
    energy_steps = [.005, .0025]
    for h in (2*energy_steps[0], *energy_steps):
        plus = in_field(mf, h*axis, fit, frozen).e_corr
        minus = in_field(mf, -h*axis, fit, frozen).e_corr
        diff.append(plus-minus)
    probes = [-(diff[k]-2*diff[k+1])/(2*h**3) for k, h in enumerate(energy_steps)]
    probes.append((4*probes[1]-probes[0])/3)
    return dict(kind=kind, basis=basis, fit=fit, frozen=frozen, steps=steps, energy_steps=energy_steps,
                field_error=errors.tolist(), energy_target=target,
                energy_estimate=probes, energy_error=abs(np.array(probes)-target).tolist())


def timing(kind, basis, fit, gpu):
    mf = reference(kind, basis)
    rows, ref = [], []
    for requested in ([False, True] if gpu else [False]):
        mc = model(mf, fit, requested)
        lr._lambda(mc)
        for i, pair in enumerate(POINTS):
            start = time.perf_counter()
            q = hyperpolarizability(mc, pair)
            t = time.perf_counter()-start
            if not requested:
                ref.append(q['beta'])
            rows.append(dict(kind=kind, basis=basis, fit=fit, device=q['backend'],
                             frequencies=str(pair), seconds=t, maximum=abs(q['beta']).max(),
                             residual=q['residual'], defect=q['lambda_error'],
                             error=abs(q['beta']-ref[i]).max()))
            print(json.dumps(rows[-1]), flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--timing', nargs='+', choices=KINDS)
    group.add_argument('--fields', nargs='+', choices=KINDS)
    group.add_argument('--determinants', action='store_true')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--fit', action='store_true')
    parser.add_argument('--basis', default='sto-3g')
    args = parser.parse_args()
    if args.gpu and not args.timing:
        parser.error('--gpu requires --timing')
    if (args.fit or args.basis != 'sto-3g') and not (args.timing or args.fields):
        parser.error('--fit and --basis require --timing or --fields')
    if args.timing:
        for kind in args.timing:
            timing(kind, args.basis, args.fit, args.gpu)
    elif args.fields:
        for kind in args.fields:
            print(json.dumps(differences(kind, args.basis, args.fit)), flush=True)
    elif args.determinants:
        determinants()
    else:
        heh()


if __name__ == '__main__':
    main()
