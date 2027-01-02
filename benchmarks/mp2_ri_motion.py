"""Independent three-center, displaced and energy-probe checks for RI-MP2 profiles."""
import argparse
import json

import numpy as np
from pyscf import mp, scf
from pyscf.mp.dfmp2_native import DFRMP2, SCSDFRMP2

from electrolites import mp2_density_motion as md
from electrolites import mp2_polar
from electrolites import mp2_spatial_raman as raman
from electrolites._population import host

from .mp2_density_motion import potential
from .mp2_ri_motion_orca import METHODS, PAIR, solve
from .spinor_hessian import _diff, molecule
from .spinor_raman import maximum


def direction(mol):
    v = np.random.default_rng(48).normal(size=(mol.natm, 3))
    return v/np.linalg.norm(v)


def check(label, method, frozen, *, gpu=False, step=.001, corr=False, c_os=1., c_ss=1.,
          make_mol=molecule):
    """Differentiate the separate three-center Lagrangian and its polarizability."""
    mol = make_mol(label)
    mf = solve(mol, method=method)
    v = direction(mol)
    device = mf.to_gpu() if gpu else mf
    scale = dict(c_os=c_os, c_ss=c_ss)
    kw = dict(frozen=frozen, auxbasis=PAIR, correlation_only=corr, **scale)
    density = md.nuclear(device, v, **kw)
    fields = md.electric(device, [.4], **kw)
    mixed = raman.kernel(device, [.4], v, **kw)

    def reference(t):
        m = mol.set_geom_(mol.atom_coords()+v*t, unit='Bohr', inplace=False)
        y = mf if t == 0 else solve(m, method=method, seed=mf.make_rdm1())
        r = mp2_polar.polarizability(y, auxbasis=PAIR, frozen=frozen, tol=1.e-12, **scale)
        if corr:
            return r['corr_dm'], r['corr_polarizability'], r['corr_dipole']
        return y.make_rdm1()+r['corr_dm'], r['polarizability'], r['dipole']

    d, alpha, _ = reference(0.)
    dd, da, dm = _diff(reference, step)
    line = density.project([.4])
    return dict(label=label, method=method, frozen=frozen, gpu=gpu, corr=corr, step=step, **scale,
                density=maximum(d-host(density.density)),
                density_derivative=maximum(dd-host(density.derivative)[0]),
                dipole_derivative=float(abs(dm[2]-line.dipole[0])),
                electrons=maximum(line.derivative.electrons), alpha=maximum(alpha[2]-fields.alpha),
                raman=maximum(da[2]-mixed.alpha_derivative[0]), residual=density.residual)


def energy(label, method, frozen, *, gpu=False, step=.002, probe=.002, c_os=1., c_ss=1.,
           auxbasis=PAIR, make_mol=molecule):
    """Mixed second derivative of 16 independently relaxed MP2 energies.

    A local step potential translates, rotates and stretches with the bond.
    Both SCF and the independent PySCF MP2 energy are recomputed from scratch.
    """
    if auxbasis is None and method != 'exact':
        raise ValueError('conventional MP2 control requires exact SCF')
    mol = make_mol(label)
    mf = solve(mol, method=method)
    v = direction(mol)
    frac = .43

    def population(t):
        m = mol.set_geom_(mol.atom_coords()+v*t, unit='Bohr', inplace=False)
        h = scf.hf.get_hcore(m)
        op = potential(m, frac)

        def perturb(q):
            obj = solve(m, method=method, hcore=h+q*op, seed=mf.make_rdm1())
            if auxbasis is None:
                pt = mp.MP2(obj, frozen=frozen).run()
                return obj.e_tot, c_os*pt.e_corr_os+c_ss*pt.e_corr_ss
            with SCSDFRMP2(obj, ps=c_os, pt=c_ss, auxbasis=auxbasis, frozen=frozen) as pt:
                return obj.e_tot, pt.kernel()

        return _diff(perturb, probe)

    hf, ecorr = _diff(population, step)
    device = mf.to_gpu() if gpu else mf
    out = dict(label=label, method=method, frozen=frozen, gpu=gpu, step=step, probe=probe,
               c_os=c_os, c_ss=c_ss, auxbasis=auxbasis)
    for corr, ref, key in [(False, hf+ecorr, 'total'), (True, ecorr, 'correlation')]:
        q = md.kernel(device, [frac], v, frozen=frozen, auxbasis=auxbasis, c_os=c_os, c_ss=c_ss,
                      bond=(0, 1), fractional=True, correlation_only=corr)
        value = float(q.derivative.charge[0, 0])
        out[key] = dict(analytic=value, energies=float(ref), error=float(abs(value-ref)))
    return out


def solver_control(label, frozen, step=.001):
    """Check the native PySCF DF-MP2 Z equation with an explicit linear solve.

    This diagnostic replaces only the final CPHF solve in the reference
    calculation for single-process benchmark use. Production code is untouched.
    """
    from unittest.mock import patch

    from pyscf.mp import dfmp2_native as native

    stock = native.solve_cphf_rhf
    errors = []

    def direct(mf, rhs, max_cycle, tol, logger):
        gap = mf.mo_energy[mf.mo_occ == 0, None]-mf.mo_energy[mf.mo_occ > 0]
        a = np.diag(gap.ravel())
        for j, basis in enumerate(np.eye(rhs.size)):
            v = native.fock_response_rhf(mf, basis.reshape(rhs.shape), full=False)
            a[:, j] += v.ravel()
        z = np.linalg.solve(a, -rhs.ravel()).reshape(rhs.shape)
        original = stock(mf, rhs, max_cycle, tol, logger)
        errors.append([maximum(a @ x.ravel()+rhs.ravel()) for x in (original, z)])
        return z

    mol = molecule(label)
    v = direction(mol)
    mf = solve(mol, method='exact')
    opts = dict(frozen=frozen, auxbasis=PAIR)
    a = md.nuclear(mf, v, **opts)

    def reference(t):
        m = mol.set_geom_(mol.atom_coords()+t*v, unit='Bohr', inplace=False)
        y = mf if t == 0 else solve(m, method='exact', seed=mf.make_rdm1())
        with DFRMP2(y, **opts) as mp:
            d = mp.make_rdm1_relaxed(ao_repr=True)
            with patch.object(native, 'solve_cphf_rhf', direct):
                return d, mp.make_rdm1_relaxed(ao_repr=True)

    d = reference(0.)
    dd = _diff(reference, step)
    return dict(label=label, frozen=frozen, columns=['PySCF', 'dense'],
                residual=np.max(errors, axis=0).tolist(),
                density=[maximum(p-a.density) for p in d],
                derivative=[maximum(p-a.derivative[0]) for p in dd])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('label', nargs='?', default='water')
    p.add_argument('--method', choices=METHODS, default='jk')
    p.add_argument('--frozen', type=int, default=0)
    p.add_argument('--gpu', action='store_true')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--energy', action='store_true')
    mode.add_argument('--solver-control', action='store_true')
    p.add_argument('--correlation-only', action='store_true')
    args = p.parse_args()
    if args.solver_control:
        if args.gpu or args.correlation_only or args.method != 'exact':
            p.error('solver-control requires --method exact and the full CPU density')
        results = solver_control(args.label, args.frozen)
    elif args.energy:
        if args.correlation_only:
            p.error('energy checks both densities')
        results = energy(args.label, args.method, args.frozen, gpu=args.gpu)
    else:
        results = check(args.label, args.method, args.frozen, gpu=args.gpu,
                        corr=args.correlation_only)
    print(json.dumps(results, allow_nan=False))
