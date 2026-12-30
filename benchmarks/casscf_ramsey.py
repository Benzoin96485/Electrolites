"""External-determinant checks of CASSCF orbital Hessians and finite fields.

    python -m benchmarks.casscf_ramsey --fields --gpu

The small controls use full-space Slater determinants, projected into the
moving CAS by minors of the orbital matrices. Neither the production RDM
formulas nor its coupled equations enter the independent energies.
"""
import argparse
from itertools import combinations, product
from time import perf_counter

import numpy as np
from pyscf import ao2mo, gto, mcscf, scf

from benchmarks.cc_longitudinal import K_UNIT, operators
from electrolites import casscf_ramsey, cas_ramsey, nmr

H3 = 'H 0 0 0; H 1.7 -.23 .3; H .2 1.9 .4'
H4 = 'H 0 .1 -.3; H .3 -.2 1.23; H 3.2 .3 .2; H 3.4 1.7 .4'
LIH = 'Li 0 0 0; H 1 -.2 2.8'
LIH2 = LIH+'; H -.4 2.7 .1'
WATER = 'O .1 0 0; H 0 -1.5 1.23; H .2 1.48 1.1'
CASES = dict(h3=(H3, '6-31g', 1, 2, 2), h4=(H4, 'sto-3g', 0, 3, 2),
             lih=(LIH, 'sto-3g', 0, 2, 2), lih2=(LIH2, 'sto-3g', 1, 2, 2),
             water=(WATER, 'sto-3g', 0, 6, 8))
LARGER = dict(n2=('N 0 0 0; N .1 .2 2.03', 'sto-3g', 0, 7, 8),
              co=('C 0 0 0; O .1 .2 2.13', 'sto-3g', 0, 7, 8))


def reference(case, *, strict_ci=True):
    atom, basis, charge, n, ne = (LARGER if case in LARGER else CASES)[case]
    mol = gto.M(atom=atom, basis=basis, charge=charge, unit='Bohr', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-13, conv_tol_grad=1.e-10)
    mc = mcscf.CASSCF(mf, n, ne)
    if strict_ci:
        mc.fcisolver.conv_tol = 1.e-17
        mc.fcisolver.conv_tol_residual = 1.e-11
        mc.fcisolver.lindep = 1.e-22
    mc.run(conv_tol=1.e-13, conv_tol_grad=3.e-9, max_cycle_macro=100,
           ah_lindep=1.e-24, ah_conv_tol=1.e-15)
    if not mc.converged:
        raise RuntimeError(f'{case} CASSCF failed to converge')
    return mc


def _strings(n, ne):
    occ = list(combinations(range(n), ne))
    address = {c: i for i, c in enumerate(occ)}
    t = np.zeros((n, n, len(occ), len(occ)))
    for j, c in enumerate(occ):
        for k, q in enumerate(c):
            after = c[:k]+c[k+1:]
            for p in range(n):
                if p not in after:
                    final = tuple(sorted((*after, p)))
                    t[p, q, address[final], j] = (-1)**(k+final.index(p))
    return np.array(occ), t


class Projected:
    """Full determinant matrices at fixed M=0, allowing complex alpha/beta orbitals."""

    def __init__(self, mc):
        mol = mc.mol
        c = mc.mo_coeff
        n = len(c)
        self.occ, t = _strings(n, mol.nelectron//2)
        a = mc.ncore
        b = a+mc.ncas
        self.selected = np.array([s for s in self.occ if np.all(s[:a] == np.arange(a))
                                  and np.max(s) < b])
        group = np.repeat([0, 1, 2], [a, mc.ncas, n-b])
        p, q = np.where(group[:, None] > group[None, :])
        self.nr = len(p)
        z = np.zeros((self.nr, n, n))
        z[np.arange(len(p)), p, q] = 1.
        real = z-z.swapaxes(1, 2)
        imag = 1j*(z+z.swapaxes(1, 2))
        self.generators = dict(real=(real, real), spin=(real, -real),
                               pso=(imag, imag), imag_spin=(imag, -imag))
        k = len(self.occ)
        self.t = t.reshape(n*n, -1)
        g = ao2mo.restore(1, ao2mo.kernel(mol, c), n)
        h = c.T @ mc._scf.get_hcore() @ c
        # Full Hamiltonian in the product of two unrestricted spin strings.
        same = np.einsum('pq,pqij->ij', h-.5*np.einsum('pqqs->ps', g), t)
        same += .5*np.einsum('pqrs,pqik,rskj->ij', g, t, t, optimize=True)
        self.h = np.kron(same, np.eye(k))+np.kron(np.eye(k), same)
        self.h += np.einsum('pqrs,pqij,rskl->ikjl', g, t, t, optimize=True).reshape(k*k, k*k)
        self.h -= (mc.e_tot-mol.energy_nuc())*np.eye(k*k)

        def lift(op, sign):
            v = np.einsum('pq,pqij->ij', c.T @ op @ c, t)
            return np.kron(v, np.eye(k))+sign*np.kron(np.eye(k), v)

        def site(atom, label):
            if label == 'spin':
                return [lift(x, -1) for x in operators(mol, atom)]
            with mol.with_rinv_origin(mol.atom_coord(atom)):
                ops = -1j*mol.intor_asymmetric('int1e_prinvxp', comp=3)
            return [lift(x, 1) for x in ops]

        self.fields = {t: np.array(site(0, t)+site(1, t)) for t in ('spin', 'pso')}
        self.state = self.evaluate(('real',), np.zeros(self.nr), self.h)[2]

    def _rotate(self, gen, theta):
        # exp(K), plus its exact differential times exp(-K). The divided
        # difference below is continuous for repeated eigenvalues of -iK.
        k = np.einsum('x,xij->ij', theta, gen)
        e, u = np.linalg.eigh(-1j*k)
        r = (u*np.exp(1j*e)) @ u.conj().T
        d = (e[:, None]-e)*.5
        local = u.conj().T @ gen @ u
        deriv = u @ (np.exp(1j*d)*np.sinc(d/np.pi)*local) @ u.conj().T
        minor = r[self.occ[:, None, :, None], self.selected[None, :, None, :]]
        return np.linalg.det(minor), deriv

    def evaluate(self, modes, theta, h):
        """Re-solve the exact moving-space CI. Differentiate determinant rotations."""
        gen = [np.concatenate([self.generators[t][s] for t in modes]) for s in range(2)]
        a, da = self._rotate(gen[0], theta)
        b, db = self._rotate(gen[1], theta)
        p = np.kron(a, b)
        e, u = np.linalg.eigh(p.conj().T @ (h @ p))
        psi = p @ u[:, 0]
        y = (h @ psi-e[0]*psi).conj().reshape(len(a), len(b))
        w = psi.reshape(len(a), len(b))
        ga = self.t @ (y @ w.T).ravel()
        gb = self.t @ (y.T @ w).ravel()
        grad = da.reshape(len(theta), -1) @ ga+db.reshape(len(theta), -1) @ gb
        return e[0], 2*grad.real, psi

    def hessian(self, label, step, with_rhs=True):
        """Central differences of the independent relaxed-CI gradient."""
        x0 = np.zeros(self.nr)

        def grad(dx, op=0.):
            return self.evaluate((label,), dx, self.h+op)[1]

        h = np.stack([(grad(t)-grad(-t))/(2*step) for t in step*np.eye(self.nr)], axis=1)
        if label not in self.fields or not with_rhs:
            return h, np.empty((self.nr, 0))
        b = np.stack([(grad(x0, step*q)-grad(x0, -step*q))/(2*step)
                      for q in self.fields[label]], axis=1)
        return h, b

    def finite_fields(self, label, step, indices=None):
        """Four signed energies. Optimize the common real and field-induced rotations."""
        modes = ('real', label)
        # Reuse a *numerical* local Hessian only as a preconditioner. Every
        # signed field is independently minimized starting at zero rotation.
        inverse = np.stack([np.linalg.inv(self.hessian(t, 1.e-5, False)[0]) for t in modes])
        min_overlap = 1.
        max_grad = 0.

        def energy(f):
            nonlocal min_overlap, max_grad
            x = np.zeros(2*self.nr)
            h = self.h+f
            for _ in range(28):
                e, g, psi = self.evaluate(modes, x, h)
                if np.linalg.norm(g) < 2.e-11:
                    max_grad = max(max_grad, np.linalg.norm(g))
                    min_overlap = min(min_overlap, abs(self.state.conj() @ psi)**2)
                    return e
                x -= np.einsum('sij,sj->si', inverse, g.reshape(2, -1)).ravel()
            raise RuntimeError(f'finite-field orbital gradient too large ({np.linalg.norm(g):.3g})')

        ops = self.fields[label]
        n = len(ops)//2
        x = np.full((n, n), np.nan)
        for i, j in np.ndindex(n, n) if indices is None else indices:
            x[i, j] = K_UNIT*sum(a*b*energy(step*(a*ops[i]+b*ops[n+j]))
                                  for a, b in product((-1, 1), repeat=2))/(4*step**2)
        if min_overlap < .99:
            raise RuntimeError('field displaced the selected ground state')
        return x, min_overlap, max_grad


def _largest(a, b):
    return max(float(np.max(abs(x-b[t]))) for t, x in a.items())


def _control(mc, case, q, fields):
    proj = Projected(mc)
    for label, channel in q['channels'].items():
        a, b = proj.hessian(label, 4.e-5)
        c, d = proj.hessian(label, 2.e-5)
        print(label, 'orbital Hessian errors', *(f"{np.max(abs(h-channel['hessian'])):.3g}"
                                               for h in (a, c, (4*c-a)/3)))
        if b.size:
            print(label, 'RHS errors', *(f"{np.max(abs(z-channel['rhs'])):.3g}"
                                         for z in (b, d, (4*d-b)/3)))
    if fields:
        for label, mat in [('spin', q['K_spin'][0]), ('pso', q['K']['pso'][0])]:
            # The contact operator on Li is much larger than the proton
            # contact. PSO uses a larger step to limit cancellation.
            if label == 'pso':
                h = 2.e-4 if case == 'water' else 2.e-3
            else:
                h = {'lih2': 6.e-5, 'water': 8.e-5}.get(case, 5.e-4)
            values = []
            for step in (h, h/2):
                m, ov, grad = proj.finite_fields(label, step)
                print(f'{label} h={step:g}, min ov^2={ov:.9f}, max gradient={grad:.3g}, '
                      f'K diff={np.max(abs(m-mat)):.3g}')
                values.append(m)
            extrap = (4*values[1]-values[0])/3
            print(f'{label} extrapolated max K diff={abs(extrap-mat).max():.3g}')


def _ci_control():
    for strict in (False, True):
        mc = reference('lih', strict_ci=strict)
        out = casscf_ramsey.spin_spin(mc, [(0, 1)], terms='fc')
        probe = Projected(mc)
        ka, kb = (probe.finite_fields('spin', step, [(0, 0)])[0][0, 0]
                  for step in (5.e-4, 2.5e-4))
        error = out['K_fc'][0]-(4*kb-ka)/3
        print(f"LiH strict CI={strict} E={mc.e_tot:.14f}, |g|={out['gradient_norm']:.3g}, "
              f"K(FC)={out['K_fc'][0]:.11f}, extrapolated error={error:.4g}")


def _larger(gpu):
    """Cross the default CI solver threshold without building the full determinant check."""
    for name in LARGER:
        mc = reference(name)
        ref = None
        for backend in (('cpu', 'gpu') if gpu else ('cpu',)):
            for solver in ('dense', 'auto'):
                start = perf_counter()
                q = casscf_ramsey.spin_spin(mc, [(0, 1)], backend=backend, solver=solver)
                if ref is None:
                    ref = q['K']
                print(f"{name} {backend} {q['solver']} {perf_counter()-start:.3f} s "
                      f"CI={q['ci_size']} gap={q['gap']:.6f} K={q['K_iso']['total'][0]:.8f}, "
                      f"max K diff {_largest(q['K'], ref):.3g}, residual {q['residual']:.3g}, "
                      f"workspace {q['memory_mb']:.2f} MB, products {q['matvecs']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', nargs='+', choices=CASES, default=list(CASES))
    parser.add_argument('--fields', action='store_true')
    parser.add_argument('--ci-control', action='store_true')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--larger', action='store_true')
    args = parser.parse_args()
    if args.larger:
        _larger(args.gpu)
    if args.ci_control:
        _ci_control()
    for case in args.cases:
        print(case)
        mc = reference(case)
        opts = dict(pairs=[(0, 1)])
        try:
            hf = casscf_ramsey.spin_spin(mc._scf, **opts)
        except ValueError as exc:
            if case != 'lih2' or 'unstable or singular spin' not in str(exc):
                raise
            print('HF rejected:', exc)
        else:
            scf_resp = nmr.spin_spin(mc._scf, **opts)
            print(f"HF max K diff {_largest(hf['K'], scf_resp['K']):.3g}")
        f = cas_ramsey.spin_spin(mc, **opts)
        start = perf_counter()
        q = casscf_ramsey.spin_spin(mc, details=True, **opts)
        print(f"E={q['e_tot']:.12f} |g|={q['gradient_norm']:.3g} "
              f"min metric={q['min_metric']:.3g} CI={q['ci_size']} "
              f"nrot={len(q['orbital_pairs'])}, CPU {perf_counter()-start:.3f} s")
        print('curvatures', {t: float(v['min_curvature']) for t, v in q['channels'].items()})
        print(f"CASCI max K diff {_largest(q['K_fixed'], f['K']):.3g}")
        print('K(fixed)', {t: float(np.trace(v[0])/3) for t, v in q['K_fixed'].items()})
        print('K(total)', {t: float(v[0]) for t, v in q['K_iso'].items()})
        print('J(total)', {t: float(v[0]) for t, v in q['J_iso'].items()})
        if args.gpu:
            for solver in ('dense', 'iterative'):
                start = perf_counter()
                gpu = casscf_ramsey.spin_spin(mc, backend='gpu', solver=solver,
                                              details=True, **opts)
                print(f"GPU {solver} {perf_counter()-start:.3f} s "
                      f"max K diff {_largest(gpu['K'], q['K']):.3g}, "
                      f"residual {gpu['residual']:.3g}, products {gpu['matvecs']}")
        _control(mc, case, q, args.fields)


if __name__ == '__main__':
    main()
