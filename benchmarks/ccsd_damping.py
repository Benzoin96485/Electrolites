"""Damped CCSD tensors vs two-electron FCI and finite dipole kicks."""
import argparse
import json
import time

import numpy as np
from pyscf import ao2mo, cc, gto, scf

from electrolites import cc_polarizability as cp

HEH = 'He 0 0 0; H .3 .5 .6'
WATER = 'O .1 .05 0; H .08 .82 .55; H .13 -.76 .59'
NH2 = WATER.replace('O', 'N')
KINDS = ('rhf', 'uhf', 'rohf')


def solve(mf):
    model = cc.CCSD(mf)
    # On resonance, a pole position error is amplified as 1/gamma^2.
    model.conv_tol, model.conv_tol_normt = 1.e-14, 1.e-12
    model.max_cycle = 200
    model.kernel()
    if not model.converged:
        raise RuntimeError('unconverged CCSD')
    return model


def two_electrons(basis='6-31g'):
    """HeH+ with all three Cartesian dipole projections. No frozen core."""
    mol = gto.M(atom=HEH, charge=1, basis=basis, verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-13, conv_tol_grad=2.e-10)
    return solve(mf), FullCI(mf)


class FullCI:
    """Hamiltonian in the |i alpha, j beta> basis, independent of CC code."""

    def __init__(self, mf):
        if mf.mol.nelec != (1, 1):
            raise ValueError('one alpha and one beta orbital required')
        c = mf.mo_coeff
        n = c.shape[1]

        def lift(m):
            return np.kron(m, np.eye(n))+np.kron(np.eye(n), m)

        h = lift(c.T @ mf.get_hcore() @ c)
        v = ao2mo.kernel(mf.mol, c, compact=False).reshape((n,)*4)
        h += v.transpose(0, 2, 1, 3).reshape(h.shape)
        e, u = np.linalg.eigh(h)
        self.e_tot, self.gaps = e[0]+mf.mol.energy_nuc(), e-e[0]
        self.dip = np.asarray([u.T @ lift(c.T @ op @ c) @ u
                               for op in mf.mol.intor('int1e_r')])
        d = self.dip[:, 0, 1:]
        self.pole = 1+int(np.flatnonzero((d*d).sum(axis=0) > 1.e-4)[0])

    @property
    def residue(self):
        x = self.dip[:, 0, self.pole]
        return np.outer(x, x)

    @property
    def root(self):
        return self.gaps[self.pole]

    def spectrum(self, z):
        """Exact spectral sum, including the counter-rotating term."""
        e, d = self.gaps[1:], self.dip[:, 0, 1:]
        return (d*(1./(e-z)+1./(e+z))) @ d.T

    def pulse(self, z, strength, dt):
        """Two opposite finite kicks and a damped one-sided Fourier integral."""
        if z.imag <= 0:
            raise ValueError('positive damping required')
        # exp(-gamma*tmax) <= exp(-30). Propagate in the eigenbasis.
        times = np.arange(1+int(np.ceil(30/(z.imag*dt))))*dt
        window = dt*np.exp(1j*z*times)
        window[[0, -1]] *= .5
        kicked = []
        for op in self.dip:
            values, orbitals = np.linalg.eigh(op)
            kicked.append(orbitals @ (np.exp(1j*strength*values)*orbitals[0]))
        kicks = np.vstack((kicked, np.conj(kicked)))
        result = np.zeros((6, 3), complex)
        for start in range(0, len(times), 256):
            block = slice(start, start+256)
            phase = np.exp(-1j*times[block, None]*self.gaps)
            psi = phase[:, None, :]*kicks
            state = psi.reshape(-1, psi.shape[2])
            for axis, op in enumerate(self.dip):
                trace = np.sum(state.conj()*(state @ op.T), axis=1).real
                result[:, axis] += window[block] @ trace.reshape(len(phase), 6)
        return (result[:3]-result[3:]).T/(2*strength)


def finite_kick(exact, z):
    coarse = exact.pulse(z, .002, .04)
    fine = exact.pulse(z, .001, .02)
    return coarse, fine, (4*fine-coarse)/3


def compare():
    model, exact = two_electrons()
    z = .35+.08j
    widths = np.array([.008, .004, .002, .001])
    points = [z, -z.conjugate(), -z, z.conjugate(), *list(exact.root+1j*widths)]
    tensors = cp.polarizability(model, points, eom=True, tol=2.e-10)
    target = np.array([exact.spectrum(w) for w in points])
    kicks = finite_kick(exact, z)
    results = dict(root=exact.root, widths=widths.tolist(), energy=abs(model.e_tot-exact.e_tot),
                   residual=tensors['residual'], lambda_error=tensors['lambda_error'])
    for key in ('alpha', 'alpha_eom'):
        x = tensors[key]
        results[key] = dict(
            real=abs(x.real-target.real).max(), imaginary=abs(x.imag-target.imag).max(),
            off_resonance=abs(x[:4]-target[:4]).max(),
            finite=[abs(k-x[0]).max() for k in kicks],
            resonance=[abs(w*v.imag-exact.residue).max() for w, v in zip(widths, x[-4:])],
            residue=exact.residue.tolist(), real_tensor=x[0].real.tolist(),
            imaginary_tensor=x[0].imag.tolist())
    return results


def projection_cost(model, freq, reference):
    """Isolate the projection choice on one converged ground state."""
    from unittest.mock import patch
    solve = cp._solve
    rows = []
    # Warmed by the standard call. Alternate the two implementations and
    # use the same Jacobian, endpoints, convergence and tensor assembly.
    for mode in (False, True, True, False):
        def projected(*args, **options):
            options['batched'] = mode
            return solve(*args, **options)

        with patch.object(cp, '_solve', projected):
            start = time.perf_counter()
            t = cp.polarizability(model, freq, eom=True, tol=1.e-8)
            elapsed = time.perf_counter()-start
        rows.append(dict(batched=mode, seconds=elapsed, residual=t['residual'],
                         error=max(abs(t[k]-reference[k]).max() for k in ('alpha', 'alpha_eom'))))
    return rows


def timing(kind, gpu=False, basis='6-31g', fit=False, projections=False):
    """Warm the ground state and Lambda, then time an actual response call."""
    restricted = kind == 'rhf'
    mol = gto.M(atom=WATER if restricted else NH2, spin=0 if restricted else 1,
                basis=basis, verbose=0)
    mf = dict(rhf=scf.RHF, uhf=scf.UHF, rohf=scf.ROHF)[kind](mol)
    mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-9)
    jobs = []
    if fit:
        from pyscf import df
        from pyscf.cc import dfccsd, dfuccsd
        ref = (dfccsd.RCCSD(mf, frozen=1) if restricted
               else dfuccsd.UCCSD(mf.to_uhf(), frozen=1))
        ref.with_df = df.DF(mol, df.make_auxbasis(mol, mp2fit=True))
        jobs.append(ref)
    else:
        jobs.append(cc.CCSD(mf, frozen=1))
    if gpu:
        if fit:
            from electrolites.dfccsd import DFCCSD
            from electrolites.dfuccsd import DFUCCSD
            jobs.append((DFCCSD if restricted else DFUCCSD)(mf.to_gpu(), frozen=1))
        elif restricted:
            from gpu4pyscf.cc import ccsd_incore
            # Ensure frozen occupied orbitals are removed in the AO-direct
            # ground-state ladder even when run before any DFCCSD work.
            from electrolites import fastccsd  # noqa: F401
            jobs.append(ccsd_incore.CCSD(mf.to_gpu(), frozen=1))
        else:
            raise ValueError('use --fit for unrestricted GPU response')
    rows, reference = [], {}
    for model in jobs:
        model.conv_tol, model.conv_tol_normt, model.max_cycle = 1.e-11, 1.e-9, 200
        model.kernel()
        cp._lambda(model)
        for freq in (.19+.02j, [.19+.02j, -.19+.02j, .15+.03j]):
            start = time.perf_counter()
            t = cp.polarizability(model, freq, eom=True, tol=1.e-8)
            elapsed = time.perf_counter()-start
            baseline = reference.setdefault(np.size(freq), t)
            rows.append(dict(
                backend=t['backend'], seconds=elapsed, points=np.size(freq),
                residual=t['residual'], lambda_error=t['lambda_error'],
                lr=abs(t['alpha']-baseline['alpha']).max(),
                eom=abs(t['alpha_eom']-baseline['alpha_eom']).max()))
            if projections and np.size(freq) == 3:
                rows[-1]['projection_cost'] = projection_cost(model, freq, t)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--timing', nargs='+', choices=KINDS)
    parser.add_argument('--basis', default='6-31g')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--fit', action='store_true')
    parser.add_argument('--compare-projections', action='store_true')
    args = parser.parse_args()
    if args.timing:
        for kind in args.timing:
            result = timing(kind, args.gpu, args.basis, args.fit, args.compare_projections)
            print(json.dumps({kind: result}), flush=True)
    elif args.gpu or args.fit or args.compare_projections or args.basis != '6-31g':
        parser.error('use --timing with --gpu, --fit, --compare-projections or --basis')
    else:
        print(json.dumps(compare(), indent=2))


if __name__ == '__main__':
    main()
