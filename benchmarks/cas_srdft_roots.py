"""Reoptimized state and linearization energies at each displacement or field."""
import argparse

import numpy as np
from pyscf import fci, gto, mcscf, scf

from benchmarks.cas_srdft_grad import SYSTEMS, overlaps, rank
from benchmarks.dcdcas_gradient import finite_difference
from electrolites.cas_srdft import CASsrDFT
from electrolites.cas_srdft_response import response


SYSTEMS = dict(SYSTEMS, ion=('Be 0 0 0; H 0 .14 1.3; H .11 0 -1.51', 1, 3, 3))
CASES = {
    'lih': dict(system='lih', xc='srPBE', weights=(.7, .3)),
    'lih0': dict(system='lih', xc='srPBE0', weights=(.5, .5)),
    'h2': dict(system='h2', xc='srLDA', weights=(.5, .5)),
    'full': dict(system='h2', xc='srPBE', weights=(1/3,)*3, basis='sto-3g'),
    'water': dict(system='water', xc='srPBE0', weights=(.5, .5)),
    'vwn': dict(system='ion', xc='srLDA', correlation='VWN5', weights=(.5, .5),
                basis='sto-3g'),
    'ion': dict(system='ion', xc='srPBE0', weights=(.65, .35), basis='sto-3g'),
    'free': dict(system='ion', xc='srPBE0', weights=(.5, .5), basis='sto-3g',
                 exchange='spinfree'),
}


def solve(system, xc, weights, *, basis='6-31g', mu=.4, level=1, initial=None,
          delta=None, field=None, auxbasis=None, configure=None, **opts):
    atom, spin, ncas, ne = SYSTEMS[system]
    mol = gto.M(atom=atom, spin=spin, charge=int(system == 'ion'), basis=basis, verbose=0)
    if delta is not None:
        mol.set_geom_(mol.atom_coords()+delta, unit='Bohr')
    mf = scf.RHF(mol)
    if auxbasis:
        mf = mf.density_fit(auxbasis=auxbasis)
    if field is not None:
        h = mf.get_hcore()+field
        mf.get_hcore = lambda *args: h
    mf.run(conv_tol=1.e-13)
    if not mf.converged:
        raise RuntimeError('HF failed')
    mc = mcscf.CASSCF(mf, ncas, ne)
    if spin:
        mc.fix_spin_(ss=.5*spin*(1+.5*spin), shift=1.)
    else:
        mc.fcisolver = fci.direct_spin0.FCI(mol)
    mc.state_average_(list(weights))
    sr = CASsrDFT(mc, xc=xc, mu=mu, **opts)
    sr.grids.level = level
    if configure is not None:
        configure(sr)
    sr.conv_tol, sr.conv_tol_grad, sr.conv_tol_v = 1.e-12, 1.e-9, 2.e-10
    sr.max_cycle = 100
    sr.mc.ah_lindep = 1.e-22
    sr.mc.ah_conv_tol = 1.e-20
    sr.mc.ah_start_tol = 1.e-9
    sr.mc.max_cycle_macro = 130
    fs = sr.mc.fcisolver
    fs.conv_tol = 1.e-16
    fs.conv_tol_residual = 1.e-12
    fs.lindep = 1.e-24
    if initial is None:
        sr.run()
    else:
        c = initial.mo_coeff
        w, u = np.linalg.eigh(c.T @ mol.intor_symmetric('int1e_ovlp') @ c)
        sr.run(c @ (u/np.sqrt(w)) @ u.T, [x.copy() for x in initial.ci])
    if not sr.converged:
        raise RuntimeError(f'CAS-srDFT failed on {system} at {sr.history[-1]}')
    return sr


def energies(sr):
    return np.array([sr.e_states_ss, sr.e_states])


def curvature(sr, step=.004):
    """Compare the coupled Hessian with actual MO and CI rotations in sr.energy."""
    from unittest.mock import patch
    from scipy.linalg import expm
    from electrolites import cas_srdft_response as roots

    saved = {}
    variables, solve_z = roots._variables, roots._solve

    def directions(ref, block, weights, *args):
        saved.update(basis=block.ci_cas, weights=weights, p=ref.p, q=ref.q)
        return variables(ref, block, weights, *args)

    def hessian(ref, h, packed, b, kernel, *args):
        saved.update(h0=h.copy(), interaction=packed @ kernel.matrix @ packed.T)
        return solve_z(ref, h, packed, b, kernel, *args)

    with patch.object(roots, '_variables', directions), patch.object(roots, '_solve', hessian):
        response(sr, 0, kind='linearized')
    basis, weights = saved['basis'], saved['weights']
    indices = [int(abs(basis.T @ x.ravel()).argmax()) for x in sr.ci]
    rng = np.random.default_rng(826)
    direction = rng.normal(size=len(saved['h0']))
    direction /= np.linalg.norm(direction)
    k = np.zeros_like(sr.mo_coeff)
    p, q = saved['p'], saved['q']
    k[p, q] = direction[:len(p)]
    mix = np.zeros((len(weights), len(weights)))
    i, j = np.where(np.triu(weights[:, None] != weights[None, :], 1))
    mix[j, i] = direction[len(p):]

    def energy(t):
        mo = sr.mo_coeff @ expm(t*(k-k.T))
        cols = basis @ expm(t*(mix-mix.T))
        return sr.energy(mo, [np.ascontiguousarray(cols[:, ix].reshape(sr.ci[0].shape))
                              for ix in indices])

    center = energy(0.)
    coarse, fine = [(energy(h)+energy(-h)-2*center)/h**2 for h in (step, .5*step)]
    actual = np.array([coarse, fine, (4*fine-coarse)/3.])
    bare, extra = [direction @ saved[key] @ direction for key in ('h0', 'interaction')]
    return bare, extra, actual-bare-extra


def check(case, *, device='cpu', atom=1, axis=2, step=.004, field_step=.0004,
          all_coords=False):
    sr = solve(**case)
    mol = sr.base.mol
    reference_rank = rank(sr)
    states = [[response(sr, i, kind=k, device=device) for i in range(len(sr.weights))]
              for k in ('ss', 'linearized')]
    grads = np.array([[r.gradient() for r in mode] for mode in states])
    dipoles = np.array([[r.dipole() for r in mode] for mode in states])
    whole = sr.nuc_grad_method().kernel()
    average = np.einsum('i,kixy->kxy', sr.weights, grads)
    matches = []

    def value(**change):
        moved = solve(**case, initial=sr, **change)
        if rank(moved) != reference_rank:
            raise ValueError('fit rank changed on displacement')
        match = min(overlaps(sr, moved))
        if not match > .95:
            raise ValueError(f'wrong CASSCF branch, overlap {match}')
        matches.append(match)
        return energies(moved)

    errors = []
    for i, j in (np.ndindex((mol.natm, 3)) if all_coords else [(atom, axis)]):
        x = np.zeros((mol.natm, 3))
        x[i, j] = 1.
        de = finite_difference(lambda t: value(delta=t*x), step)
        errors.append(de-grads[:, :, i, j])
    op = mol.intor_symmetric('int1e_r', comp=3)[axis]
    nuc = mol.atom_charges() @ mol.atom_coords()[:, axis]
    mu = finite_difference(lambda t: value(field=-t*op)+t*nuc, field_step)
    return (states, average-whole, np.array(errors), mu-dipoles[:, :, axis], min(matches))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case', choices=CASES, default='lih')
    p.add_argument('--all', action='store_true')
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--level', type=int, default=1)
    p.add_argument('--auxbasis')
    p.add_argument('--curvature', action='store_true')
    args = p.parse_args()
    case = dict(CASES[args.case], level=args.level, auxbasis=args.auxbasis)
    if args.curvature:
        print('fixed-potential, kernel, errors', curvature(solve(**case)))
        return
    states, sums, geo, field, minimum = check(
        case, all_coords=args.all, device='gpu' if args.gpu else 'cpu')
    for k, mode in enumerate(states):
        for i, r in enumerate(mode):
            print(r.diagnostics['kind'], i, 'E, G[1, z], mu[z]',
                  r.e_tot, r.gradient()[1, 2], r.dipole()[2])
            print('diagnostics', r.diagnostics)
            print('geometry errors', abs(geo[:, :, k, i]).max(axis=0))
            print('field errors', field[:, k, i])
        print('weighted gradient minus average', abs(sums[k]).max())
    print('minimum overlap', minimum)


if __name__ == '__main__':
    main()
