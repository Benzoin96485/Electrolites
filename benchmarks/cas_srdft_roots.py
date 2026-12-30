"""Reoptimized state and linearization energies at each displacement or field."""
import argparse

import numpy as np
from pyscf import fci, gto, mcscf, scf

from benchmarks.cas_srdft_grad import SYSTEMS, overlaps
from benchmarks.dcdcas_gradient import finite_difference
from electrolites._population import array_module, host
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
CASES.update({
    'lih-df': dict(CASES['lih'], auxbasis='weigend'),
    'ion-df': dict(CASES['ion'], auxbasis='weigend'),
    'soft-df': dict(CASES['lih'], auxbasis='weigend', mu=.06),
    'water-df': dict(CASES['water'], auxbasis='weigend', mu=.15),
})


def solve(system, xc, weights, *, basis='6-31g', mu=.4, level=1, initial=None,
          delta=None, field=None, auxbasis=None, configure=None, gpu=False, **opts):
    atom, spin, ncas, ne = SYSTEMS[system]
    mol = gto.M(atom=atom, spin=spin, charge=int(system == 'ion'), basis=basis, verbose=0)
    if delta is not None:
        mol.set_geom_(mol.atom_coords()+delta, unit='Bohr')
    if gpu:
        from gpu4pyscf import scf as cuda
        from electrolites import casscf_gpu
        mf = (cuda.ROHF if spin else cuda.RHF)(mol)
    else:
        mf = scf.RHF(mol)
    if auxbasis:
        mf = mf.density_fit(auxbasis=auxbasis)
    if field is not None:
        h = mf.get_hcore()
        h = h+array_module(h).asarray(field)
        mf.get_hcore = lambda *args: h
    mf.run(conv_tol=1.e-13)
    if not mf.converged:
        raise RuntimeError('HF failed')
    if gpu:
        mc = casscf_gpu.CASSCF(mf, ncas, ne, auxbasis=auxbasis, density_fit=bool(auxbasis))
        if field is not None:
            # The GPU wrapper converts the SCF reference back to a host
            # object. Preserve the perturbed bare Hamiltonian on that copy.
            mc._scf.get_hcore = lambda *args: host(h)
    else:
        mc = mcscf.CASSCF(mf, ncas, ne)
    if spin or gpu:
        mc.fix_spin_(ss=.5*spin*(1+.5*spin), shift=1.)
    else:
        mc.fcisolver = fci.direct_spin0.FCI(mol)
    mc.state_average_(list(weights))
    sr = CASsrDFT(mc, xc=xc, mu=mu, **opts)
    if field is not None and not np.allclose(sr.mc.h_bare, host(h), rtol=0., atol=1.e-12):
        raise RuntimeError('the external potential was lost from the long-range Hamiltonian')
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


def ranks(sr):
    from pyscf.mcscf.df import _DFCAS
    if not isinstance(sr.mc, _DFCAS):
        return None

    def rank(obj):
        fit = obj.with_df
        if sr.gpu and fit._build()[1]['tag'] == 'eig':
            from gpu4pyscf.mp.dfmp2_addons import CONFIG_THRESH_LINDEP
            import cupy
            from gpu4pyscf.mp.dfmp2_addons import get_j2c_bdiv
            metric = get_j2c_bdiv(fit._build()[0])
            return int((cupy.linalg.eigvalsh(metric) > CONFIG_THRESH_LINDEP).sum())
        return int(fit.get_naoaux())

    return rank(sr.base), rank(sr.mc)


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
    reference_rank = ranks(sr)
    states = [[response(sr, i, kind=k, device=device) for i in range(len(sr.weights))]
              for k in ('ss', 'linearized')]
    grads = np.array([[r.gradient() for r in mode] for mode in states])
    dipoles = np.array([[r.dipole() for r in mode] for mode in states])
    whole = sr.nuc_grad_method().kernel()
    average = np.einsum('i,kixy->kxy', sr.weights, grads)
    matches = []

    def value(**change):
        moved = solve(**case, initial=sr, **change)
        if ranks(moved) != reference_rank:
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
    p.add_argument('--step', type=float, default=.004, help='outer displacement in bohr')
    p.add_argument('--field-step', type=float, default=.0004, help='outer field in atomic units')
    p.add_argument('--auxbasis')
    p.add_argument('--curvature', action='store_true')
    args = p.parse_args()
    case = dict(CASES[args.case], level=args.level)
    if args.auxbasis:
        case['auxbasis'] = args.auxbasis
    if args.curvature:
        print('fixed-potential, kernel, errors', curvature(solve(**case)))
        return
    states, sums, geo, field, minimum = check(
        case, all_coords=args.all, device='gpu' if args.gpu else 'cpu',
        step=args.step, field_step=args.field_step)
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
