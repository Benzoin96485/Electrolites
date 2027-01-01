"""Reproduce the static MP2 hyper-Raman bands of CH3CN and CD3CN."""
import argparse
import json
from types import SimpleNamespace

import numpy as np
from pyscf import gto, lib, mp, scf
from pyscf.grad import mp2 as grad_mp2
from scipy.optimize import minimize

from benchmarks.mp2_raman import _precise
from benchmarks.efg_hfc_grad import TightDIIS
from electrolites import mp2_hyper_raman as hr


def geometry(params):
    """C3v parameters in bohr, with the methyl carbon at the origin."""
    cc, cn, r, z = params
    phase = np.arange(3)*2*np.pi/3
    return np.array([[0., 0., 0.], [0., 0., cc], [0., 0., cc+cn],
                     *[[r*np.cos(t), r*np.sin(t), -z] for t in phase]])


def molecule(params, basis, cart=False):
    atoms = list(zip('CCNHHH', geometry(params), strict=True))
    return gto.M(atom=atoms, unit='bohr', basis=basis, cart=cart, verbose=0)


def solve(mol):
    """Use the actual Fock matrix to certify the stationary RHF reference."""
    mf = scf.RHF(mol)
    mf.DIIS = TightDIIS
    mf.direct_scf = False
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 2.e-12, 1.e-10, 100
    mf.kernel()
    del mf.DIIS
    c = mf.mo_coeff
    resid = abs(c.T @ mf.get_fock() @ c-np.diag(mf.mo_energy)).max()
    if not mf.converged or not np.isfinite(resid) or resid > 1.e-9:
        raise RuntimeError(f'RHF residual {resid:.3g}')
    return mf


def optimize(basis, frozen, *, cart=False):
    # Geometry is linear in the four independent coordinates. Evaluate
    # the full Cartesian gradient of the final unconstrained problem too.
    jac = np.array([geometry(v) for v in np.eye(4)])

    def energy(x):
        mc = mp.MP2(solve(molecule(x, basis, cart)), frozen=frozen).run()
        with lib.temporary_env(grad_mp2, cphf=SimpleNamespace(solve=_precise)):
            grad = mc.nuc_grad_method().kernel()
        print('geometry', x, 'energy', mc.e_tot, 'max gradient', abs(grad).max(), flush=True)
        return mc.e_tot, np.einsum('ai,xai->x', grad, jac), abs(grad).max()

    res = minimize(lambda q: energy(q)[:2], [2.76, 2.21, 1.96, .69], jac=True,
                   method='BFGS', options={'gtol': 5.e-6})
    # Close to the minimum the energy differences can fall below the
    # floating-point noise floor. Refine and stop on the full gradient.
    x = res.x
    for _ in range(8):
        _, projected, error = energy(x)
        if error < 2.e-9:
            return x
        x = x-res.hess_inv @ projected
    raise RuntimeError(f'nonstationary geometry ({error:.3g})')


# Equilibrium geometries computed with optimize(), in bohr. The identifiers
# distinguish the angular basis and number of frozen occupied orbitals.
MINIMA = {
    (True, 3): [2.77774862629, 2.23663785073, 1.95235383942, .70456623840],
    (False, 3): [2.77999496994, 2.24019376252, 1.95361896078, .70490129142],
    (False, 0): [2.77664764049, 2.23855382685, 1.95170695004, .70482945486],
}


def bands(mol, result, deuterium, scale):
    """Table I ordering. Sum the two intensity components of each E band."""
    masses = [12., 12., 14.00307400443]+[2.01410177812 if deuterium else 1.00782503223]*3
    a = hr.modes(mol, result['hessian'], result['derivative'], mass=masses,
                 laser_nm=1064., temperature=350., frequency_scale=scale)
    groups = [[9], [8], [7 if deuterium else 5], [2],
              [10, 11], [5, 6] if deuterium else [6, 7], [3, 4], [0, 1]]
    total = a['stokes_vv'].sum()
    for g in groups:
        freq = a['frequency'][g]
        if np.ptp(freq) > .01 or freq.min() <= 0:
            raise RuntimeError('expected an isolated positive band with C3v degeneracy')
        parallel = a['stokes_vv'][g].sum()
        yield [float(freq.mean()), float(100*parallel/total), float(a['stokes_hv'][g].sum()/parallel)]


def analyze(mol, result):
    rows = {}
    for scale in (.94, .95):
        for isotope in ('H', 'D'):
            lines = np.array(list(bands(mol, result, isotope == 'D', scale)))
            rows[f'{isotope}-{scale}'] = lines.tolist()
    return dict(gamma=result['gamma_average'], translation=float(abs(result['derivative'].sum(0)).max()),
                fock=result['canonical_residual'], **rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--same-core', action='store_true',
                        help='supply the original RHF core integral matrix to the device')
    parser.add_argument('--spherical', action='store_true')
    parser.add_argument('--all-electron', action='store_true')
    parser.add_argument('--optimize', action='store_true')
    parser.add_argument('--memory', type=int, help='in-core budget in MB, allow 30 GB for 102 AOs')
    args = parser.parse_args()
    frozen = 0 if args.all_electron else 3
    cart = not args.spherical
    basis = 'aug-cc-pvdz'
    if not args.optimize and (cart, frozen) not in MINIMA:
        parser.error('add --optimize to compute this geometry')
    params = optimize(basis, frozen, cart=cart) if args.optimize else MINIMA[cart, frozen]
    m = molecule(params, basis, cart)
    mf = solve(m)
    if args.same_core and not args.gpu:
        parser.error('--same-core requires --gpu')
    if args.gpu:
        import cupy as cp
        host_core = mf.get_hcore()
        mf = mf.to_gpu()
        delta = cp.asnumpy(mf.get_hcore())-host_core
        c = cp.asnumpy(mf.mo_coeff)
        print('max core difference in AO and MO bases', abs(delta).max(), abs(c.T @ delta @ c).max())
        if args.same_core:
            mf.get_hcore = lambda *args: cp.asarray(host_core)
    if args.memory:
        mf.max_memory = args.memory
    a = hr.kernel(mf, frozen=frozen)
    print(json.dumps(dict(params=list(params), basis=basis, cart=cart, frozen=frozen,
                          nao=m.nao, energy=mf.e_tot+a['e_corr'], **analyze(m, a)),
                     allow_nan=False))


if __name__ == '__main__':
    main()
