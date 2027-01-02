"""Independent London fields for UHF EPR in a self-consistent dielectric."""
import argparse
import json

import numpy as np
from pyscf import dft, gto, scf
from pyscf.data import nist

from electrolites import epr_response as epr, td_point_potential
from .efg_hfc_grad import TightDIIS
from .magnetic_pcm import FIT, METHODS
from .nmr_ri import NH2, _solve_field

CASES = [('point', 'direct')]+[(model, fit)
          for model in ('C-PCM', *METHODS) for fit in FIT]


def solve(model, fit, *, xc=None, atom=NH2, gpu=False, eps=5.):
    m = gto.M(atom=atom, spin=1, unit='Bohr', basis='sto-3g', verbose=0)
    if xc:
        base = dft.UKS(m, xc=xc)
        base.grids.atom_grid, base.grids.prune = (20, 50), None
    else:
        base = scf.UHF(m)
    if gpu:
        from electrolites import fastdfj  # noqa: F401
        base = base.to_gpu()
    if fit != 'direct':
        base = base.density_fit(auxbasis='weigend', only_dfj=FIT[fit])
    if model == 'point':
        mf = td_point_potential.attach(base, eps=eps, lebedev_order=11)
    else:
        mf = base.PCM()
        mf.with_solvent.set(method=model, eps=eps, lebedev_order=11)
    if not gpu:
        mf.DIIS = TightDIIS
    mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-8 if gpu else 1.e-10, max_cycle=100)
    if not mf.converged:
        raise RuntimeError('unconverged reference')
    return mf


def check(model, fit, *, step=.0005):
    mf = solve(model, fit)
    field = _solve_field(mf, 'point' if model == 'point' else 'gaussian', spin_response=True)

    def sample(t):
        return np.stack([field(t*axis) for axis in np.eye(3)], axis=2).imag/t

    fref, dref = (4*sample(step/2)-sample(step))/3
    bare, xp, exchange, _, f1 = epr._orbital_reference(mf, 1.e-11, 80, london=True)
    fock, overlap = epr._london_fock(bare, *exchange, xp, f1)
    d, residual = epr._response(bare, fock, xp, 1.e-11, 80, overlap)
    no_phase = epr._response(bare, fock-f1, xp, 1.e-11, 80, overlap)[0]
    z = epr._spin_orbit(bare, *epr._densities(bare), 'exact')

    def project(x):
        return nist.G_ELECTRON*1.e6*np.einsum('sapq,sbpq->ab', x, z)/mf.mol.spin

    a = epr.g_tensor(mf, 'giao', conv_tol=1.e-11)
    soc = a.contributions['soc_1e']+a.contributions['soc_2e']
    return dict(model=model, fit=fit, step=step, residual=residual,
                fock=float(abs(fock-fref).max()), density=float(abs(d-dref).max()),
                soc=float(abs(soc-project(dref)).max()),
                no_phase=float(abs(project(no_phase-dref)).max()))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--method', choices=['point', 'C-PCM', *METHODS])
    cli.add_argument('--fit', choices=FIT)
    cli.add_argument('--step', type=float, default=.0005)
    args = cli.parse_args()
    for model, fit in CASES:
        if (not args.method or args.method == model) and (not args.fit or args.fit == fit):
            print(json.dumps(check(model, fit, step=args.step), allow_nan=False), flush=True)
