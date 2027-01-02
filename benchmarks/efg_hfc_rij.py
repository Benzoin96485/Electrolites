"""RI-J nuclear response from four displaced all-electron SCF solutions."""
import argparse
import json

import numpy as np
from pyscf import dft, gto, scf

from electrolites import efg_hfc as eh
from .efg_hfc_grad import COORDS, DIRECTION, TightDIIS


def solve(label, xc, pcm, step=0., *, fixed=None, only=True, outer=False):
    single = label in ('core', 'uhf1')
    elements = ('H' if single else 'O' if label == 'water' else 'N', 'H', 'H')
    mol = gto.M(atom=list(zip(elements, COORDS+step*DIRECTION)), unit='bohr',
                basis='6-31g*', spin=int(label != 'water'), charge=2 if single else 0, verbose=0)
    if xc:
        mf = (dft.UKS if mol.spin else dft.RKS)(mol, xc=xc)
        mf.grids.level, mf.small_rho_cutoff = 0, 0.
        if fixed is not None:
            mf.grids.coords, mf.grids.weights = fixed.coords.copy(), fixed.weights.copy()
    else:
        driver = scf.uhf.UHF if label == 'uhf1' else scf.UHF if mol.spin else scf.RHF
        mf = driver(mol)
    if only is not None and not outer:
        mf = mf.density_fit(auxbasis='weigend', only_dfj=only)
    if pcm:
        mf = mf.PCM()
        mf.with_solvent.set(method=pcm, eps=12., lebedev_order=11,
                            surface_discretization_method='ISWIG')
    if only is not None and outer:
        mf = mf.density_fit(auxbasis='weigend', only_dfj=only)
    mf.chkfile = None
    mf.DIIS, mf.diis_space = TightDIIS, 12
    mf.run(conv_tol=1.e-13, conv_tol_grad=2.e-11, max_cycle=200)
    if not mf.converged:
        raise RuntimeError('reference failed to converge')
    del mf.DIIS
    return mf


def _static(mf):
    # Evaluate both contact densities directly at the moving probe.
    ao = mf.mol.eval_gto('GTOval', mf.mol.atom_coords())
    rho = np.einsum('ki,...ij,kj->...k', ao, mf.make_rdm1(), ao)
    efg = eh.efg(mf)
    out = {key: np.array([r[key] for r in efg]) for key in ('V', 'V_el', 'V_nuc')}
    out['rho0'] = rho.reshape(-1, 3).sum(0)
    if mf.mol.spin:
        hfc = eh.hfc(mf)
        out.update({key: np.array([r[key] for r in hfc]) for key in ('A', 'A_dip', 'A_iso')})
        out['rho_spin'] = rho[0]-rho[1]
    return out


def check(label='nh2', xc=None, pcm=None, *, moving=True, gpu=False, only=True, outer=False):
    cpu = solve(label, xc, pcm, only=only, outer=outer)
    fixed = None if moving or xc is None else cpu.grids
    if gpu:
        from electrolites import fastdfj, xc_omega  # noqa: F401
        xc_omega.apply()
        obj = cpu.to_gpu()
    else:
        obj = cpu
    mode = eh.gradients(obj, directions=DIRECTION, grid_response=moving, tol=1.e-11)
    full = eh.gradients(obj, grid_response=moving, tol=1.e-11)
    # Resolve the sharp core gradients crossing stationary grid points.
    steps = (.008, .004) if fixed is None else (.00025, .000125)
    central = []
    for h in steps:
        a, b = [_static(solve(label, xc, pcm, s*h, fixed=fixed, only=only, outer=outer))
                for s in (-1., 1.)]
        central.append({k: (b[k]-a[k])/(2*h) for k in a})
    errors = dict(mode=0., translation=0.)
    for k in central[0]:
        exact = (4*central[1][k]-central[0][k])/3
        ana = np.array([r['d'+k] for r in full])
        contraction = np.einsum('sax...,ax->s...', ana, DIRECTION)
        projected = np.array([r['d'+k][0] for r in mode])
        errors[k] = float(abs(contraction-exact).max())
        errors['mode'] = max(errors['mode'], float(abs(contraction-projected).max()))
        if fixed is None:
            errors['translation'] = max(errors['translation'], float(abs(ana.sum(1)).max()))
    row = dict(label=label, xc=xc, pcm=pcm, moving=moving, gpu=gpu, only_dfj=only,
               errors=errors)
    if label == 'core' and not xc:
        # Diagnostic only. Combine HF1e orbitals and eigenvalues with
        # the ordinary UHF two-electron force and induced potential.
        ordinary = scf.uhf.UHF(cpu.mol)
        if only is not None:
            ordinary = ordinary.density_fit(auxbasis='weigend', only_dfj=only)
        ordinary.mo_coeff, ordinary.mo_occ = cpu.mo_coeff, cpu.mo_occ
        ordinary.mo_energy, ordinary.converged = cpu.mo_energy, True
        mixed = eh.gradients(ordinary, directions=DIRECTION, tol=1.e-11)
        row['mixed'] = {key: float(max(abs(a[key]-b[key]).max() for a, b in zip(mode, mixed)))
                        for key in ('dA', 'dV', 'drho_spin')}
    return row


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--label', choices=('water', 'nh2', 'core', 'uhf1'), default='nh2')
    cli.add_argument('--xc')
    cli.add_argument('--pcm', choices=('C-PCM', 'COSMO', 'IEF-PCM', 'SS(V)PE'))
    cli.add_argument('--fixed', dest='moving', action='store_false')
    cli.add_argument('--gpu', action='store_true')
    cli.add_argument('--outer', action='store_true')
    cli.add_argument('--fit', choices=('j', 'jk', 'exact'), default='j')
    options = vars(cli.parse_args())
    only = {'j': True, 'jk': False, 'exact': None}[options.pop('fit')]
    print(json.dumps(check(only=only, **options), allow_nan=False))
